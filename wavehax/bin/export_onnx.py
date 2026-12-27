"""Export a trained WavehaxGenerator to ONNX for inference without PyTorch.

The graph takes the unnormalized conditioning features and the prior (excitation) waveform:

- ``features`` (1, frames, dims): the features of ``data.feat_names``, concatenated.
- ``prior`` (1, 1, frames * hop_length): made by the caller, see ``generate_pcph_closed_form``.
- ``waveform`` (1, 1, frames * hop_length)

The prior is left out because it needs random numbers and a float64 cumulative sum, and because it
is what differs between a binary and a soft V/UV (metadata ``voicing``). ``frames`` must be at least
``min_frames`` (reflection padding). The FFTs are replaced by convolutions with fixed kernels, which
every execution provider supports.

Usage: wavehax-export-onnx <checkpoint-*.pkl> <out.onnx> [--stats scaler.joblib]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from wavehax.generators import WavehaxGenerator
from wavehax.modules import STFT, ConvNeXtBlock2d, LayerNorm2d

MIN_FRAMES = 4  # reflection padding of 3 frames


class ConvSTFT(nn.Module):
    """STFT and its inverse as convolutions, equivalent to wavehax.modules.STFT."""

    analysis: Tensor
    synthesis: Tensor
    envelope: Tensor

    def __init__(self, stft: STFT) -> None:
        """Compute the kernels.

        Args:
            stft (STFT): Module to replace.

        """
        super().__init__()
        n = stft.n_fft
        self.n_bins, self.hop_length = stft.n_bins, stft.hop_length
        self.pad = (n - self.hop_length) // 2
        window = stft.window.double().view(1, -1).cpu()
        k, t = torch.arange(self.n_bins).view(-1, 1), torch.arange(n).view(1, -1)
        w = 2 * torch.pi * (k * t % n).double() / n
        # one-sided inverse: the bins other than DC and Nyquist count twice
        c = torch.full((self.n_bins, 1), 2.0 / n, dtype=torch.float64)
        c[0] = c[-1] = 1.0 / n
        kernels = torch.cat([w.cos(), -w.sin()]) * window
        self.register_buffer('analysis', kernels.float().unsqueeze(1))
        self.register_buffer('synthesis', (kernels * torch.cat([c, c])).float().unsqueeze(1))
        self.register_buffer('envelope', window.square().float().unsqueeze(1))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """See STFT.forward."""
        x = F.conv1d(F.pad(x, (self.pad, self.pad)), self.analysis, stride=self.hop_length)
        return x[:, : self.n_bins], x[:, self.n_bins :]

    def inverse(self, real: Tensor, imag: Tensor) -> Tensor:
        """See STFT.inverse."""
        spec = torch.cat([real, imag], dim=1)
        x = self._overlap_add(spec, self.synthesis)
        return x / self._overlap_add(torch.ones_like(spec[:, :1]), self.envelope)

    def _overlap_add(self, x: Tensor, kernel: Tensor) -> Tensor:
        return F.conv_transpose1d(x, kernel, stride=self.hop_length, padding=self.pad)


class OnnxLayerNorm(nn.Module):
    """LayerNorm2d over (channels, height, width) with fewer elementwise operations.

    The averages are taken in two steps: ONNX Runtime accumulates them in float32, so that the
    error of InstanceNormalization (the default export) grows with the number of frames.
    """

    gamma: Tensor
    beta: Tensor

    def __init__(self, norm: LayerNorm2d) -> None:
        """Copy the parameters.

        Args:
            norm (LayerNorm2d): Module to replace.

        """
        super().__init__()
        self.eps = norm.eps
        self.register_buffer('gamma', norm.gamma.detach().view(1, -1, 1, 1))
        self.register_buffer('beta', norm.beta.detach().view(1, -1, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        """See LayerNorm2d.forward."""
        mean = x.mean(3, keepdim=True).mean((1, 2), keepdim=True)
        power = torch.linalg.vector_norm(x, dim=3, keepdim=True).square() / x.size(3)
        var = power.mean((1, 2), keepdim=True) - mean.square()
        scale = self.gamma / torch.sqrt(var + self.eps)
        return x * scale + (self.beta - mean * scale)


@torch.no_grad()
def simplify(generator: WavehaxGenerator) -> None:
    """Rewrite a generator in place into an equivalent one that is faster and more precise in ONNX.

    Args:
        generator (WavehaxGenerator): Trained generator.

    """
    generator.stft = ConvSTFT(generator.stft)  # ty: ignore[invalid-assignment]  # same interface
    for block in generator.blocks:
        if isinstance(block, ConvNeXtBlock2d) and block.gamma is not None:
            # merge the layer scale into the preceding convolution
            block.pwconv2.weight.mul_(block.gamma.view(-1, 1, 1, 1))
            if block.pwconv2.bias is not None:
                block.pwconv2.bias.mul_(block.gamma.view(-1))
            block.gamma = None
    for parent in list(generator.modules()):
        for name, m in list(parent.named_children()):
            if isinstance(m, LayerNorm2d) and m.affine and m.reduced_dim == [1, 2, 3]:
                setattr(parent, name, OnnxLayerNorm(m))


class OnnxWavehax(nn.Module):
    """The part of WavehaxGenerator after the prior generation, with the feature normalization."""

    mean: Tensor
    scale: Tensor

    def __init__(self, generator: WavehaxGenerator, mean: np.ndarray, scale: np.ndarray) -> None:
        """Wrap a generator, which is modified in place.

        Args:
            generator (WavehaxGenerator): Trained generator.
            mean (ndarray): Mean of the features with shape (dims,).
            scale (ndarray): Standard deviation of the features with shape (dims,).

        """
        super().__init__()
        if len(mean) != generator.in_channels:
            raise ValueError(f'{len(mean)} features, expected {generator.in_channels}')
        if (generator.n_fft - generator.hop_length) % 2 != 0:
            raise ValueError('n_fft - hop_length must be even')
        simplify(generator)
        self.generator = generator
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32).view(1, 1, -1))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32).view(1, 1, -1))

    def forward(self, features: Tensor, prior: Tensor) -> Tensor:
        """Generate waveforms from features (batch, frames, dims) and priors (batch, 1, samples)."""
        cond = ((features - self.mean) / self.scale).transpose(1, 2)
        self.generator.prior_generator = lambda _: prior  # ty: ignore[invalid-assignment]
        # Not the forward of a subclass, which may only set another prior generator
        return WavehaxGenerator.forward(self.generator, cond, prior)[0]


def export_onnx(
    generator: WavehaxGenerator, mean: np.ndarray, scale: np.ndarray, path: str | Path
) -> None:
    """Export a generator (see the module docstring).

    Args:
        generator (WavehaxGenerator): Trained generator. Modified in place.
        mean (ndarray): Mean of the features with shape (dims,).
        scale (ndarray): Standard deviation of the features with shape (dims,).
        path (str or Path): Output path.

    """
    import onnx  # ty: ignore[import-not-found]  # optional dependency

    # by name: the class may not be available
    soft = type(generator).__name__ == 'SoftVoicingWavehaxGenerator'
    model = OnnxWavehax(generator, mean, scale).cpu().float().eval()
    frames, hop = 50, generator.hop_length
    program = torch.onnx.export(
        model,
        (torch.zeros(1, frames, len(mean)), torch.zeros(1, 1, frames * hop)),
        input_names=['features', 'prior'],
        output_names=['waveform'],
        dynamic_shapes=({1: torch.export.Dim.DYNAMIC}, {2: torch.export.Dim.DYNAMIC}),
        opset_version=20,  # Gelu as a single operator
        dynamo=True,
        verbose=False,
    )
    assert program is not None
    proto = program.model_proto
    for item in (*proto.graph.node, *proto.graph.value_info, proto.graph):
        del item.metadata_props[:]  # stack traces with local paths
        item.ClearField('doc_string')
    onnx.helper.set_model_props(
        proto,
        {
            'model': 'wavehax',
            'voicing': 'soft' if soft else 'binary',
            'sample_rate': str(generator.sample_rate),
            'hop_length': str(hop),
            'min_frames': str(MIN_FRAMES),
        },
    )
    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))


def main() -> None:
    """Export a checkpoint of wavehax-train."""
    from hydra.utils import instantiate
    from joblib import load
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description='Export a trained generator to ONNX.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--config', type=Path, help='default: config.yaml of the experiment')
    parser.add_argument('--stats', type=Path, help='default: data.stats of the config')
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config or args.checkpoint.parent.parent / 'config.yaml')
    generator = instantiate(cfg.generator)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    generator.load_state_dict(state['model']['generator'])
    scaler = load(args.stats or cfg.data.stats)
    mean, scale = (
        np.concatenate([getattr(scaler[k], a) for k in cfg.data.feat_names])
        for a in ('mean_', 'scale_')
    )
    export_onnx(generator, mean, scale, args.out)
    print(f'{args.out}: {args.out.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
