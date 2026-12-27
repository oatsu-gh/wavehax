"""The exported ONNX model must match the PyTorch generator."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from wavehax.bin.export_onnx import ConvSTFT, export_onnx
from wavehax.generators import WavehaxGenerator
from wavehax.modules import STFT

HOP = 60


def test_conv_stft() -> None:
    """The convolutions are equivalent to the FFTs."""
    stft = STFT(240, HOP)
    conv = ConvSTFT(stft)
    x = torch.randn(1, 1, 20 * HOP)
    a, b = stft(x), conv(x)
    for p, q in zip(a, b, strict=True):
        torch.testing.assert_close(p, q, atol=1e-4, rtol=0)
    torch.testing.assert_close(stft.inverse(*a), conv.inverse(*a), atol=1e-5, rtol=0)


def test_export(tmp_path: Path) -> None:
    """Same waveforms for lengths other than the traced one, down to min_frames."""
    ort = pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')
    torch.manual_seed(0)
    gen = WavehaxGenerator(
        5, 8, 2, 7, 2, n_fft=240, hop_length=HOP, sample_rate=12000, prior_type='pcph_closed_form'
    ).eval()
    rng = np.random.default_rng(0)
    mean, scale = rng.normal(size=5), rng.uniform(0.5, 2, size=5)
    data = {}
    for frames in (4, 33, 1000):
        x = rng.normal(size=(1, frames, 5)).astype(np.float32)
        prior = rng.normal(size=(1, 1, frames * HOP)).astype(np.float32)
        gen.prior_generator = partial(lambda _, p: torch.from_numpy(p), p=prior)
        cond = torch.from_numpy(((x - mean) / scale).astype(np.float32)).transpose(1, 2)
        data[frames] = x, prior, gen.inference(cond, cond[:, :1]).numpy()
    export_onnx(gen, mean, scale, tmp_path / 'g.onnx')
    assert str(Path(__file__).parents[1]).encode() not in (tmp_path / 'g.onnx').read_bytes()
    sess = ort.InferenceSession(tmp_path / 'g.onnx', providers=['CPUExecutionProvider'])
    meta = sess.get_modelmeta().custom_metadata_map
    assert meta['voicing'] == 'binary'
    assert (meta['hop_length'], meta['min_frames']) == ('60', '4')
    for x, prior, expected in data.values():
        (y,) = sess.run(None, {'features': x, 'prior': prior})
        np.testing.assert_allclose(y, expected, atol=1e-5)
