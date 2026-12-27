"""Wavehax generator for a soft V/UV (0..1)."""

from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor

from wavehax.generators.wavehax import WavehaxGenerator
from wavehax.modules import generate_pcph_closed_form


def generate_soft_pcph(
    f0: Tensor, v: Tensor, hop_length: int, sample_rate: int, noise_amplitude: float = 0.01
) -> Tensor:
    """Generate harmonics of a continuous F0 scaled by sqrt(v) in amplitude (v in power), plus noise."""
    harmonics = generate_pcph_closed_form(f0, hop_length, sample_rate, noise_amplitude=0.0)
    v = F.interpolate(v.clamp(0, 1), scale_factor=hop_length, mode='linear', align_corners=False)
    return harmonics * v.sqrt() + torch.randn_like(harmonics) * noise_amplitude


class SoftVoicingWavehaxGenerator(WavehaxGenerator):
    """WavehaxGenerator whose last conditioning channel is the unnormalized voicing v.

    F0 must be continuous (> 0 in all frames). The parameters are the same as WavehaxGenerator.
    """

    def forward(self, cond: Tensor, f0: Tensor) -> tuple[Tensor, Tensor]:
        """See WavehaxGenerator.forward."""
        self.prior_generator = partial(
            generate_soft_pcph,
            v=cond[:, -1:],
            hop_length=self.hop_length,
            sample_rate=self.sample_rate,
        )
        return super().forward(cond, f0)
