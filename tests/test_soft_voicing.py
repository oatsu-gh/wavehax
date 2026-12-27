"""Tests of the generator for a soft V/UV."""

import torch

from wavehax.generators import SoftVoicingWavehaxGenerator, WavehaxGenerator
from wavehax.generators.soft_voicing import generate_soft_pcph

HOP, SR = 240, 48000


def test_prior_follows_voicing() -> None:
    """V scales the power of the harmonics, v = 0 leaves the noise only."""
    f0 = torch.full((1, 1, 40), 200.0)
    power = {}
    for v in (0.0, 0.25, 1.0):
        torch.manual_seed(0)
        power[v] = generate_soft_pcph(f0, torch.full_like(f0, v), HOP, SR).square().mean().item()
    assert power[0.0] < 2e-4
    assert abs((power[0.25] - power[0.0]) / (power[1.0] - power[0.0]) - 0.25) < 0.02


def test_generator_keeps_parameters() -> None:
    """The state dict is interchangeable and the output has the right length."""
    net, plain = (
        cls(
            in_channels=5,
            channels=4,
            mult_channels=2,
            kernel_size=3,
            num_blocks=1,
            n_fft=480,
            hop_length=HOP,
            sample_rate=SR,
            prior_type='pcph_closed_form',
        )
        for cls in (SoftVoicingWavehaxGenerator, WavehaxGenerator)
    )
    net.load_state_dict(plain.state_dict())
    cond = torch.rand(2, 5, 20)
    assert net.inference(cond, torch.full((2, 1, 20), 200.0)).shape == (2, 1, 20 * HOP)
