# Copyright 2024 Reo Yoneyama (Nagoya University)
#  MIT License (https://opensource.org/licenses/MIT)

"""Modules related to short-time Fourier transform (STFT)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from librosa.filters import mel as librosa_filters_mel
from torch import Tensor


def to_log_magnitude_and_phase(
    real: Tensor, imag: Tensor, clip_value: float | None = 1e-10
) -> tuple[Tensor, Tensor]:
    """Convert real and imaginary components of a complex signal to log-magnitude and phase.

    Args:
        real (Tensor): Real part of the complex signal.
        imag (Tensor): Imaginary part of the complex signal.
        clip_value (float, optional): Minimum value for magnitude to avoid log of zero (default: 1e-10).

    Returns:
        Tuple[Tensor, Tensor]: Log-magnitude and phase of the input complex signal.

    """
    magnitude = torch.sqrt(torch.clamp(real**2 + imag**2, min=clip_value))
    log_magnitude = torch.log(magnitude)
    phase = torch.atan2(imag, real)
    return log_magnitude, phase


def to_real_imaginary(
    log_magnitude: Tensor, phase: Tensor, clip_value: float | None = 1e2
) -> tuple[Tensor, Tensor]:
    """Convert log-magnitude and implicit phase wrapping back to real and imaginary components of a complex signal.

    Args:
        log_magnitude (Tensor): Log-magnitude of the complex signal.
        phase (Tensor): Implicit phase wrapping spectra as in Vocos.
        clip_value (float, optional): Maximum allowed value for magnitude after exponentiation (default: 1e2).

    Returns:
        Tuple[Tensor, Tensor]: Real and imaginary components of the complex signal.

    References:
        - https://arxiv.org/abs/2306.00814
        - https://github.com/gemelo-ai/vocos

    """
    magnitude = torch.clip(torch.exp(log_magnitude), max=clip_value)
    real, imag = magnitude * torch.cos(phase), magnitude * torch.sin(phase)
    return real, imag


class STFT(nn.Module):
    """Short-Time Fourier Transform (STFT) module.

    References:
        - https://github.com/gemelo-ai/vocos
        - https://github.com/echocatzh/torch-mfcc

    """

    window: Tensor
    window_envelope: Tensor
    enframe_kernel: Tensor

    def __init__(self, n_fft: int, hop_length: int, window: str = 'hann_window') -> None:
        """Initialize the STFT module.

        Args:
            n_fft (int): Number of Fourier transform points (FFT size).
            hop_length (int): Hop length (frameshift) in samples.
            window (str, optional): Name of the window function (default: "hann_window").

        """
        super().__init__()
        self.n_fft = n_fft
        self.n_bins = n_fft // 2 + 1
        self.hop_length = hop_length

        # Create the window function and its squared values for normalization
        window = getattr(torch, window)(self.n_fft).reshape(1, n_fft, 1)
        self.register_buffer('window', window.reshape(1, n_fft, 1))
        window_envelope = window.square()
        self.register_buffer('window_envelope', window_envelope.reshape(1, n_fft, 1))

        # Identity kernel of the former conv-based enframe; kept only for checkpoint compatibility
        enframe_kernel = torch.eye(self.n_fft).unsqueeze(1)
        self.register_buffer('enframe_kernel', enframe_kernel)
        self._envelope_cache: dict[tuple, Tensor] = {}

    def forward(self, x: Tensor, norm: str | None = None) -> tuple[Tensor, Tensor]:
        """Perform the forward Short-Time Fourier Transform (STFT) on the input waveform.

        Args:
            x (Tensor): Input waveform with shape (batch, samples) or (batch, 1, samples).
            norm (str, optional): Normalization mode for the FFT (default: None).

        Returns:
            Tuple[Tensor, Tensor]: Real and imaginary parts of the STFT result.

        """
        # Apply zero-padding to the input signal
        pad = self.n_fft - self.hop_length
        pad_left = pad // 2
        x = F.pad(x, (pad_left, pad - pad_left))

        # Enframe the padded waveform (sliding windows): (batch, frames, n_fft)
        x = x.squeeze(1) if x.dim() == 3 else x
        x = x.unfold(-1, self.n_fft, self.hop_length)

        # Perform the forward real-valued DFT on each frame
        x = x * self.window.view(-1)
        x_stft = torch.fft.rfft(x, dim=-1, norm=norm).transpose(1, 2)
        real, imag = x_stft.real, x_stft.imag

        return real, imag

    def inverse(self, real: Tensor, imag: Tensor, norm: str | None = None) -> Tensor:
        """Perform the inverse Short-Time Fourier Transform (iSTFT) to reconstruct the waveform from the complex spectrogram.

        Args:
            real (Tensor): Real part of the complex spectrogram with shape (batch, n_bins, frames).
            imag (Tensor): Imaginary part of the complex spectrogram with shape (batch, n_bins, frames).
            norm (str, optional): Normalization mode for the inverse FFT (default: None).

        Returns:
            Tensor: Reconstructed waveform with shape (batch, 1, samples).

        """
        # Validate shape and dimensionality
        assert real.shape == imag.shape and real.ndim == 3

        # Ensure the input represents a one-sided spectrogram
        assert real.size(1) == self.n_bins

        frames = real.shape[2]
        samples = frames * self.hop_length

        # Inverse RDFT and apply windowing, followed by overlap-add
        # (reduced precision inputs, e.g. under bfloat16 autocast, are computed in float32)
        dtype = torch.promote_types(real.dtype, torch.float32)
        x = torch.fft.irfft(torch.complex(real.to(dtype), imag.to(dtype)), dim=1, norm=norm)
        x = x * self.window
        x = self._overlap_add(x)

        # Remove padding
        pad = (self.n_fft - self.hop_length) // 2
        x = x[..., pad : samples + pad]

        # Normalize the output by the window envelope
        x = x / self._window_envelope(frames, pad, samples)

        return x

    def _overlap_add(self, x: Tensor) -> Tensor:
        """Overlap-add frames (batch, n_fft, frames) into a waveform (batch, 1, samples)."""
        length = (x.size(-1) - 1) * self.hop_length + self.n_fft
        x = F.fold(x, (1, length), kernel_size=(1, self.n_fft), stride=(1, self.hop_length))
        return x.squeeze(2)

    def _window_envelope(self, frames: int, pad: int, samples: int) -> Tensor:
        """Return the (cached) overlap-added squared window used to normalize the iSTFT output."""
        window_envelope = self.window_envelope
        if torch.compiler.is_compiling():
            return self._overlap_add(window_envelope.repeat(1, 1, frames))[
                ..., pad : samples + pad
            ]
        key = (
            frames,
            window_envelope.device,
            window_envelope.dtype,
            torch.is_inference_mode_enabled(),
        )
        if key not in self._envelope_cache:
            env = self._overlap_add(window_envelope.repeat(1, 1, frames))
            env = env[..., pad : samples + pad]
            assert (env > 1e-11).all()
            self._envelope_cache = {key: env}  # keep only the latest length
        return self._envelope_cache[key]


class MelSpectrogram(nn.Module):
    """A module to compute a mel-spectrogram from waveforms."""

    mel_basis: Tensor

    def __init__(
        self,
        sample_rate: int,
        hop_length: int,
        n_fft: int,
        n_mels: int,
        window: str = 'hann_window',
        fmin: float = 0,
        fmax: float | None = None,
    ) -> None:
        """Initialize the MelSpectrogram module.

        Args:
            sample_rate (int): Sampling frequency of input waveforms.
            hop_length (int): Hop length (frameshift) in samples.
            n_fft (int): Number of Fourier transform points (FFT size).
            n_mels (int): Number of mel basis.
            window (str, optional): Name of the window function (default: "hann_window).
            fmin (float, optional): Minimum frequency for mel-filter bank (default: 0).
            fmax (float, optional): Maximum frequency for mel-filter bank (default: None).

        """
        super().__init__()
        self.n_mels = n_mels
        self.stft = STFT(n_fft, hop_length, window)
        mel_basis = librosa_filters_mel(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        )  # (n_mels, n_bins)
        self.register_buffer('mel_basis', torch.from_numpy(mel_basis))

    def forward(
        self,
        audio: Tensor,
        log_scale: bool | None = True,
        eps: float | None = 1e-5,
    ) -> Tensor:
        """Compute mel-spectrogram from the input waveforms.

        Args:
            audio (Tensor): Input waveforms with shape (batch, samples) or (batch, 1, samples).
            log_scale (bool, optional): Whether to return the log-magnitude of the mel-spectrogram (default: True).
            eps (float, optional): Small value to avoid numerical instability in log calculation (default: 1e-5).

        Returns:
            Tensor: Mel-spectrogram with shape (batch, n_mels, frames).

        """
        real, imag = self.stft(audio)
        mel = torch.matmul(self.mel_basis, torch.complex(real, imag).abs())
        mel = torch.log(torch.clamp(mel, min=eps)) if log_scale else mel
        return mel


def griffin_lim(spectrogram: Tensor, stft: STFT, n_iter: int) -> Tensor:
    """Perform the Griffin-Lim algorithm for phase recovery from a magnitude spectrogram.

    Args:
        spectrogram (Tensor): Input complex spectrogram tensor with shape (batch, bins, frames).
        stft (STFT): STFT object with the configuration used for the spectrogram.
        n_iter (int): Number of iterations for phase recovery.

    Returns:
        Tensor: Recovered waveform tensor with shape (batch, bins, frames).

    """
    magnitude = spectrogram.abs()
    phase = spectrogram.angle()
    for _ in range(n_iter):
        inverse = stft.inverse(magnitude * torch.exp(1.0j * phase))  # ty: ignore[missing-argument]  # upstream bug: inverse() takes (real, imag)
        phase = stft(inverse).angle()
    return phase
