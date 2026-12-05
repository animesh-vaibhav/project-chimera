from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import signal

BRICK3_SAMPLE_RATE = 16000
BRICK3_CHANNELS = 1


@dataclass(frozen=True)
class DerivedAudioStreamSpec:
    sample_rate: int = BRICK3_SAMPLE_RATE
    channels: int = BRICK3_CHANNELS
    source_sample_rate: int = 48000


def derive_16khz_mono(
    stereo_48khz: np.ndarray,
    spec: DerivedAudioStreamSpec = DerivedAudioStreamSpec(),
) -> np.ndarray:
    """Create an explicit 16 kHz mono derived stream without mutating Brick 1 stereo capture."""
    arr = np.asarray(stereo_48khz, dtype=np.float32)
    if arr.ndim == 2:
        mono = np.mean(arr[:, : min(2, arr.shape[1])], axis=1)
    elif arr.ndim == 1:
        mono = arr.copy()
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    if spec.source_sample_rate == spec.sample_rate:
        return np.ascontiguousarray(mono, dtype=np.float32)
    gcd = int(np.gcd(spec.source_sample_rate, spec.sample_rate))
    up = spec.sample_rate // gcd
    down = spec.source_sample_rate // gcd
    resampled = signal.resample_poly(mono, up=up, down=down)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def simulate_degraded_transducer(
    clean_16k: np.ndarray,
    snr_db: float = 0.0,
    lpf_cutoff_hz: float = 3200.0,
    hum_hz: float = 50.0,
    hum_amplitude: float = 0.04,
    seed: int = 42,
) -> np.ndarray:
    """Apply controlled low-pass roll-off, 50 Hz mains hum, and AWGN at target SNR."""
    clean = np.asarray(clean_16k, dtype=np.float32)
    sos = signal.butter(4, lpf_cutoff_hz, btype="low", fs=BRICK3_SAMPLE_RATE, output="sos")
    muffled = signal.sosfilt(sos, clean).astype(np.float32)

    t = np.arange(len(muffled), dtype=np.float32) / float(BRICK3_SAMPLE_RATE)
    hum = hum_amplitude * np.sin(2.0 * np.pi * hum_hz * t)

    sig_pow = float(np.mean(muffled ** 2) + 1e-12)
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, np.sqrt(noise_pow), size=len(muffled)).astype(np.float32)
    return np.ascontiguousarray((muffled + hum + noise), dtype=np.float32)


def si_sdr_db(estimate: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (dB)."""
    est = np.asarray(estimate, dtype=np.float64) - np.mean(estimate)
    tgt = np.asarray(target, dtype=np.float64) - np.mean(target)
    alpha = np.dot(est, tgt) / (np.dot(tgt, tgt) + eps)
    proj = alpha * tgt
    noise = est - proj
    ratio = (np.sum(proj ** 2) + eps) / (np.sum(noise ** 2) + eps)
    return float(10.0 * np.log10(ratio))


class UNet1DRestorer(nn.Module):
    """Lightweight 1D U-Net waveform restorer operating on 16 kHz mono chunks."""

    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv1d(1, base_channels, 15, stride=2, padding=7), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv1d(base_channels, base_channels * 2, 15, stride=2, padding=7), nn.ReLU())
        self.bottleneck = nn.Sequential(nn.Conv1d(base_channels * 2, base_channels * 2, 7, padding=3), nn.ReLU())
        self.dec2 = nn.Sequential(nn.ConvTranspose1d(base_channels * 2, base_channels, 4, stride=2, padding=1), nn.ReLU())
        self.dec1 = nn.ConvTranspose1d(base_channels * 2, 1, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_len = x.shape[-1]
        pad = (4 - (orig_len % 4)) % 4
        if pad > 0:
            x = torch.nn.functional.pad(x, (0, pad))
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        b = self.bottleneck(e2)
        d2 = self.dec2(b)
        out = self.dec1(torch.cat([d2, e1], dim=1))
        return out[..., :orig_len]
