from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy import signal


@dataclass
class PrivacyShieldConfig:
    sample_rate: int = 48000
    volume: float = 0.25
    band_low_hz: float = 3500.0
    band_high_hz: float = 18000.0
    click_rate_hz: float = 16.0
    enabled: bool = False


class AcousticPrivacyShield:
    """Defensive band-limited pink noise + jittered synthetic click masker."""

    def __init__(self, config: PrivacyShieldConfig | None = None, seed: int = 123) -> None:
        self.config = config or PrivacyShieldConfig()
        self._rng = np.random.default_rng(seed)
        self._sos = signal.butter(
            4,
            [self.config.band_low_hz, min(self.config.band_high_hz, self.config.sample_rate * 0.48)],
            btype="bandpass",
            fs=self.config.sample_rate,
            output="sos",
        )

    def generate_mask(self, n_samples: int, channels: int = 2) -> np.ndarray:
        if n_samples <= 0:
            return np.zeros((0, channels), dtype=np.float32)
        white = self._rng.normal(0.0, 1.0, size=(n_samples, channels)).astype(np.float32)
        # Approximate 1/f pink spectrum via cumulative filtering + bandpass to keystroke resonance band
        b_pink = np.array([0.049922, -0.095993, 0.050612, -0.004408], dtype=np.float64)
        a_pink = np.array([1.0, -2.494956, 2.017265, -0.522189], dtype=np.float64)
        pink = signal.lfilter(b_pink, a_pink, white, axis=0)
        banded = signal.sosfilt(self._sos, pink, axis=0).astype(np.float32)

        # Inject jittered synthetic keystroke clicks (30-90 ms intervals)
        t_idx = int(self._rng.integers(240, max(241, int(0.04 * self.config.sample_rate))))
        while t_idx < n_samples - 200:
            dur = 180
            t = np.arange(dur, dtype=np.float32) / float(self.config.sample_rate)
            click = np.exp(-t / 0.002) * np.sin(2.0 * np.pi * 6500.0 * t)
            amp = float(self._rng.uniform(0.3, 0.8))
            for ch in range(channels):
                banded[t_idx : t_idx + dur, ch] += amp * click
            step = int(self._rng.uniform(0.030, 0.090) * self.config.sample_rate)
            t_idx += max(200, step)

        peak = float(np.max(np.abs(banded)) + 1e-9)
        return np.ascontiguousarray((banded / peak) * float(self.config.volume), dtype=np.float32)

    def apply(self, clean_stereo: np.ndarray) -> Dict[str, object]:
        arr = np.asarray(clean_stereo, dtype=np.float32)
        if not self.config.enabled or self.config.volume <= 0.0:
            return {"masked": arr, "snr_db": float("inf")}
        mask = self.generate_mask(arr.shape[0], arr.shape[1] if arr.ndim == 2 else 1)
        if arr.ndim == 1:
            mask = mask[:, 0]
        masked = np.clip(arr + mask, -0.99, 0.99).astype(np.float32)
        sig_p = float(np.mean(arr ** 2) + 1e-12)
        noise_p = float(np.mean(mask ** 2) + 1e-12)
        snr_db = float(10.0 * np.log10(sig_p / noise_p))
        return {"masked": masked, "snr_db": snr_db}
