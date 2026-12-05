from __future__ import annotations

from typing import Optional, Tuple
import numpy as np


def gcc_phat_parabolic_lag(
    stereo_burst: np.ndarray,
    sample_rate: int = 48000,
    max_lag_samples: int = 48,
) -> Tuple[float, float]:
    """Return sub-sample parabolic TDOA lag (samples) and lag in microseconds."""
    if stereo_burst.ndim != 2 or stereo_burst.shape[1] < 2 or len(stereo_burst) < 8:
        return 0.0, 0.0
    left = np.ascontiguousarray(stereo_burst[:, 0], dtype=np.float64)
    right = np.ascontiguousarray(stereo_burst[:, 1], dtype=np.float64)
    n_fft = 1 << int(np.ceil(np.log2(len(left) * 2)))
    spec_l = np.fft.rfft(left, n=n_fft)
    spec_r = np.fft.rfft(right, n=n_fft)
    cross = spec_l * np.conj(spec_r)
    cc = np.fft.irfft(cross / (np.abs(cross) + 1e-9), n=n_fft)

    win = np.concatenate([cc[-max_lag_samples:], cc[: max_lag_samples + 1]])
    idx = int(np.argmax(win))
    lag = float(idx - max_lag_samples)

    if 0 < idx < len(win) - 1:
        y0, y1, y2 = float(win[idx - 1]), float(win[idx]), float(win[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if -1.0 <= delta <= 1.0:
                lag += delta

    lag_us = (lag / float(sample_rate)) * 1e6
    return float(lag), float(lag_us)


def classify_desk_tap_zone(
    lag_samples: float,
    recent_tap_times_s: list[float],
    now_s: float,
    left_threshold_samples: float = -1.5,
    right_threshold_samples: float = 1.5,
    double_tap_window_s: float = 0.35,
) -> Optional[str]:
    """Map spatial TDOA lag and tap cadence to v2.0 virtual desk buttons."""
    recent_in_win = [t for t in recent_tap_times_s if (now_s - t) <= 0.75]
    if len(recent_in_win) >= 3:
        return "TRIPLE_TAP_ANY"
    recent_double = [t for t in recent_tap_times_s if (now_s - t) <= double_tap_window_s]
    if len(recent_double) >= 2:
        return "DOUBLE_TAP_FRONT"
    if lag_samples <= left_threshold_samples:
        return "TAP_LEFT"
    if lag_samples >= right_threshold_samples:
        return "TAP_RIGHT"
    return "TAP_CENTER"