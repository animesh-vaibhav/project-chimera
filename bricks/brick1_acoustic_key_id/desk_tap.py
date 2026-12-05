from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

from core.schemas import AudioEventType


@dataclass(frozen=True)
class Stage0GateResult:
    event_type: AudioEventType
    low_to_high_ratio: float
    crest_factor: float
    peak_amplitude: float
    reason: str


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


class Stage0EventGate:
    """DSP baseline Stage-0 gate distinguishing KEYSTROKE, DESK_TAP, and AMBIENT_THUD.

    Note: Thresholds are an interpretable physics baseline pending controlled
    hard-negative calibration (Spacebar, Enter, mouse clicks, continuous typing).
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        min_peak: float = 0.015,
        tap_low_high_ratio: float = 2.0,
        min_tap_crest: float = 4.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.min_peak = min_peak
        self.tap_low_high_ratio = tap_low_high_ratio
        self.min_tap_crest = min_tap_crest

    def classify(self, stereo_slice: np.ndarray) -> Stage0GateResult:
        arr = np.asarray(stereo_slice, dtype=np.float32)
        if arr.ndim == 1:
            mono = arr
        else:
            mono = np.mean(arr[:, : min(2, arr.shape[1])], axis=1)

        peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
        if peak < self.min_peak or len(mono) < 32:
            return Stage0GateResult(AudioEventType.SILENCE, 0.0, 0.0, peak, "below_min_peak")

        rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-9)
        crest = peak / rms
        freqs = np.fft.rfftfreq(len(mono), d=1.0 / self.sample_rate)
        power = np.abs(np.fft.rfft(mono)) ** 2

        low_mask = (freqs >= 150.0) & (freqs <= 2500.0)
        high_mask = (freqs >= 4000.0) & (freqs <= 20000.0)
        low_energy = float(np.sum(power[low_mask])) + 1e-9
        high_energy = float(np.sum(power[high_mask])) + 1e-9
        ratio = low_energy / high_energy

        if ratio >= self.tap_low_high_ratio and crest >= self.min_tap_crest:
            return Stage0GateResult(AudioEventType.DESK_TAP, ratio, crest, peak, "low_mid_impulse")
        if ratio >= self.tap_low_high_ratio and crest < self.min_tap_crest:
            return Stage0GateResult(AudioEventType.AMBIENT_THUD, ratio, crest, peak, "diffuse_low_thud")
        return Stage0GateResult(AudioEventType.KEYSTROKE, ratio, crest, peak, "high_freq_transient")


VIRTUAL_BUTTON_TO_CMD: Dict[str, str] = {
    "TAP_LEFT": "LEFT",
    "TAP_RIGHT": "RIGHT",
    "DOUBLE_TAP_FRONT": "WALK",
    "TRIPLE_TAP_ANY": "FREEZE",
}


class DeskTapZonePipeline:
    """Sub-Brick 1D pipeline: Stage-0 gate -> parabolic GCC-PHAT -> virtual button."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self.gate = Stage0EventGate(sample_rate=sample_rate)
        self.recent_tap_times_s: list[float] = []
        self._walking = False

    def process_burst(self, stereo_burst: np.ndarray, now_s: float) -> Dict[str, object]:
        gate_res = self.gate.classify(stereo_burst)
        if gate_res.event_type != AudioEventType.DESK_TAP:
            return {
                "event_type": gate_res.event_type,
                "zone": None,
                "command": None,
                "lag_samples": 0.0,
                "lag_us": 0.0,
                "abstain": True,
                "reason": gate_res.reason,
            }

        self.recent_tap_times_s = [t for t in self.recent_tap_times_s if (now_s - t) <= 0.75]
        self.recent_tap_times_s.append(now_s)
        lag_samples, lag_us = gcc_phat_parabolic_lag(stereo_burst, sample_rate=self.sample_rate)
        zone = classify_desk_tap_zone(lag_samples, self.recent_tap_times_s, now_s)

        if zone == "DOUBLE_TAP_FRONT":
            self._walking = not self._walking
            cmd: Optional[str] = "WALK" if self._walking else "STOP"
        elif zone in VIRTUAL_BUTTON_TO_CMD:
            cmd = VIRTUAL_BUTTON_TO_CMD[zone]
        else:
            cmd = None

        return {
            "event_type": AudioEventType.DESK_TAP,
            "zone": zone,
            "command": cmd,
            "lag_samples": lag_samples,
            "lag_us": lag_us,
            "abstain": cmd is None,
            "reason": "localized_desk_tap" if cmd else "uncertain_center_zone",
        }
