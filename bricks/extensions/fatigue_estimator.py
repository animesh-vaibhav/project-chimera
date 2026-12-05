from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class FatigueReport:
    fatigue_score: float
    speed_cap: float
    fatigued: bool


def estimate_operator_fatigue(
    ipi_ms_history: Sequence[float],
    blink_rate_per_min: float,
    gaze_away_fraction: float,
) -> FatigueReport:
    """Combine keystroke IPI variability, blink rate, and gaze-away ratio into a speed cap."""
    if len(ipi_ms_history) >= 3:
        arr = np.asarray(ipi_ms_history, dtype=np.float64)
        cv = float(np.std(arr) / (np.mean(arr) + 1e-6))
        ipi_term = min(1.0, cv / 1.0)
    else:
        ipi_term = 0.0

    blink_term = min(1.0, max(0.0, (float(blink_rate_per_min) - 12.0) / 25.0))
    gaze_term = min(1.0, max(0.0, float(gaze_away_fraction)))
    score = float(min(1.0, 0.4 * ipi_term + 0.3 * blink_term + 0.3 * gaze_term))
    fatigued = score >= 0.65
    speed_cap = 0.5 if fatigued else 1.0
    return FatigueReport(fatigue_score=score, speed_cap=speed_cap, fatigued=fatigued)
