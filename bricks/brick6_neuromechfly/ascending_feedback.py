from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from bricks.brick6_neuromechfly.arena import (
    ArenaSpec,
    compute_odor_intensity,
    nearest_obstacle_distance_mm,
)


@dataclass(frozen=True)
class AscendingFeedbackPacket:
    step_idx: int
    fly_x_mm: float
    fly_y_mm: float
    heading_rad: float
    nearest_obstacle_mm: float
    odor_intensity: float
    tarsal_slip: float
    obstacle_warning: bool
    out_of_perimeter: bool


def extract_ascending_feedback(
    step_idx: int,
    fly_xy_mm: Tuple[float, float],
    prev_xy_mm: Tuple[float, float],
    heading_rad: float,
    commanded_speed_mm_s: float,
    dt_s: float,
    spec: ArenaSpec,
    obstacle_warn_mm: float = 5.0,
) -> AscendingFeedbackPacket:
    """Compute ascending proprioceptive, looming-obstacle, and odor cues."""
    obs_dist = nearest_obstacle_distance_mm(fly_xy_mm, spec)
    odor = compute_odor_intensity(fly_xy_mm, spec)
    actual_dist = math.hypot(fly_xy_mm[0] - prev_xy_mm[0], fly_xy_mm[1] - prev_xy_mm[1])
    expected_dist = abs(commanded_speed_mm_s) * max(dt_s, 1e-4)
    slip = max(0.0, min(1.0, (expected_dist - actual_dist) / max(expected_dist, 1e-3))) if expected_dist > 1e-3 else 0.0
    perim_dist = math.hypot(fly_xy_mm[0], fly_xy_mm[1])

    return AscendingFeedbackPacket(
        step_idx=step_idx,
        fly_x_mm=float(fly_xy_mm[0]),
        fly_y_mm=float(fly_xy_mm[1]),
        heading_rad=float(heading_rad),
        nearest_obstacle_mm=obs_dist,
        odor_intensity=odor,
        tarsal_slip=slip,
        obstacle_warning=bool(obs_dist < obstacle_warn_mm),
        out_of_perimeter=bool(perim_dist > spec.security_perimeter_mm),
    )
