from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class GazeAndBlinkResult:
    gaze_zone: str
    vertical_ratio: float
    blink_detected: bool
    blink_liveness: bool


class CoarseGazeAndBlinkTracker:
    """Two-zone coarse gaze classifier (LOOKING_AT_KEYBOARD vs CENTER) + blink liveness.

    Suppresses Brick 2 silent lip triggers when the operator looks down at the keyboard.
    """

    def __init__(
        self,
        downward_pitch_threshold: float = 0.62,
        blink_threshold: float = 0.45,
        history_len: int = 30,
    ) -> None:
        self.downward_pitch_threshold = downward_pitch_threshold
        self.blink_threshold = blink_threshold
        self.history_len = history_len
        self._blink_scores: list[float] = []

    def evaluate(
        self,
        blendshapes: Mapping[str, float] | None = None,
        eye_pitch_ratio: float | None = None,
    ) -> GazeAndBlinkResult:
        bs = blendshapes or {}
        if eye_pitch_ratio is None:
            look_down = 0.5 * (float(bs.get("eyeLookDownLeft", 0.0)) + float(bs.get("eyeLookDownRight", 0.0)))
            look_up = 0.5 * (float(bs.get("eyeLookUpLeft", 0.0)) + float(bs.get("eyeLookUpRight", 0.0)))
            ratio = 0.5 + 0.5 * (look_down - look_up)
        else:
            ratio = float(eye_pitch_ratio)

        zone = "LOOKING_AT_KEYBOARD" if ratio >= self.downward_pitch_threshold else "CENTER"
        blink_score = 0.5 * (float(bs.get("eyeBlinkLeft", 0.0)) + float(bs.get("eyeBlinkRight", 0.0)))
        blink_now = blink_score >= self.blink_threshold

        self._blink_scores.append(blink_score)
        if len(self._blink_scores) > self.history_len:
            self._blink_scores = self._blink_scores[-self.history_len :]

        # Liveness if a blink transition or natural micro-variation occurred across window
        has_variation = (max(self._blink_scores) - min(self._blink_scores)) >= 0.12 if len(self._blink_scores) >= 3 else False
        liveness = bool(blink_now or has_variation)

        return GazeAndBlinkResult(
            gaze_zone=zone,
            vertical_ratio=float(ratio),
            blink_detected=blink_now,
            blink_liveness=liveness,
        )
