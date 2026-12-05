from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class DistilledVisemeSample:
    command_label: str
    blendshape_seq: np.ndarray
    audio_confidence: float


class CrossModalDistiller:
    """Auto-labels synchronized Brick 2 blendshape windows from high-confidence Brick 1 commands."""

    def __init__(self, min_audio_conf: float = 0.85) -> None:
        self.min_audio_conf = min_audio_conf
        self.samples: List[DistilledVisemeSample] = []

    def maybe_capture(
        self,
        command_label: str,
        audio_confidence: float,
        blendshape_window: np.ndarray,
    ) -> bool:
        if audio_confidence < self.min_audio_conf:
            return False
        arr = np.asarray(blendshape_window, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 52:
            return False
        self.samples.append(
            DistilledVisemeSample(
                command_label=command_label,
                blendshape_seq=arr.copy(),
                audio_confidence=float(audio_confidence),
            )
        )
        return True

    def summary(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for s in self.samples:
            counts[s.command_label] = counts.get(s.command_label, 0) + 1
        return counts
