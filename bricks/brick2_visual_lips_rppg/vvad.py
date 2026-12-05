from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence, Tuple

import cv2
import numpy as np

from bricks.brick2_visual_lips_rppg.pipeline import N_BLENDSHAPES


@dataclass(frozen=True)
class VVADStatus:
    active: bool
    aperture_velocity: float
    buffer_ready: bool


class LipVVAD:
    """Kinematic Visual Voice Activity Detector over 30-frame blendshape sequence."""

    def __init__(self, window_frames: int = 30, velocity_threshold: float = 0.03) -> None:
        self.window_frames = window_frames
        self.velocity_threshold = velocity_threshold
        self._buffer: Deque[np.ndarray] = deque(maxlen=window_frames)
        self._prev_aperture: Optional[float] = None
        self._vel_history: Deque[float] = deque(maxlen=6)

    def push_blendshapes(self, bs_52: np.ndarray, jaw_open_idx: int = 25) -> VVADStatus:
        arr = np.asarray(bs_52, dtype=np.float32).reshape(-1)
        if arr.shape[0] != N_BLENDSHAPES:
            raise ValueError(f"Expected {N_BLENDSHAPES} blendshapes, got {arr.shape[0]}")
        self._buffer.append(arr)

        aperture = float(arr[jaw_open_idx])
        vel = 0.0 if self._prev_aperture is None else abs(aperture - self._prev_aperture)
        self._prev_aperture = aperture
        self._vel_history.append(vel)
        active = bool(max(self._vel_history) >= self.velocity_threshold)
        return VVADStatus(
            active=active,
            aperture_velocity=vel,
            buffer_ready=(len(self._buffer) == self.window_frames),
        )

    def get_window(self) -> Optional[np.ndarray]:
        if len(self._buffer) < self.window_frames:
            return None
        return np.stack(list(self._buffer), axis=0).astype(np.float32)


def crop_lip_roi_96x96(
    frame_bgr: np.ndarray,
    mouth_bbox: Optional[Tuple[int, int, int, int]] = None,
    apply_clahe: bool = True,
) -> np.ndarray:
    """Extract a 96x96 grayscale CLAHE-normalized lip ROI for the 3D-CNN baseline."""
    if frame_bgr.ndim == 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame_bgr

    h, w = gray.shape[:2]
    if mouth_bbox is not None:
        x1, y1, x2, y2 = mouth_bbox
        x1 = max(0, min(w - 2, int(x1)))
        y1 = max(0, min(h - 2, int(y1)))
        x2 = max(x1 + 2, min(w, int(x2)))
        y2 = max(y1 + 2, min(h, int(y2)))
        patch = gray[y1:y2, x1:x2]
    else:
        # Center-lower fallback box when explicit landmarks are not passed
        x1, x2 = int(w * 0.30), int(w * 0.70)
        y1, y2 = int(h * 0.55), int(h * 0.90)
        patch = gray[y1:y2, x1:x2]

    resized = cv2.resize(patch, (96, 96), interpolation=cv2.INTER_LINEAR)
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        resized = clahe.apply(resized)
    return np.ascontiguousarray(resized.astype(np.float32) / 255.0)
