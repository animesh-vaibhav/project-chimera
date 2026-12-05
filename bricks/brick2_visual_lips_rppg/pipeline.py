from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import signal

SILENT_COMMANDS_9: Tuple[str, ...] = (
    "IDLE",
    "WALK",
    "STOP",
    "LEFT",
    "RIGHT",
    "BACK",
    "FORAGE",
    "GROOM",
    "FREEZE",
)

N_BLENDSHAPES = 52
KINEMATIC_DIM = 156


def compute_kinematic_156d(blendshapes: np.ndarray) -> np.ndarray:
    """Convert (T, 52) ARKit blendshapes into (T, 156) [val, delta, delta-delta]."""
    arr = np.asarray(blendshapes, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != N_BLENDSHAPES:
        raise ValueError(f"Expected (T, {N_BLENDSHAPES}) blendshapes, got {arr.shape}")
    if len(arr) == 0:
        return np.zeros((0, KINEMATIC_DIM), dtype=np.float32)
    delta = np.diff(arr, axis=0, prepend=arr[:1])
    delta2 = np.diff(delta, axis=0, prepend=delta[:1])
    return np.concatenate([arr, delta, delta2], axis=1).astype(np.float32)


class LipTCNClassifier(nn.Module):
    """Primary Brick 2 lightweight 1D-TCN over 156-dim blendshape kinematics."""

    def __init__(self, in_dim: int = KINEMATIC_DIM, n_classes: int = len(SILENT_COMMANDS_9)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, dilation=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, dilation=4, padding=4),
            nn.ReLU(),
        )
        self.head = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, 156) or (B, 156, T), got {tuple(x.shape)}")
        if x.shape[1] != KINEMATIC_DIM and x.shape[2] == KINEMATIC_DIM:
            x = x.transpose(1, 2)
        feat = self.net(x).mean(dim=-1)
        return self.head(feat)


class Lip3DCNNBaseline(nn.Module):
    """Comparative 96x96 grayscale lip-crop 3D-CNN baseline."""

    def __init__(self, n_classes: int = len(SILENT_COMMANDS_9)) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.head = nn.Linear(32, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x).flatten(1)
        return self.head(feat)


@dataclass
class FaceLandmarkerConfig:
    model_asset_path: str = "assets/face_landmarker.task"
    live_mode: str = "LIVE_STREAM"
    min_frame_interval_ms: int = 25


class FaceLandmarkerAdapter:
    """MediaPipe Tasks FaceLandmarker wrapper (never uses deprecated mp.solutions.face_mesh)."""

    def __init__(self, config: Optional[FaceLandmarkerConfig] = None) -> None:
        self.config = config or FaceLandmarkerConfig()
        self.last_timestamp_ms: int = -1
        self.dropped_frames: int = 0

    def asset_exists(self) -> bool:
        return pathlib.Path(self.config.model_asset_path).exists()

    def should_accept_frame(self, timestamp_ms: int) -> bool:
        """Enforce strictly increasing timestamps and drop stale/burst frames in LIVE_STREAM."""
        if timestamp_ms <= self.last_timestamp_ms:
            self.dropped_frames += 1
            return False
        if (
            self.config.live_mode == "LIVE_STREAM"
            and self.last_timestamp_ms >= 0
            and (timestamp_ms - self.last_timestamp_ms) < self.config.min_frame_interval_ms
        ):
            self.dropped_frames += 1
            return False
        self.last_timestamp_ms = timestamp_ms
        return True

    def build_options(self) -> object:
        """Build MediaPipe Tasks FaceLandmarkerOptions without touching deprecated mp.solutions."""
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        if not self.asset_exists():
            raise FileNotFoundError(f"Missing MediaPipe asset: {self.config.model_asset_path}")
        running_mode = (
            mp_vision.RunningMode.LIVE_STREAM
            if self.config.live_mode == "LIVE_STREAM"
            else mp_vision.RunningMode.VIDEO
        )
        base_opts = mp_python.BaseOptions(model_asset_path=self.config.model_asset_path)
        return mp_vision.FaceLandmarkerOptions(
            base_options=base_opts,
            running_mode=running_mode,
            output_face_blendshapes=True,
            num_faces=1,
        )


def rppg_pos_snr_estimate(rgb_means: np.ndarray, fps: float = 30.0) -> Dict[str, float]:
    """Exploratory POS rPPG heart-rate & SNR estimate (secondary liveness signal only)."""
    arr = np.asarray(rgb_means, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < int(fps * 3):
        return {"bpm": 0.0, "snr_db": -20.0}

    norm = arr / (np.mean(arr, axis=0, keepdims=True) + 1e-9)
    proj_s1 = norm[:, 1] - norm[:, 2]
    proj_s2 = norm[:, 1] + norm[:, 2] - 2.0 * norm[:, 0]
    alpha = (np.std(proj_s1) + 1e-9) / (np.std(proj_s2) + 1e-9)
    pulse = proj_s1 + alpha * proj_s2

    sos = signal.butter(3, [0.7, 3.0], btype="bandpass", fs=fps, output="sos")
    filtered = signal.sosfiltfilt(sos, pulse)
    freqs = np.fft.rfftfreq(len(filtered), d=1.0 / fps)
    psd = np.abs(np.fft.rfft(filtered)) ** 2
    band = (freqs >= 0.7) & (freqs <= 3.0)
    if not np.any(band):
        return {"bpm": 0.0, "snr_db": -20.0}
    band_psd = psd[band]
    band_freqs = freqs[band]
    peak_idx = int(np.argmax(band_psd))
    peak_pow = float(band_psd[peak_idx])
    noise_pow = float(np.mean(np.delete(band_psd, peak_idx)) + 1e-12) if len(band_psd) > 1 else 1e-12
    snr_db = float(10.0 * np.log10((peak_pow + 1e-12) / noise_pow))
    return {"bpm": float(band_freqs[peak_idx] * 60.0), "snr_db": snr_db}
