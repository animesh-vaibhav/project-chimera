from __future__ import annotations

import time
from collections import deque
from typing import Deque, Optional

import numpy as np
import torch

from bricks.brick2_visual_lips_rppg.gaze_tracker import CoarseGazeAndBlinkTracker
from bricks.brick2_visual_lips_rppg.pipeline import (
    N_BLENDSHAPES,
    SILENT_COMMANDS_9,
    FaceLandmarkerAdapter,
    FaceLandmarkerConfig,
    LipTCNClassifier,
    compute_kinematic_156d,
    rppg_pos_snr_estimate,
)
from bricks.brick2_visual_lips_rppg.vvad import LipVVAD
from core.schemas import HardwareStatus, VisionPacket


def try_lock_camera_exposure(cap: object) -> dict[str, bool]:
    """Best-effort disable auto-exposure and auto-WB so rPPG chrominance stays stable."""
    import cv2

    results = {"auto_exposure_locked": False, "auto_wb_locked": False}
    try:
        results["auto_exposure_locked"] = bool(cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25))  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        results["auto_wb_locked"] = bool(cap.set(cv2.CAP_PROP_AUTO_WB, 0))  # type: ignore[attr-defined]
    except Exception:
        pass
    return results


class Brick2LivePipeline:
    """Single-pass Brick 2 vision orchestrator: FaceLandmarker -> V-VAD -> 1D-TCN + Gaze + rPPG."""

    def __init__(
        self,
        tcn_model: Optional[LipTCNClassifier] = None,
        rppg_window_frames: int = 240,
        fps: float = 30.0,
    ) -> None:
        self.adapter = FaceLandmarkerAdapter(FaceLandmarkerConfig(live_mode="LIVE_STREAM"))
        self.vvad = LipVVAD(window_frames=30, velocity_threshold=0.025)
        self.gaze = CoarseGazeAndBlinkTracker()
        self.tcn = tcn_model or LipTCNClassifier()
        self.tcn.eval()
        self.fps = fps
        self._rgb_skin_buf: Deque[np.ndarray] = deque(maxlen=rppg_window_frames)
        self._seq_id = 0

    def process_frame_features(
        self,
        blendshapes_52: np.ndarray,
        blendshape_map: Optional[dict[str, float]] = None,
        skin_rgb_mean: Optional[np.ndarray] = None,
        timestamp_ms: Optional[int] = None,
    ) -> Optional[VisionPacket]:
        ts_ms = int(time.monotonic() * 1000.0) if timestamp_ms is None else int(timestamp_ms)
        if not self.adapter.should_accept_frame(ts_ms):
            return None

        t0 = time.perf_counter()
        vvad_status = self.vvad.push_blendshapes(blendshapes_52)
        gaze_res = self.gaze.evaluate(blendshape_map)

        if skin_rgb_mean is not None:
            self._rgb_skin_buf.append(np.asarray(skin_rgb_mean, dtype=np.float64))

        rppg_bpm: Optional[float] = None
        rppg_snr: Optional[float] = None
        if len(self._rgb_skin_buf) >= int(self.fps * 3):
            est = rppg_pos_snr_estimate(np.stack(list(self._rgb_skin_buf), axis=0), fps=self.fps)
            rppg_bpm = est["bpm"]
            rppg_snr = est["snr_db"]

        cmd: Optional[str] = "IDLE"
        conf = 0.0
        if vvad_status.buffer_ready and vvad_status.active and gaze_res.gaze_zone != "LOOKING_AT_KEYBOARD":
            win = self.vvad.get_window()
            assert win is not None
            kin = compute_kinematic_156d(win)
            with torch.no_grad():
                logits = self.tcn(torch.from_numpy(kin).unsqueeze(0))
                probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            idx = int(np.argmax(probs))
            cmd = SILENT_COMMANDS_9[idx]
            conf = float(probs[idx])

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._seq_id += 1
        return VisionPacket(
            sequence_id=self._seq_id,
            hardware_status=HardwareStatus.ACTIVE,
            inference_latency_ms=dt_ms,
            face_present=True,
            lip_viseme_cmd=cmd,
            lip_cmd_confidence=conf,
            rppg_bpm=rppg_bpm,
            rppg_snr_db=rppg_snr,
            blink_liveness=gaze_res.blink_liveness,
            gaze_zone=gaze_res.gaze_zone,
        )
