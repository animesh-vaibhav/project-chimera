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
        self.image_adapter = FaceLandmarkerAdapter(FaceLandmarkerConfig(live_mode="VIDEO"))
        self._landmarker = None
        self.vvad = LipVVAD(window_frames=30, velocity_threshold=0.025)
        self.gaze = CoarseGazeAndBlinkTracker()
        self.tcn = tcn_model or LipTCNClassifier()
        self.tcn.eval()
        self.fps = fps
        self._rgb_skin_buf: Deque[np.ndarray] = deque(maxlen=rppg_window_frames)
        self._seq_id = 0

    def _get_image_landmarker(self) -> object:
        if self._landmarker is None:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self.adapter.config.model_asset_path),
                running_mode=mp_vision.RunningMode.IMAGE,
                output_face_blendshapes=True,
                num_faces=1,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        return self._landmarker

    def process_bgr_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> Optional[VisionPacket]:
        """Extract MediaPipe FaceLandmarker 52 blendshapes & skin RGB from a BGR frame."""
        import cv2
        import mediapipe as mp

        ts_ms = int(time.monotonic() * 1000.0) if timestamp_ms is None else int(timestamp_ms)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        lm = self._get_image_landmarker()
        res = lm.detect(mp_img)  # type: ignore[attr-defined]
        if not res.face_landmarks or not res.face_blendshapes:
            if not self.adapter.should_accept_frame(ts_ms):
                return None
            self._seq_id += 1
            return VisionPacket(
                sequence_id=self._seq_id,
                hardware_status=HardwareStatus.ACTIVE,
                face_present=False,
                lip_viseme_cmd="IDLE",
                lip_cmd_confidence=0.0,
            )

        cats = res.face_blendshapes[0]
        bs_vec = np.array([float(c.score) for c in cats[:N_BLENDSHAPES]], dtype=np.float32)
        bs_map = {str(c.category_name): float(c.score) for c in cats}
        h, w = rgb.shape[:2]
        forehead = rgb[max(0, int(h * 0.15)) : max(1, int(h * 0.30)), max(0, int(w * 0.38)) : max(1, int(w * 0.62))]
        skin_mean = np.mean(forehead.reshape(-1, 3), axis=0) if forehead.size else np.array([120.0, 120.0, 120.0])
        return self.process_frame_features(bs_vec, blendshape_map=bs_map, skin_rgb_mean=skin_mean, timestamp_ms=ts_ms)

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
