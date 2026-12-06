from __future__ import annotations

import unittest

import numpy as np

from bricks.brick2_visual_lips_rppg.gaze_tracker import CoarseGazeAndBlinkTracker
from bricks.brick2_visual_lips_rppg.live_runner import Brick2LivePipeline
from bricks.brick2_visual_lips_rppg.vvad import LipVVAD, crop_lip_roi_96x96


class TestBrick2Pipeline(unittest.TestCase):
    def test_vvad_and_96x96_clahe_roi(self) -> None:
        vvad = LipVVAD(window_frames=30, velocity_threshold=0.03)
        for i in range(29):
            bs = np.zeros(52, dtype=np.float32)
            bs[25] = 0.02 if i < 20 else 0.15
            st = vvad.push_blendshapes(bs)
            self.assertFalse(st.buffer_ready)
        bs_last = np.zeros(52, dtype=np.float32)
        bs_last[25] = 0.20
        st_last = vvad.push_blendshapes(bs_last)
        self.assertTrue(st_last.buffer_ready)
        self.assertTrue(st_last.active)
        self.assertEqual(vvad.get_window().shape, (30, 52))

        frame = np.random.default_rng(0).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        roi = crop_lip_roi_96x96(frame, apply_clahe=True)
        self.assertEqual(roi.shape, (96, 96))
        self.assertEqual(roi.dtype, np.float32)
        self.assertGreaterEqual(float(roi.min()), 0.0)
        self.assertLessEqual(float(roi.max()), 1.0)

    def test_gaze_suppression_blink_liveness_and_live_pipeline(self) -> None:
        tracker = CoarseGazeAndBlinkTracker()
        kbd = tracker.evaluate({"eyeLookDownLeft": 0.85, "eyeLookDownRight": 0.85, "eyeBlinkLeft": 0.6, "eyeBlinkRight": 0.6})
        self.assertEqual(kbd.gaze_zone, "LOOKING_AT_KEYBOARD")
        self.assertTrue(kbd.blink_detected)

        pipe = Brick2LivePipeline()
        t = np.arange(30, dtype=np.float64) / 30.0
        pkt_last = None
        for i in range(30):
            bs = np.zeros(52, dtype=np.float32)
            bs[25] = 0.05 if i < 15 else 0.25
            pkt = pipe.process_frame_features(
                bs,
                blendshape_map={"eyeLookDownLeft": 0.1, "eyeLookDownRight": 0.1, "eyeBlinkLeft": 0.1 if i % 2 == 0 else 0.3},
                skin_rgb_mean=np.array([120.0, 140.0 + np.sin(2 * np.pi * 1.2 * t[i]), 110.0]),
                timestamp_ms=100 + i * 33,
            )
            pkt_last = pkt
        self.assertIsNotNone(pkt_last)
        assert pkt_last is not None
        self.assertEqual(pkt_last.gaze_zone, "CENTER")
        self.assertIsNotNone(pkt_last.lip_viseme_cmd)
        self.assertLess(pkt_last.inference_latency_ms, 250.0)

        # Real FaceLandmarker BGR image path safely handles no-face frame
        blank_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
        pkt_noface = pipe.process_bgr_frame(blank_bgr, timestamp_ms=5000)
        self.assertIsNotNone(pkt_noface)
        assert pkt_noface is not None
        self.assertFalse(pkt_noface.face_present)
        self.assertEqual(pkt_noface.lip_viseme_cmd, "IDLE")
