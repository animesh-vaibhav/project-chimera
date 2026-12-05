from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from bricks.brick6_neuromechfly.ascending_feedback import AscendingFeedbackPacket
from bricks.extensions.active_harvester import ActiveEdgeCaseHarvester
from bricks.extensions.bidirectional_feedback import apply_bidirectional_feedback
from bricks.extensions.cross_modal_distill import CrossModalDistiller
from bricks.extensions.fatigue_estimator import estimate_operator_fatigue
from bricks.extensions.xai_inspector import summarize_xai_explanations
from core.schemas import RobotCommand, RouterPacket


class TestExtensions(unittest.TestCase):
    def test_all_five_extensions(self) -> None:
        # 1. Bidirectional feedback
        fb = AscendingFeedbackPacket(
            step_idx=10,
            fly_x_mm=14.0,
            fly_y_mm=4.0,
            heading_rad=0.0,
            nearest_obstacle_mm=3.2,
            odor_intensity=0.5,
            tarsal_slip=0.1,
            obstacle_warning=True,
            out_of_perimeter=False,
        )
        act = apply_bidirectional_feedback(RouterPacket(routed_cmd=RobotCommand.WALK.value, abstain=False), fb)
        self.assertTrue(act.warning_active)
        self.assertEqual(act.adjusted_cmd, RobotCommand.STOP.value)

        # 2. Cross-modal distiller
        dist = CrossModalDistiller(min_audio_conf=0.85)
        self.assertTrue(dist.maybe_capture("WALK", 0.92, np.zeros((30, 52), dtype=np.float32)))
        self.assertFalse(dist.maybe_capture("WALK", 0.50, np.zeros((30, 52), dtype=np.float32)))
        self.assertEqual(dist.summary()["WALK"], 1)

        # 3. Active edge-case harvester
        with tempfile.TemporaryDirectory() as tmp:
            harv = ActiveEdgeCaseHarvester(queue_path=pathlib.Path(tmp) / "queue.jsonl")
            self.assertTrue(harv.maybe_harvest(RouterPacket(sequence_id=1, abstain=True, answer_confidence=0.68)))
            self.assertFalse(harv.maybe_harvest(RouterPacket(sequence_id=2, abstain=False, answer_confidence=0.90)))
            self.assertEqual(len(harv.load_all()), 1)

        # 4. Fatigue estimator
        fat = estimate_operator_fatigue([100.0, 280.0, 90.0, 410.0], blink_rate_per_min=35.0, gaze_away_fraction=0.8)
        self.assertTrue(fat.fatigued)
        self.assertEqual(fat.speed_cap, 0.5)

        # 5. XAI inspector
        bs = np.zeros(52, dtype=np.float32)
        bs[25] = 0.9
        spec = np.ones((3, 513, 47), dtype=np.float32)
        xai = summarize_xai_explanations(bs, spectrogram_3ch=spec)
        self.assertEqual(len(xai["top_blendshapes"]), 5)
        self.assertEqual(xai["top_blendshapes"][0]["name"], "bs_25")
        self.assertEqual(len(xai["top_freq_bands"]), 3)
