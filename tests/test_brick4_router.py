from __future__ import annotations

import unittest

import numpy as np

from bricks.brick4_laya_router.calibrator import CalibratedChannelHead, calibrate_router_logits
from bricks.brick4_laya_router.conflict_generator import generate_conflict_dataset, split_scenario_arrays
from bricks.brick4_laya_router.continuous_learner import run_local_continuous_update
from bricks.brick4_laya_router.router import LayaRouterAdapter, RouterConfig


class TestBrick4Router(unittest.TestCase):
    def test_laya_valid_model_id_initialization(self) -> None:
        from core.schemas import AudioEventType, AudioPacket, TextDomain, TypistBiometricPacket, VisionPacket

        adapter = LayaRouterAdapter(RouterConfig(use_laya_model=True, laya_model_id="typed-decisions"))
        self.assertIsNotNone(adapter._laya_router)
        pkt = adapter.route(
            AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.90}]),
            VisionPacket(face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.88),
            TypistBiometricPacket(user_id="user_01", cosine_distance=0.16, is_genuine_candidate=True),
            requested_domain=TextDomain.ROBOT_COMMAND,
        )
        self.assertIsNotNone(pkt.winning_channel)
        self.assertGreater(pkt.answer_confidence, 0.0)

    def test_3000_scenario_generator_calibration_and_continuous_learner(self) -> None:
        scenarios = generate_conflict_dataset(n_total=300, seed=7)
        self.assertEqual(len(scenarios), 300)
        splits = split_scenario_arrays(scenarios)
        x_va, y_va, _ = splits["val"]
        x_te, y_te, _ = splits["test"]

        with self.assertRaises(ValueError):
            CalibratedChannelHead(in_dim=8, num_choices=11)

        head = CalibratedChannelHead(in_dim=8, num_choices=6)
        adapt = run_local_continuous_update(head, x_va, y_va, epochs=5)
        self.assertLessEqual(adapt.loss_after, adapt.loss_before + 1e-4)

        rng = np.random.default_rng(1)
        val_logits = np.zeros((100, 6), dtype=np.float64)
        val_y = np.arange(100) % 6
        val_logits[np.arange(100), val_y] = 5.0
        val_logits += rng.normal(0.0, 0.5, size=val_logits.shape)
        cal = calibrate_router_logits(val_logits, val_y, val_logits, val_y, max_selective_risk=0.02)
        self.assertLess(cal.ece_after, 0.10)
        self.assertLessEqual(cal.selective_risk_at_tau, 0.02)
