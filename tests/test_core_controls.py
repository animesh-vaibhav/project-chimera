from __future__ import annotations

import pathlib
import unittest

import numpy as np

from bricks.brick4_laya_router.router import LayaRouterAdapter, RouterConfig
from core.fsm import ChimeraFSM, SystemMode
from core.kill_switch import KillSwitchController
from core.onnx_runner import OnnxRunner
from core.schemas import (
    AudioEventType,
    AudioPacket,
    HardwareStatus,
    RobotCommand,
    TextDomain,
    TypistBiometricPacket,
    VisionPacket,
)
from scripts.calibrate_room import compute_calibration_profile
from scripts.check_hardware import collect_hardware_report


class TestCoreControls(unittest.TestCase):
    def test_kill_switch_gates_and_noise_slider(self) -> None:
        ks = KillSwitchController()
        ks.update(internal_mic_on=False, degraded_transducer_on=False, synthetic_noise_level=0.75)
        a_in = AudioPacket(
            event_type=AudioEventType.KEYSTROKE,
            key_token="WALK",
            top_k=[{"token": "WALK", "probability": 0.9}],
        )
        a_out = ks.gate_audio(a_in)
        self.assertEqual(a_out.hardware_status, HardwareStatus.KILLED_BY_SWITCH)
        self.assertEqual(a_out.event_type, AudioEventType.SILENCE)
        self.assertIsNone(a_out.key_token)

        # Degraded transducer active while mic killed
        ks.update(degraded_transducer_on=True, synthetic_noise_level=0.5)
        a_deg = ks.gate_audio(a_in)
        self.assertTrue(a_deg.degraded_transducer)
        self.assertEqual(a_deg.hardware_status, HardwareStatus.DEGRADED)
        self.assertLess(a_deg.top_k[0]["probability"], 0.9)

        # Keyboard off switches timing source to acoustic_ipi_only
        ks.update(keyboard_input_on=False, internal_mic_on=True)
        b_out = ks.gate_biometric(TypistBiometricPacket(user_id="user_01", cosine_distance=0.2, is_genuine_candidate=True))
        self.assertEqual(b_out.timing_source, "acoustic_ipi_only")

    def test_fsm_mutual_exclusion_and_router_confidence_no_complement_flip(self) -> None:
        fsm = ChimeraFSM()
        a_tap = AudioPacket(event_type=AudioEventType.DESK_TAP, key_token="WALK", desk_tap_cmd="LEFT")
        v_kbd = VisionPacket(face_present=True, gaze_zone="LOOKING_AT_KEYBOARD", lip_viseme_cmd="RIGHT", lip_cmd_confidence=0.95)
        a_clean, v_clean, allow_nlp, suppress_lips = fsm.sanitize_inputs(a_tap, v_kbd)
        self.assertIsNone(a_clean.key_token)
        self.assertFalse(allow_nlp)
        self.assertTrue(suppress_lips)
        self.assertIsNone(v_clean.lip_viseme_cmd)

        # Regression test: confidence < 0.50 must NOT flip to 1 - p (e.g., 0.42 -> 0.58)
        router = LayaRouterAdapter(RouterConfig(abstain_threshold=0.72, temperature=1.0))
        rp = router.route(
            AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.42}]),
            VisionPacket(face_present=True, lip_viseme_cmd="STOP", lip_cmd_confidence=0.45),
            TypistBiometricPacket(user_id="user_01", cosine_distance=0.15, is_genuine_candidate=True),
        )
        self.assertTrue(rp.abstain)
        self.assertEqual(rp.routed_cmd, RobotCommand.IDLE.value)
        self.assertAlmostEqual(rp.answer_confidence, 0.45, places=5)

        dec = fsm.evaluate_router_state(rp, allow_nlp=True, suppress_lips=False)
        self.assertEqual(dec.mode, SystemMode.ABSTAIN_STATIONARY)

    def test_hardware_check_calibration_and_onnx_runner_guard(self) -> None:
        rep = collect_hardware_report(probe_live_devices=False)
        self.assertTrue(rep["checks"]["onnxruntime"]["ok"])
        self.assertTrue(rep["checks"]["mediapipe"]["ok"])
        self.assertTrue(rep["checks"]["flygym_mujoco"]["ok"])

        prof = compute_calibration_profile(
            np.zeros((4800, 2), dtype=np.float32),
            np.full(10, 120.0, dtype=np.float32),
        )
        self.assertTrue(prof["lighting_stable"])

        with self.assertRaises(FileNotFoundError):
            OnnxRunner(pathlib.Path("assets/nonexistent_model.onnx"))
