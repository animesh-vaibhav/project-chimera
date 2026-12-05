from __future__ import annotations

import pathlib
import tempfile
import time
import unittest

from bricks.brick6_neuromechfly.process_b_runner import ProcessBRunner
from core.process_a_runner import ProcessARunner
from core.schemas import (
    AudioEventType,
    AudioPacket,
    HardwareStatus,
    RobotCommand,
    TypistBiometricPacket,
    VisionPacket,
    WinningChannel,
)


class TestPnCIntegration(unittest.TestCase):
    def test_pnc_tiers_failover_latency_and_dual_process_udp_ipc(self) -> None:
        proc_b = ProcessBRunner(cmd_port=0, use_mujoco=False, stale_timeout_s=0.3)
        proc_b.init_simulation()
        with tempfile.TemporaryDirectory() as tmp:
            proc_a = ProcessARunner(
                udp_cmd_port=proc_b.actual_cmd_port,
                harvester_path=pathlib.Path(tmp) / "active.jsonl",
            )
            try:
                # Tier 5: Full CHIMERA consensus -> WALK
                r1 = proc_a.process_tick(
                    AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.92}]),
                    VisionPacket(face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.90),
                    TypistBiometricPacket(user_id="user_01", cosine_distance=0.18, is_genuine_candidate=True),
                )
                self.assertEqual(r1["winning_channel"], WinningChannel.FUSED_MULTIMODAL.value)
                self.assertLess(r1["tick_latency_ms"], 200.0)
                time.sleep(0.01)
                sb1 = proc_b.step_once(dt_s=0.02)
                self.assertEqual(sb1["mode"], "WALK")

                # Kill mic -> failover to Brick 2 LIP_KINEMATIC <= 200 ms
                proc_a.kill_switches.update(internal_mic_on=False)
                r2 = proc_a.process_tick(
                    AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.92}]),
                    VisionPacket(face_present=True, lip_viseme_cmd="LEFT", lip_cmd_confidence=0.88),
                    TypistBiometricPacket(user_id="user_01", cosine_distance=0.18, is_genuine_candidate=True),
                )
                self.assertEqual(r2["winning_channel"], WinningChannel.LIP_KINEMATIC.value)
                self.assertEqual(r2["routed_cmd"], RobotCommand.LEFT.value)
                self.assertLess(r2["tick_latency_ms"], 200.0)

                # High synthetic noise -> ABSTAIN_STATIONARY <= 150 ms
                proc_a.kill_switches.update(internal_mic_on=True, synthetic_noise_level=0.80)
                r3 = proc_a.process_tick(
                    AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.90}]),
                    VisionPacket(face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.90),
                    TypistBiometricPacket(user_id="user_01", cosine_distance=0.18, is_genuine_candidate=True),
                )
                self.assertTrue(r3["abstain"])
                self.assertEqual(r3["winning_channel"], WinningChannel.ABSTAIN_STATIONARY.value)
                self.assertLess(r3["tick_latency_ms"], 150.0)

                # Impostor lockout -> Bio-Freeze <= 100 ms across UDP IPC
                proc_a.kill_switches.update(synthetic_noise_level=0.0)
                r4 = proc_a.process_tick(
                    AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.90}]),
                    VisionPacket(face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.90),
                    TypistBiometricPacket(user_id="impostor", cosine_distance=0.72, is_genuine_candidate=False),
                )
                self.assertTrue(r4["bio_freeze"])
                time.sleep(0.01)
                sb4 = proc_b.step_once(dt_s=0.02)
                self.assertTrue(sb4["bio_freeze"])
                self.assertLess(proc_b.freeze_latencies_ms[-1], 100.0)

                # Config-driven PnC Duo (B2+B4) disables B1 & B5 cleanly
                proc_a.set_pnc_profile(brick1=False, brick2=True, brick4=True, brick5=False, brick6=True)
                r5 = proc_a.process_tick(
                    AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.95}]),
                    VisionPacket(face_present=True, lip_viseme_cmd="RIGHT", lip_cmd_confidence=0.89),
                    TypistBiometricPacket(user_id="user_01", cosine_distance=0.15, is_genuine_candidate=True),
                )
                self.assertEqual(r5["winning_channel"], WinningChannel.LIP_KINEMATIC.value)
                self.assertEqual(r5["routed_cmd"], RobotCommand.RIGHT.value)
            finally:
                proc_a.close()
                proc_b.close()
