from __future__ import annotations

import math
import pathlib
import tempfile
import unittest

from pydantic import ValidationError

from core.bus import TelemetryBus
from core.config import load_chimera_config
from core.runtime import FaultIsolatedWorker, SessionReplayer, apply_thread_caps, create_onnx_session_options
from core.schemas import (
    AudioPacket,
    FlyBrainPacket,
    HardwareStatus,
    RobotCommand,
    RouterPacket,
    TextDomain,
    VisionPacket,
    WinningChannel,
)


class TestEnvironmentAndContracts(unittest.TestCase):
    def test_key_imports_and_onnx_providers(self) -> None:
        import flygym
        import laya
        import mediapipe as mp
        import mujoco
        import onnxruntime as ort
        import snntorch
        import torch

        providers = ort.get_available_providers()
        self.assertIn("CPUExecutionProvider", providers)
        self.assertTrue(hasattr(flygym, "Simulation"))
        self.assertTrue(hasattr(laya, "LayaRouter"))
        self.assertTrue(hasattr(mp, "tasks"))
        self.assertTrue(hasattr(mujoco, "__version__"))
        self.assertTrue(hasattr(torch, "__version__"))
        self.assertTrue(hasattr(snntorch, "Leaky"))

    def test_load_chimera_config_contract(self) -> None:
        cfg = load_chimera_config("chimera_config.yaml")
        self.assertEqual(cfg.hardware.audio.sample_rate, 48000)
        self.assertEqual(cfg.hardware.audio.channels, 2)
        self.assertEqual(len(cfg.bricks.brick2_visual_lips_rppg.commands), 8)
        self.assertEqual(cfg.bricks.brick3_low_snr_restorer.derived_sample_rate, 16000)
        self.assertEqual(cfg.bricks.brick3_low_snr_restorer.derived_channels, 1)
        self.assertLessEqual(cfg.bricks.brick4_laya_router.max_choices_per_head, 10)
        self.assertLessEqual(len(WinningChannel), 10)
        self.assertLessEqual(len(TextDomain), 10)
        self.assertLessEqual(len(RobotCommand), 10)

    def test_schemas_reject_nan_inf_and_negative_timestamps(self) -> None:
        with self.assertRaises(ValidationError):
            AudioPacket(peak_amplitude=float("nan"))
        with self.assertRaises(ValidationError):
            VisionPacket(lip_cmd_confidence=float("inf"))
        with self.assertRaises(ValidationError):
            RouterPacket(answer_confidence=float("-inf"))
        with self.assertRaises(ValidationError):
            FlyBrainPacket(p9_firing=float("nan"))
        with self.assertRaises(ValidationError):
            AudioPacket(timestamp_ns=-1)
        with self.assertRaises(ValidationError):
            AudioPacket(acoustic_probs=[0.5, float("nan")])
        with self.assertRaises(ValidationError):
            AudioPacket(acoustic_probs=[1.5])

    def test_bus_monotonic_timestamps_and_fault_isolated_worker(self) -> None:
        bus = TelemetryBus(ring_maxlen=3)
        p1 = AudioPacket(timestamp_ns=1000, sequence_id=1)
        bus.publish_audio(p1)
        with self.assertRaises(ValueError):
            bus.publish_audio(AudioPacket(timestamp_ns=999, sequence_id=2))
        self.assertEqual(bus.rejected_packet_count, 1)

        def failing_sensor() -> None:
            raise OSError("Simulated camera unplug")

        worker = FaultIsolatedWorker("brick2_vision", bus, failing_sensor)
        self.assertIsNone(worker.step())
        self.assertEqual(worker.error_count, 1)
        self.assertEqual(bus.brick_status["brick2_vision"], HardwareStatus.HARDWARE_MISSING)

    def test_runtime_thread_caps_and_replayer(self) -> None:
        caps = apply_thread_caps(omp_threads=2, torch_threads=2, cv2_threads=2)
        self.assertEqual(caps["omp"], 2)
        self.assertEqual(caps["torch"], 2)
        opts = create_onnx_session_options(intra_op_threads=2)
        self.assertEqual(opts.intra_op_num_threads, 2)

        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "replay.jsonl"
            rep = SessionReplayer(p)
            n = rep.write_records([{"tick": 0, "cmd": "WALK"}, {"tick": 1, "cmd": "STOP"}])
            self.assertEqual(n, 2)
            loaded = rep.read_records()
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[1]["cmd"], "STOP")
