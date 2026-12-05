from __future__ import annotations

import os
import pathlib
import threading
import time
import unittest

import numpy as np
import torch

from bricks.brick2_visual_lips_rppg.pipeline import (
    SILENT_COMMANDS_9,
    FaceLandmarkerAdapter,
    Lip3DCNNBaseline,
    LipTCNClassifier,
    compute_kinematic_156d,
    rppg_pos_snr_estimate,
)
from bricks.brick3_low_snr_restorer.restorer import (
    BRICK3_SAMPLE_RATE,
    UNet1DRestorer,
    derive_16khz_mono,
    si_sdr_db,
    simulate_degraded_transducer,
)
from bricks.brick4_laya_router.router import (
    LayaRouterAdapter,
    RouterConfig,
    calibrated_max_confidence,
)
from bricks.brick5_flybrain_snn.snn import (
    LiveSubConnectomeSNN,
    OfflineConnectomeBenchmarkConfig,
)
from bricks.brick6_neuromechfly.sim_bridge import (
    BrainToVNCMapper,
    FlyGymWorldAdapter,
    IPCCommandReceiver,
)
from core.schemas import (
    AudioEventType,
    AudioPacket,
    HardwareStatus,
    RobotCommand,
    RouterPacket,
    TextDomain,
    TypistBiometricPacket,
    VisionPacket,
    WinningChannel,
)
from core.vertical_slice import run_mock_vertical_slice


class TestBricks2To6AndVerticalSlice(unittest.TestCase):
    def test_brick2_kinematic_tcn_3dcnn_and_mediapipe_tasks(self) -> None:
        self.assertEqual(len(SILENT_COMMANDS_9), 9)
        bs = np.random.default_rng(1).uniform(0.0, 1.0, size=(30, 52)).astype(np.float32)
        kin = compute_kinematic_156d(bs)
        self.assertEqual(kin.shape, (30, 156))

        tcn = LipTCNClassifier()
        logits_tcn = tcn(torch.from_numpy(kin).unsqueeze(0))
        self.assertEqual(tuple(logits_tcn.shape), (1, 9))

        cnn3d = Lip3DCNNBaseline()
        lip_vid = torch.zeros((1, 1, 30, 96, 96), dtype=torch.float32)
        self.assertEqual(tuple(cnn3d(lip_vid).shape), (1, 9))

        adapter = FaceLandmarkerAdapter()
        self.assertTrue(adapter.asset_exists())
        opts = adapter.build_options()
        self.assertIsNotNone(opts)
        self.assertTrue(adapter.should_accept_frame(100))
        self.assertFalse(adapter.should_accept_frame(100))  # non-monotonic rejected
        self.assertFalse(adapter.should_accept_frame(110))  # burst dropped (<25ms)
        self.assertTrue(adapter.should_accept_frame(140))

        # Exploratory rPPG synthetic sine pulse (~72 BPM = 1.2 Hz)
        t = np.arange(30 * 8, dtype=np.float64) / 30.0
        pulse = 0.02 * np.sin(2.0 * np.pi * 1.2 * t)
        rgb = np.column_stack([120 + 0.2 * pulse, 140 + pulse, 110 - 0.3 * pulse])
        est = rppg_pos_snr_estimate(rgb, fps=30.0)
        self.assertGreater(est["snr_db"], 3.5)

    def test_brick3_explicit_16khz_derived_stream_and_unet(self) -> None:
        stereo_48k = np.random.default_rng(2).normal(0.0, 0.1, size=(12000, 2)).astype(np.float32)
        orig_copy = stereo_48k.copy()
        mono_16k = derive_16khz_mono(stereo_48k)
        self.assertTrue(np.array_equal(stereo_48k, orig_copy))  # Never mutates Brick 1 capture
        self.assertEqual(mono_16k.shape, (4000,))  # 250 ms @ 16 kHz

        t = np.arange(BRICK3_SAMPLE_RATE, dtype=np.float32) / float(BRICK3_SAMPLE_RATE)
        clean = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
        degraded = simulate_degraded_transducer(clean, snr_db=0.0)
        self.assertEqual(degraded.shape, clean.shape)
        self.assertLess(si_sdr_db(degraded, clean), 15.0)

        net = UNet1DRestorer()
        out = net(torch.from_numpy(degraded).unsqueeze(0).unsqueeze(0))
        self.assertEqual(tuple(out.shape), (1, 1, BRICK3_SAMPLE_RATE))

    def test_brick4_router_calibration_domain_and_abstention(self) -> None:
        conf = calibrated_max_confidence([0.85, 0.10, 0.05], temperature=1.0)
        self.assertAlmostEqual(conf, 0.85, places=5)
        softer = calibrated_max_confidence([0.85, 0.10, 0.05], temperature=2.0)
        self.assertLess(softer, conf)

        router = LayaRouterAdapter(RouterConfig(abstain_threshold=0.72, eer_threshold=0.34))
        # Password domain retains raw text and bypasses NLP
        rp_pwd = router.route(
            AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="x9_q2", top_k=[{"token": "x", "probability": 0.9}]),
            VisionPacket(face_present=True, gaze_zone="LOOKING_AT_KEYBOARD", lip_viseme_cmd="WALK", lip_cmd_confidence=0.9),
            TypistBiometricPacket(user_id="user_01", cosine_distance=0.15, is_genuine_candidate=True),
            requested_domain=TextDomain.PASSWORD_OR_CODE,
        )
        self.assertTrue(rp_pwd.nlp_bypassed)
        self.assertEqual(rp_pwd.raw_cmd, "x9_q2")

        # Low confidence triggers abstention
        rp_abs = router.route(
            AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.40}]),
            VisionPacket(face_present=False),
            TypistBiometricPacket(user_id="user_01", cosine_distance=0.15, is_genuine_candidate=True),
        )
        self.assertTrue(rp_abs.abstain)
        self.assertEqual(rp_abs.winning_channel, WinningChannel.ABSTAIN_STATIONARY.value)
        self.assertEqual(rp_abs.routed_cmd, RobotCommand.IDLE.value)

    def test_brick5_snn_split_and_latency(self) -> None:
        with self.assertRaises(ValueError):
            LiveSubConnectomeSNN(n_neurons=10000)  # Rejects full-brain size in live loop
        snn = LiveSubConnectomeSNN(n_neurons=2400)
        pkt = snn.step_from_router(RouterPacket(routed_cmd="WALK", abstain=False))
        self.assertEqual(pkt.runtime_profile, "live_subconnectome")
        self.assertLess(pkt.inference_latency_ms, 500.0)

        off = OfflineConnectomeBenchmarkConfig()
        self.assertGreater(off.n_neurons, 100000)

    def test_brick6_vnc_ipc_and_flygym_api_contract(self) -> None:
        mapper = BrainToVNCMapper()
        r_freeze = RouterPacket(routed_cmd="FREEZE", auth_status="IMPOSTOR_LOCKOUT", abstain=False)
        from core.schemas import FlyBrainPacket

        b_freeze = FlyBrainPacket(bio_freeze=True)
        drive = mapper.map_command(r_freeze, b_freeze)
        self.assertTrue(drive.bio_freeze)
        self.assertEqual(drive.left_drive, 0.0)
        self.assertEqual(drive.leg_kp, 400.0)

        ipc = IPCCommandReceiver(maxlen=4, stale_timeout_s=0.1)
        ipc.push(drive, now_s=1.0)
        self.assertEqual(ipc.poll_latest(now_s=1.05).mode, "BIO_FREEZE")
        self.assertEqual(ipc.poll_latest(now_s=1.5).mode, "STALE_TIMEOUT_FREEZE")

        adapter = FlyGymWorldAdapter(require_main_thread=True)
        errs = []

        def worker_thread() -> None:
            try:
                adapter.assert_thread_ownership()
            except RuntimeError as e:
                errs.append(e)

        t = threading.Thread(target=worker_thread)
        t.start()
        t.join()
        self.assertEqual(len(errs), 1)

        if os.environ.get("RUN_FLYGYM_SMOKE") == "1":
            world = adapter.create_flat_world()
            sim = adapter.create_simulation(world)
            self.assertIsNotNone(sim)

    def test_mock_first_vertical_slice_end_to_end(self) -> None:
        out_path = pathlib.Path("experiments/system_pnc_integration/test_vertical_slice.jsonl")
        rows = run_mock_vertical_slice(ticks=6, replay_out=out_path)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["winning_channel"], "FUSED_MULTIMODAL")
        self.assertEqual(rows[1]["winning_channel"], "LIP_KINEMATIC")
        self.assertEqual(rows[2]["winning_channel"], "DESK_SURFACE_TAP")
        self.assertTrue(rows[3]["nlp_bypassed"])
        self.assertTrue(rows[4]["abstain"])
        self.assertTrue(rows[5]["bio_freeze"])
        self.assertTrue(out_path.exists())
        out_path.unlink(missing_ok=True)
