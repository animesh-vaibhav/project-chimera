from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from bricks.brick1_acoustic_key_id.collector import (
    CANONICAL_37_KEYS,
    PRE_PEAK_SAMPLES,
    SAMPLE_RATE,
    SLICE_SAMPLES,
    StereoKeystrokeCollector,
    normalize_canonical_key,
)
from bricks.brick1_acoustic_key_id.desk_tap import (
    DeskTapZonePipeline,
    Stage0EventGate,
    gcc_phat_parabolic_lag,
)
from bricks.brick1_acoustic_key_id.features import extract_features_3ch
from bricks.brick1_acoustic_key_id.models import (
    ECAPATDNNEmbedder,
    KeystrokeCoAtNetLite,
    KeystrokeResNet18,
    batch_hard_triplet_loss,
)
from bricks.brick1_acoustic_key_id.nlp_decoder import CANONICAL_37_VOCAB, decode_qwerty_streams
from bricks.brick1_acoustic_key_id.pack_shards import audit_brick1_provenance, pack_clean_v2_shards
from bricks.brick1_acoustic_key_id.privacy_shield import AcousticPrivacyShield, PrivacyShieldConfig
from core.schemas import AudioEventType, TextDomain


def _make_damped_burst(freq_hz: float, lag_samples: int = 0, fs: int = 48000, n: int = 4800) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / float(fs)
    center = 0.025
    env = np.exp(-np.abs(t - center) / 0.004) * (t >= center - 0.002)
    sig_l = 0.4 * env * np.sin(2.0 * np.pi * freq_hz * t)
    sig_r = np.roll(sig_l, lag_samples)
    return np.column_stack([sig_l, sig_r]).astype(np.float32)


class TestBrick1AudioAndNLP(unittest.TestCase):
    def test_features_3ch_shapes(self) -> None:
        audio = np.random.default_rng(0).normal(0.0, 0.05, size=(12000, 2)).astype(np.float32)
        stft3, mel3, cqt3 = extract_features_3ch(audio)
        self.assertEqual(stft3.shape, (3, 513, 47))
        self.assertEqual(mel3.shape, (3, 128, 47))
        self.assertEqual(cqt3.shape, (3, 84, 47))
        self.assertTrue(np.all(np.isfinite(stft3)))

    def test_canonical_37_keys(self) -> None:
        self.assertEqual(len(CANONICAL_37_KEYS), 37)
        self.assertEqual(normalize_canonical_key(type("K", (), {"char": "A"})()), "a")
        self.assertIsNone(normalize_canonical_key(type("K", (), {"char": "@"})()))

    def test_desk_tap_tdoa_and_hard_negatives(self) -> None:
        gate = Stage0EventGate(sample_rate=48000)

        # Low-mid damped desk tap on left (-3 samples) and right (+3 samples)
        left_tap = _make_damped_burst(freq_hz=500.0, lag_samples=3)   # R delayed -> lag = -3
        right_tap = _make_damped_burst(freq_hz=500.0, lag_samples=-3)  # L delayed -> lag = +3

        self.assertEqual(gate.classify(left_tap).event_type, AudioEventType.DESK_TAP)
        lag_l, _ = gcc_phat_parabolic_lag(left_tap, sample_rate=48000)
        lag_r, _ = gcc_phat_parabolic_lag(right_tap, sample_rate=48000)
        self.assertLess(lag_l, -1.5)
        self.assertGreater(lag_r, 1.5)

        pipe = DeskTapZonePipeline(sample_rate=48000)
        res_l = pipe.process_burst(left_tap, now_s=1.0)
        self.assertEqual(res_l["zone"], "TAP_LEFT")
        self.assertEqual(res_l["command"], "LEFT")

        res_r = pipe.process_burst(right_tap, now_s=2.5)
        self.assertEqual(res_r["zone"], "TAP_RIGHT")
        self.assertEqual(res_r["command"], "RIGHT")

        # Hard negatives: high-frequency Spacebar / Enter / mouse click transients
        hard_neg_keystroke = _make_damped_burst(freq_hz=8500.0, lag_samples=0)
        neg_out = pipe.process_burst(hard_neg_keystroke, now_s=4.0)
        self.assertEqual(neg_out["event_type"], AudioEventType.KEYSTROKE)
        self.assertTrue(neg_out["abstain"])
        self.assertIsNone(neg_out["command"])

        # Diffuse low-frequency ambient thud -> rejected
        t = np.arange(4800, dtype=np.float32) / 48000.0
        thud_mono = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
        thud = np.column_stack([thud_mono, thud_mono]).astype(np.float32)
        self.assertEqual(gate.classify(thud).event_type, AudioEventType.AMBIENT_THUD)

    def test_qwerty_beam_decoder_and_password_raw_stream(self) -> None:
        vocab_idx = {k: i for i, k in enumerate(CANONICAL_37_VOCAB)}

        def make_prob(primary: str, p1: float, secondary: str | None = None, p2: float = 0.0) -> np.ndarray:
            v = np.full(len(CANONICAL_37_VOCAB), 1e-4, dtype=np.float64)
            v[vocab_idx[primary]] = p1
            if secondary is not None:
                v[vocab_idx[secondary]] = p2
            return v / np.sum(v)

        # Simulate noisy acoustic probs for "walk" where 'a' nearly ties with adjacent 's'
        seq = [
            make_prob("w", 0.90),
            make_prob("s", 0.46, "a", 0.44),
            make_prob("l", 0.90),
            make_prob("k", 0.90),
        ]
        cmd_res = decode_qwerty_streams(seq, domain=TextDomain.ROBOT_COMMAND)
        self.assertEqual(cmd_res.streams["T=0.0"], "wslk")
        self.assertEqual(cmd_res.selected_text, "walk")
        self.assertFalse(cmd_res.nlp_bypassed)

        pwd_res = decode_qwerty_streams(seq, domain=TextDomain.PASSWORD_OR_CODE)
        self.assertEqual(pwd_res.selected_text, "wslk")
        self.assertTrue(pwd_res.nlp_bypassed)

    def test_read_only_provenance_audit(self) -> None:
        slices_dir = pathlib.Path("data/brick1_audio/slices")
        meta_dir = pathlib.Path("data/brick1_audio/metadata")
        if not slices_dir.exists():
            self.skipTest("Dataset directory not present")
        rep = audit_brick1_provenance(slices_dir, meta_dir)
        self.assertEqual(rep["total_slice_npz"], 4336)
        self.assertEqual(rep["v2_keystroke_npz"], 3998)
        self.assertEqual(rep["legacy_stroke_npz"], 338)
        self.assertEqual(rep["missing_referenced_npz_count"], 0)

        v2_clean_manifest = pathlib.Path("data/shards/brick1_keystrokes_v2_clean/shards_manifest.json")
        if v2_clean_manifest.exists():
            m = json.loads(v2_clean_manifest.read_text(encoding="utf-8"))
            self.assertEqual(m["total_clean_samples"], 3994)
            self.assertEqual(m["excluded_counts"]["non_v2_prefix"], 338)
            self.assertEqual(m["excluded_counts"]["duplicate_waveform"], 4)

    def test_collector_anchored_alignment_and_clean_v2_sharder(self) -> None:
        rec = StereoKeystrokeCollector(session_id="s1", user_id="u1", out_dir="experiments/phase0_hardware/collector_self_test")
        t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
        left_sig = 0.25 * np.exp(-((t - 0.50) ** 2) / (2 * 0.001 ** 2))
        left_sig += 0.45 * np.exp(-((t - 0.70) ** 2) / (2 * 0.001 ** 2))
        right_sig = np.roll(left_sig, 3)
        rec.ring_buffer = np.column_stack([left_sig, right_sig]).astype(np.float32)
        rec.write_idx = int(0.735 * SAMPLE_RATE)

        out = rec.extract_250ms_slice(event_ns=123456, anchor_idx=int(0.50 * SAMPLE_RATE))
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(out["audio"].shape, (SLICE_SAMPLES, 2))
        local_win = out["audio"][: PRE_PEAK_SAMPLES + 1440]
        peak_idx = int(np.argmax(np.sum(local_win ** 2, axis=1)))
        self.assertLessEqual(abs(peak_idx - PRE_PEAK_SAMPLES), 64)

        with tempfile.TemporaryDirectory() as tmp:
            sdir = pathlib.Path(tmp) / "slices"
            odir = pathlib.Path(tmp) / "shards"
            sdir.mkdir()
            rng = np.random.default_rng(5)
            wave = rng.normal(0.0, 0.05, (SLICE_SAMPLES, 2)).astype(np.float32)
            # Legacy 300ms stroke + duplicate + valid session_1/2/3 v2 files
            np.savez(sdir / "stroke_legacy.npz", audio=np.zeros((14400, 2), dtype=np.float32), label="Key.space")
            np.savez(sdir / "keystroke_session_1_u1_a_1.npz", audio=wave, label="a", session_id="session_1", user_id="u1", event_type="KEYSTROKE")
            np.savez(sdir / "keystroke_session_1_u1_a_dup.npz", audio=wave, label="a", session_id="session_1", user_id="u1", event_type="KEYSTROKE")
            np.savez(sdir / "keystroke_session_2_u1_b_2.npz", audio=rng.normal(0.0, 0.05, (SLICE_SAMPLES, 2)).astype(np.float32), label="b", session_id="session_2", user_id="u1", event_type="KEYSTROKE")
            np.savez(sdir / "keystroke_session_3_u2_c_3.npz", audio=rng.normal(0.0, 0.05, (SLICE_SAMPLES, 2)).astype(np.float32), label="c", session_id="session_3", user_id="u2", event_type="KEYSTROKE")

            rep = pack_clean_v2_shards(sdir, odir, feature_key="stft")
            self.assertEqual(rep["total_clean_samples"], 3)
            self.assertEqual(rep["excluded_counts"]["non_v2_prefix"], 1)
            self.assertEqual(rep["excluded_counts"]["duplicate_waveform"], 1)

            # Verify --aligned-only excludes misaligned & weak slices while keeping centered pulses
            sdir_al = pathlib.Path(tmp) / "slices_al"
            odir_al = pathlib.Path(tmp) / "shards_al"
            sdir_al.mkdir()
            w_good = np.zeros((SLICE_SAMPLES, 2), dtype=np.float32)
            w_good[PRE_PEAK_SAMPLES, :] = 0.25
            w_late = np.zeros((SLICE_SAMPLES, 2), dtype=np.float32)
            w_late[7000, :] = 0.25
            w_weak = np.zeros((SLICE_SAMPLES, 2), dtype=np.float32)
            w_weak[PRE_PEAK_SAMPLES, :] = 0.005
            np.savez(sdir_al / "keystroke_session_4_u1_a_1.npz", audio=w_good, label="a", session_id="session_4", user_id="u1", event_type="KEYSTROKE")
            np.savez(sdir_al / "keystroke_session_5_u1_b_2.npz", audio=w_late, label="b", session_id="session_5", user_id="u1", event_type="KEYSTROKE")
            np.savez(sdir_al / "keystroke_session_6_u1_c_3.npz", audio=w_weak, label="c", session_id="session_6", user_id="u1", event_type="KEYSTROKE")
            rep_al = pack_clean_v2_shards(
                sdir_al,
                odir_al,
                feature_key="stft",
                aligned_only=True,
                train_sessions=["session_4"],
                val_sessions=["session_5"],
                test_sessions=["session_6"],
            )
            self.assertEqual(rep_al["total_clean_samples"], 1)
            self.assertEqual(rep_al["excluded_counts"]["misaligned_peak_window"], 1)
            self.assertEqual(rep_al["excluded_counts"]["weak_peak_below_threshold"], 1)

            # Verify silence control accepts real silence_*.npz slices cleanly
            from bricks.brick1_acoustic_key_id.standalone_test import evaluate_silence_only_control

            sil_dir = pathlib.Path(tmp) / "silence_dir"
            sil_dir.mkdir()
            for idx in range(4):
                np.savez(
                    sil_dir / f"silence_s4_ctrl_{idx}.npz",
                    audio=rng.normal(0.0, 1e-4, (SLICE_SAMPLES, 2)).astype(np.float32),
                    event_type="SILENCE_CONTROL",
                    session_id="session_4",
                    user_id="silence_ctrl",
                )
            sil_rep = evaluate_silence_only_control(ECAPATDNNEmbedder(), n_pairs=40, silence_dir=sil_dir)
            self.assertEqual(sil_rep["source"], "recorded_room_silence")
            self.assertEqual(sil_rep["real_silence_files"], 4)

    def test_brick1_models_triplet_and_privacy_shield(self) -> None:
        x = torch.randn(4, 3, 513, 47)
        y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        self.assertEqual(tuple(KeystrokeResNet18()(x).shape), (4, 37))
        self.assertEqual(tuple(KeystrokeCoAtNetLite()(x).shape), (4, 37))
        emb = ECAPATDNNEmbedder()(x)
        self.assertEqual(tuple(emb.shape), (4, 128))
        norms = torch.linalg.norm(emb, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))
        loss = batch_hard_triplet_loss(emb, y, margin=0.20)
        self.assertTrue(torch.isfinite(loss))

        shield = AcousticPrivacyShield(PrivacyShieldConfig(enabled=True, volume=0.25))
        res = shield.apply(np.random.default_rng(0).normal(0.0, 0.05, (12000, 2)).astype(np.float32))
        self.assertEqual(res["masked"].shape, (12000, 2))
        self.assertTrue(np.isfinite(res["snr_db"]))
