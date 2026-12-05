from __future__ import annotations

import pathlib
import unittest

import numpy as np

from bricks.brick1_acoustic_key_id.collector import CANONICAL_37_KEYS, normalize_canonical_key
from bricks.brick1_acoustic_key_id.desk_tap import (
    DeskTapZonePipeline,
    Stage0EventGate,
    gcc_phat_parabolic_lag,
)
from bricks.brick1_acoustic_key_id.features import extract_features_3ch
from bricks.brick1_acoustic_key_id.nlp_decoder import CANONICAL_37_VOCAB, decode_qwerty_streams
from bricks.brick1_acoustic_key_id.pack_shards import audit_brick1_provenance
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
