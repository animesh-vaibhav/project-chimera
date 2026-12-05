from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Dict

import numpy as np


def compute_calibration_profile(
    audio_samples: np.ndarray,
    frame_luma_means: np.ndarray,
    sample_rate: int = 48000,
) -> Dict[str, Any]:
    """Compute room acoustic noise floor and ambient lighting baseline."""
    arr = np.asarray(audio_samples, dtype=np.float32)
    if arr.size == 0:
        rms = 0.0
        peak = 0.0
    else:
        rms = float(np.sqrt(np.mean(arr ** 2)))
        peak = float(np.max(np.abs(arr)))

    luma = np.asarray(frame_luma_means, dtype=np.float32)
    mean_luma = float(np.mean(luma)) if luma.size else 0.0
    std_luma = float(np.std(luma)) if luma.size else 0.0

    return {
        "sample_rate": int(sample_rate),
        "ambient_rms": rms,
        "ambient_peak": peak,
        "recommended_keystroke_min_peak": max(0.02, round(peak * 1.5, 4)),
        "ambient_luma_mean": mean_luma,
        "ambient_luma_std": std_luma,
        "lighting_stable": bool(std_luma < 15.0),
    }


def run_live_calibration(duration_s: float = 3.0, out_path: pathlib.Path = pathlib.Path("experiments/phase0_hardware/room_calibration.json")) -> Dict[str, Any]:
    import cv2
    import sounddevice as sd

    frames = int(duration_s * 48000)
    rec = sd.rec(frames, samplerate=48000, channels=2, dtype="float32")
    lumas = []
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap.isOpened():
        for _ in range(max(5, int(duration_s * 10))):
            ok, frame = cap.read()
            if ok and frame is not None:
                lumas.append(float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))))
        cap.release()
    sd.wait()

    profile = compute_calibration_profile(rec, np.asarray(lumas, dtype=np.float32))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile ambient room audio noise floor and lighting.")
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        rng = np.random.default_rng(0)
        prof = compute_calibration_profile(rng.normal(0.0, 0.002, (48000, 2)).astype(np.float32), np.full(30, 128.0))
        assert prof["lighting_stable"] and prof["ambient_rms"] < 0.01
        print("ROOM_CALIBRATION_SELF_TEST_PASS", json.dumps(prof))
    else:
        print(json.dumps(run_live_calibration(duration_s=args.duration), indent=2))
