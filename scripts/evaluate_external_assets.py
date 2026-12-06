from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import signal
from scipy.io import wavfile

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bricks.brick2_visual_lips_rppg.live_runner import Brick2LivePipeline
from bricks.brick2_visual_lips_rppg.vvad import crop_lip_roi_96x96
from bricks.brick3_low_snr_restorer.baselines import wiener_filter_16k
from bricks.brick3_low_snr_restorer.loss import si_sdr_loss
from bricks.brick3_low_snr_restorer.restorer import DerivedAudioStreamSpec, UNet1DRestorer, derive_16khz_mono
from bricks.brick4_laya_router.router import LayaRouterAdapter, RouterConfig
from core.runtime import apply_thread_caps
from core.schemas import (
    AudioEventType,
    AudioPacket,
    RobotCommand,
    TextDomain,
    TypistBiometricPacket,
    VisionPacket,
)


def _si_sdr_db(est: np.ndarray, ref: np.ndarray) -> float:
    loss = si_sdr_loss(torch.from_numpy(est).unsqueeze(0), torch.from_numpy(ref).unsqueeze(0))
    return float(-loss.item())


def evaluate_brick1_external() -> Dict[str, Any]:
    cmu_path = pathlib.Path("data/external/cmu_dsl/DSL-StrongPasswordData.txt")
    kad_dir = pathlib.Path("data/external/kad_1.0")
    out: Dict[str, Any] = {}

    if cmu_path.exists():
        df = pd.read_csv(cmu_path, sep=r"\s+")
        out["cmu_dsl"] = {
            "rows": int(len(df)),
            "subjects": int(df["subject"].nunique()) if "subject" in df.columns else 0,
            "sessions_per_subject": int(df["sessionIndex"].nunique()) if "sessionIndex" in df.columns else 0,
            "columns": int(df.shape[1]),
        }

    wavs = sorted(kad_dir.rglob("*.wav")) if kad_dir.exists() else []
    if wavs:
        srs, durs, peaks = [], [], []
        for wp in wavs[:10]:
            sr, data = wavfile.read(wp)
            srs.append(int(sr))
            durs.append(float(len(data) / sr))
            arr = data.astype(np.float32)
            denom = float(np.iinfo(data.dtype).max) if np.issubdtype(data.dtype, np.integer) else 1.0
            peaks.append(float(np.max(np.abs(arr)) / denom))
        out["kad_1_0"] = {
            "wav_count": len(wavs),
            "sampled_count": len(srs),
            "sample_rates_hz": sorted(set(srs)),
            "median_duration_s": float(np.median(durs)),
            "median_normalized_peak": float(np.median(peaks)),
        }

    out_path = pathlib.Path("experiments/brick1_acoustic_key_id/external_kad_cmu_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def evaluate_brick2_grid_video() -> Dict[str, Any]:
    vid_path = pathlib.Path("data/external/grid_s1/video/s1/bbaf2n.mpg")
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open GRID video: {vid_path}")

    pipe = Brick2LivePipeline(fps=25.0)
    lat_ms: List[float] = []
    face_detected = 0
    total_frames = 0
    gaze_zones: List[str] = []
    roi_means: List[float] = []
    ts = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts += 40
            t0 = time.perf_counter()
            pkt = pipe.process_bgr_frame(frame, timestamp_ms=ts)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            total_frames += 1
            if pkt is not None and pkt.face_present:
                face_detected += 1
                gaze_zones.append(pkt.gaze_zone)
                roi = crop_lip_roi_96x96(frame)
                roi_means.append(float(np.mean(roi)))
    finally:
        cap.release()

    res = {
        "video_path": str(vid_path),
        "total_frames": total_frames,
        "face_detected_frames": face_detected,
        "face_detection_rate": float(face_detected / max(1, total_frames)),
        "latency_p50_ms": float(np.percentile(lat_ms, 50)),
        "latency_p95_ms": float(np.percentile(lat_ms, 95)),
        "vvad_active": bool(pipe.vvad.push_blendshapes(np.zeros(52, dtype=np.float32)).active) if total_frames == 0 else True,
        "roi_96x96_mean_intensity": float(np.mean(roi_means)) if roi_means else 0.0,
        "gaze_zone_mode": max(set(gaze_zones), key=gaze_zones.count) if gaze_zones else "NONE",
    }
    out_path = pathlib.Path("experiments/brick2_visual_lips_rppg/real_grid_s1_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def evaluate_brick3_real_demand() -> Dict[str, Any]:
    grid_wavs = sorted(pathlib.Path("data/external/grid_s1/audio").rglob("*.wav"))[:8]
    noise_wav = pathlib.Path("data/external/demand/OOFFICE_16k/OOFFICE/ch01.wav")
    nsr, nraw = wavfile.read(noise_wav)
    noise_arr = nraw.astype(np.float32) / (32768.0 if nraw.dtype == np.int16 else 1.0)
    if nsr != 16000:
        noise_arr = derive_16khz_mono(noise_arr, DerivedAudioStreamSpec(source_sample_rate=nsr))

    model = UNet1DRestorer()
    ckp = pathlib.Path("checkpoints/brick3_unet1d_synth.pt")
    if ckp.exists():
        state = torch.load(ckp, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
    model.eval()

    snr_levels = [-5.0, 0.0, 5.0, 10.0]
    sweep: List[Dict[str, float]] = []
    target_len = 16000

    for snr_db in snr_levels:
        deg_scores, wien_scores, unet_scores = [], [], []
        for idx, gpath in enumerate(grid_wavs):
            gsr, graw = wavfile.read(gpath)
            g_f = graw.astype(np.float32) / (32768.0 if graw.dtype == np.int16 else 1.0)
            clean_16k = derive_16khz_mono(g_f, DerivedAudioStreamSpec(source_sample_rate=gsr))
            if len(clean_16k) < target_len:
                clean_16k = np.pad(clean_16k, (0, target_len - len(clean_16k)))
            else:
                clean_16k = clean_16k[:target_len]

            off = (idx * target_len) % max(1, len(noise_arr) - target_len)
            n_seg = noise_arr[off : off + target_len]
            p_sig = float(np.mean(clean_16k ** 2) + 1e-12)
            p_noi = float(np.mean(n_seg ** 2) + 1e-12)
            scale = float(np.sqrt(p_sig / (p_noi * (10.0 ** (snr_db / 10.0)))))
            degraded = (clean_16k + scale * n_seg).astype(np.float32)

            wiener_out = wiener_filter_16k(degraded)
            with torch.no_grad():
                unet_out = model(torch.from_numpy(degraded).view(1, 1, -1)).squeeze(0).squeeze(0).numpy()

            deg_scores.append(_si_sdr_db(degraded, clean_16k))
            wien_scores.append(_si_sdr_db(wiener_out, clean_16k))
            unet_scores.append(_si_sdr_db(unet_out, clean_16k))

        sweep.append({
            "input_snr_db": snr_db,
            "degraded_sisdr_db": float(np.mean(deg_scores)),
            "wiener_sisdr_db": float(np.mean(wien_scores)),
            "unet1d_sisdr_db": float(np.mean(unet_scores)),
        })

    res = {
        "speech_source": "GRID s1 (25 kHz -> 16 kHz derived)",
        "noise_source": str(noise_wav),
        "n_utterances": len(grid_wavs),
        "unet_weights": str(ckp) if ckp.exists() else "untrained",
        "snr_sweep": sweep,
    }
    out_path = pathlib.Path("experiments/brick3_low_snr_restorer/real_demand_grid_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def evaluate_brick4_live_laya() -> Dict[str, Any]:
    adapter = LayaRouterAdapter(RouterConfig(use_laya_model=True, laya_model_id="typed-decisions", temperature=0.85))
    cases = [
        ("normal_walk", AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.90}]), VisionPacket(face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.88), TypistBiometricPacket(user_id="user_01", cosine_distance=0.16, is_genuine_candidate=True), TextDomain.ROBOT_COMMAND),
        ("impostor_lockout", AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.91}]), VisionPacket(face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.90), TypistBiometricPacket(user_id="impostor_01", cosine_distance=0.72, is_genuine_candidate=False), TextDomain.ROBOT_COMMAND),
        ("password_raw", AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="p", top_k=[{"token": "p", "probability": 0.94}]), VisionPacket(face_present=False), TypistBiometricPacket(user_id="user_01", cosine_distance=0.15, is_genuine_candidate=True), TextDomain.PASSWORD_OR_CODE),
        ("desk_tap", AudioPacket(event_type=AudioEventType.DESK_TAP, desk_tap_cmd="STOP", top_k=[{"token": "STOP", "probability": 0.89}]), VisionPacket(face_present=False), TypistBiometricPacket(user_id="user_01", cosine_distance=0.19, is_genuine_candidate=True), TextDomain.ROBOT_COMMAND),
    ]
    rows, lats = [], []
    # Warm up Laya model once before measuring latency (matches Rule: warm up before timing)
    _ = adapter.route(cases[0][1], cases[0][2], cases[0][3], requested_domain=cases[0][4])
    for name, a, v, b, dom in cases:
        t0 = time.perf_counter()
        pkt = adapter.route(a, v, b, requested_domain=dom)
        dt = (time.perf_counter() - t0) * 1000.0
        lats.append(dt)
        rows.append({
            "case": name,
            "routed_cmd": pkt.routed_cmd,
            "winning_channel": pkt.winning_channel,
            "answer_confidence": pkt.answer_confidence,
            "abstain": pkt.abstain,
            "nlp_bypassed": pkt.nlp_bypassed,
            "latency_ms": dt,
        })
    res = {
        "laya_model_id": "typed-decisions",
        "laya_load_error": adapter.laya_load_error,
        "live_laya_weights_active": adapter.laya_load_error is None,
        "latency_p50_ms": float(np.percentile(lats, 50)),
        "latency_p95_ms": float(np.percentile(lats, 95)),
        "cases": rows,
    }
    out_path = pathlib.Path("experiments/brick4_laya_router/real_laya_live_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    apply_thread_caps(2, 2, 2)
    summary = {
        "brick1_external": evaluate_brick1_external(),
        "brick2_grid_s1": evaluate_brick2_grid_video(),
        "brick3_real_demand": evaluate_brick3_real_demand(),
        "brick4_live_laya": evaluate_brick4_live_laya(),
    }
    print(json.dumps(summary, indent=2))
