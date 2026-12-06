from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections import Counter
from typing import Dict, List, Optional

import cv2
import numpy as np

from bricks.brick1_acoustic_key_id.collector import CANONICAL_37_KEYS
from bricks.brick1_acoustic_key_id.features import SLICE_SAMPLES, extract_single_feature_3ch


def _match_tensor_3chw(arr: np.ndarray, ref_shape: tuple[int, int, int]) -> np.ndarray:
    c_ref, h_ref, w_ref = ref_shape
    if arr.shape == ref_shape:
        return np.ascontiguousarray(arr, dtype=np.float32)
    channels = []
    for c in range(c_ref):
        src = arr[c] if c < arr.shape[0] else np.zeros((h_ref, w_ref), dtype=np.float32)
        resized = cv2.resize(np.asarray(src, dtype=np.float32), (w_ref, h_ref), interpolation=cv2.INTER_LINEAR)
        channels.append(np.asarray(resized, dtype=np.float32))
    return np.stack(channels, axis=0).astype(np.float32)


def pack_session_shards(
    slices_dir: pathlib.Path,
    out_shards_dir: pathlib.Path,
    test_session: str = "session_3",
    val_session: str = "session_2",
    target_shard_mb: float = 150.0,
    feature_key: str = "stft",
) -> Dict[str, List[str]]:
    out_shards_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(slices_dir.glob("*.npz"))
    grouped: Dict[str, List[pathlib.Path]] = {"train": [], "val": [], "test": []}

    for fp in files:
        with np.load(fp, allow_pickle=False) as data:
            sess = str(data["session_id"]) if "session_id" in data else "session_1"
        if sess == test_session:
            grouped["test"].append(fp)
        elif sess == val_session:
            grouped["val"].append(fp)
        else:
            grouped["train"].append(fp)

    manifest: Dict[str, List[str]] = {}
    max_bytes = int(target_shard_mb * 1024 * 1024)

    for split_name, split_files in grouped.items():
        manifest[split_name] = []
        if not split_files:
            continue
        x_batch: List[np.ndarray] = []
        y_batch: List[str] = []
        u_batch: List[str] = []
        s_batch: List[str] = []
        cur_bytes = 0
        shard_idx = 0
        ref_shape: tuple[int, int, int] | None = None

        for fp in split_files:
            with np.load(fp, allow_pickle=False) as d:
                audio = d["audio"]
                lbl = str(d["label"]) if "label" in d else ""
                uid = str(d["user_id"]) if "user_id" in d else "user_01"
                sid = str(d["session_id"]) if "session_id" in d else "session_1"

            feat = extract_single_feature_3ch(audio, mode=feature_key)
            if ref_shape is None:
                ref_shape = (int(feat.shape[0]), int(feat.shape[1]), int(feat.shape[2]))
            feat = _match_tensor_3chw(feat, ref_shape)

            if x_batch and (cur_bytes + feat.nbytes > max_bytes):
                shard_name = f"brick1_{split_name}_shard_{shard_idx:03d}.npz"
                np.savez(
                    out_shards_dir / shard_name,
                    x=np.stack(x_batch, axis=0),
                    y=np.array(y_batch),
                    user_id=np.array(u_batch),
                    session_id=np.array(s_batch),
                )
                manifest[split_name].append(shard_name)
                shard_idx += 1
                x_batch, y_batch, u_batch, s_batch = [], [], [], []
                cur_bytes = 0
                ref_shape = (int(feat.shape[0]), int(feat.shape[1]), int(feat.shape[2]))

            x_batch.append(feat)
            y_batch.append(lbl)
            u_batch.append(uid)
            s_batch.append(sid)
            cur_bytes += feat.nbytes

        if x_batch:
            shard_name = f"brick1_{split_name}_shard_{shard_idx:03d}.npz"
            np.savez(
                out_shards_dir / shard_name,
                x=np.stack(x_batch, axis=0),
                y=np.array(y_batch),
                user_id=np.array(u_batch),
                session_id=np.array(s_batch),
            )
            manifest[split_name].append(shard_name)

    (out_shards_dir / "shards_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def pack_clean_v2_shards(
    slices_dir: pathlib.Path,
    out_shards_dir: pathlib.Path,
    test_session: str = "session_3",
    val_session: str = "session_2",
    target_shard_mb: float = 150.0,
    feature_key: str = "stft",
    aligned_only: bool = False,
    aligned_min_idx: int = 1240,
    aligned_max_idx: int = 1640,
    min_peak_amp: float = 0.02,
    train_sessions: Optional[List[str]] = None,
    val_sessions: Optional[List[str]] = None,
    test_sessions: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Build clean session-split shards strictly from deduplicated v2.0 canonical KEYSTROKE slices.

    Excludes legacy 300ms stroke_* files, missing session/user metadata, non-canonical labels,
    non-(12000, 2) waveforms, duplicate audio byte hashes, and (when aligned_only=True)
    misaligned/weak slices without touching raw slices. Supports additive session upgrade lists.
    """
    out_shards_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(slices_dir.glob("*.npz"))
    grouped: Dict[str, List[pathlib.Path]] = {"train": [], "val": [], "test": []}
    excluded: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    class_counts: Dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}
    val_set = set(val_sessions) if val_sessions else {val_session}
    test_set = set(test_sessions) if test_sessions else {test_session}
    train_set = set(train_sessions) if train_sessions else None

    for fp in files:
        if not fp.name.startswith("keystroke_"):
            excluded["non_v2_prefix"] += 1
            continue
        with np.load(fp, allow_pickle=False) as d:
            if "audio" not in d or "session_id" not in d or "label" not in d:
                excluded["missing_required_fields"] += 1
                continue
            audio = d["audio"]
            if audio.shape != (SLICE_SAMPLES, 2) or not np.all(np.isfinite(audio)):
                excluded["invalid_shape_or_nonfinite"] += 1
                continue
            ev_type = str(d["event_type"]) if "event_type" in d else "KEYSTROKE"
            if ev_type != "KEYSTROKE":
                excluded["non_keystroke_event"] += 1
                continue
            lbl = str(d["label"])
            if lbl not in CANONICAL_37_KEYS:
                excluded["non_canonical_label"] += 1
                continue
            sess = str(d["session_id"])
            if not sess:
                excluded["missing_session_id"] += 1
                continue
            if aligned_only:
                peak_amp = float(np.max(np.abs(audio)))
                if peak_amp < min_peak_amp:
                    excluded["weak_peak_below_threshold"] += 1
                    continue
                peak_idx = int(np.argmax(np.sum(audio.astype(np.float64) ** 2, axis=1)))
                if not (aligned_min_idx <= peak_idx <= aligned_max_idx):
                    excluded["misaligned_peak_window"] += 1
                    continue
            ahash = hashlib.sha256(np.ascontiguousarray(audio, dtype=np.float32).tobytes()).hexdigest()
            if ahash in seen_hashes:
                excluded["duplicate_waveform"] += 1
                continue
            seen_hashes.add(ahash)

        if sess in test_set:
            grouped["test"].append(fp)
        elif sess in val_set:
            grouped["val"].append(fp)
        elif train_set is None or sess in train_set:
            grouped["train"].append(fp)
        else:
            excluded["unlisted_session"] += 1

    manifest_shards: Dict[str, List[str]] = {}
    split_counts: Dict[str, int] = {}
    max_bytes = int(target_shard_mb * 1024 * 1024)

    for split_name, split_files in grouped.items():
        manifest_shards[split_name] = []
        split_counts[split_name] = len(split_files)
        if not split_files:
            continue
        x_batch: List[np.ndarray] = []
        y_batch: List[str] = []
        u_batch: List[str] = []
        s_batch: List[str] = []
        cur_bytes = 0
        shard_idx = 0
        ref_shape: tuple[int, int, int] | None = None

        for fp in split_files:
            with np.load(fp, allow_pickle=False) as d:
                audio = d["audio"]
                lbl = str(d["label"])
                uid = str(d["user_id"]) if "user_id" in d else "UNKNOWN"
                sid = str(d["session_id"])

            feat = extract_single_feature_3ch(audio, mode=feature_key)
            if ref_shape is None:
                ref_shape = (int(feat.shape[0]), int(feat.shape[1]), int(feat.shape[2]))
            feat = _match_tensor_3chw(feat, ref_shape)

            if x_batch and (cur_bytes + feat.nbytes > max_bytes):
                shard_name = f"brick1_{split_name}_shard_{shard_idx:03d}.npz"
                np.savez(
                    out_shards_dir / shard_name,
                    x=np.stack(x_batch, axis=0),
                    y=np.array(y_batch),
                    user_id=np.array(u_batch),
                    session_id=np.array(s_batch),
                )
                manifest_shards[split_name].append(shard_name)
                shard_idx += 1
                x_batch, y_batch, u_batch, s_batch = [], [], [], []
                cur_bytes = 0
                ref_shape = (int(feat.shape[0]), int(feat.shape[1]), int(feat.shape[2]))

            x_batch.append(feat)
            y_batch.append(lbl)
            u_batch.append(uid)
            s_batch.append(sid)
            class_counts[split_name][lbl] += 1
            cur_bytes += feat.nbytes

        if x_batch:
            shard_name = f"brick1_{split_name}_shard_{shard_idx:03d}.npz"
            np.savez(
                out_shards_dir / shard_name,
                x=np.stack(x_batch, axis=0),
                y=np.array(y_batch),
                user_id=np.array(u_batch),
                session_id=np.array(s_batch),
            )
            manifest_shards[split_name].append(shard_name)

    report: Dict[str, object] = {
        "schema": "brick1_v2_aligned" if aligned_only else "brick1_v2_clean",
        "feature_key": feature_key,
        "aligned_only": aligned_only,
        "shards": manifest_shards,
        "split_counts": split_counts,
        "total_clean_samples": sum(split_counts.values()),
        "excluded_counts": dict(excluded),
        "unique_classes": {k: len(v) for k, v in class_counts.items()},
    }
    (out_shards_dir / "shards_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def audit_brick1_provenance(
    slices_dir: pathlib.Path = pathlib.Path("data/brick1_audio/slices"),
    meta_dir: pathlib.Path = pathlib.Path("data/brick1_audio/metadata"),
) -> Dict[str, object]:
    """Read-only provenance audit comparing raw .npz slices against session parquet tables."""
    import pandas as pd

    files = sorted(slices_dir.glob("*.npz")) if slices_dir.exists() else []
    legacy_stroke_count = sum(1 for p in files if p.name.startswith("stroke_"))
    v2_keystroke_count = sum(1 for p in files if p.name.startswith("keystroke_"))

    parquet_rows: Dict[str, int] = {}
    referenced_files: set[str] = set()
    if meta_dir.exists():
        for pq in sorted(meta_dir.glob("slices_*.parquet")):
            df = pd.read_parquet(pq)
            parquet_rows[pq.name] = int(len(df))
            if "file" in df.columns:
                referenced_files.update(str(x) for x in df["file"].tolist())

    on_disk_names = {p.name for p in files}
    unreferenced_v2 = sorted(n for n in on_disk_names if n.startswith("keystroke_") and n not in referenced_files)
    missing_from_disk = sorted(n for n in referenced_files if n not in on_disk_names)

    return {
        "total_slice_npz": len(files),
        "v2_keystroke_npz": v2_keystroke_count,
        "legacy_stroke_npz": legacy_stroke_count,
        "parquet_row_counts": parquet_rows,
        "total_parquet_rows": sum(parquet_rows.values()),
        "unreferenced_v2_npz_count": len(unreferenced_v2),
        "missing_referenced_npz_count": len(missing_from_disk),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slices-dir", default="data/brick1_audio/slices")
    parser.add_argument("--out-dir", default="data/shards/brick1_keystrokes")
    parser.add_argument("--clean-v2-only", action="store_true")
    parser.add_argument("--aligned-only", action="store_true")
    parser.add_argument("--train-sessions", nargs="*", default=None)
    parser.add_argument("--val-sessions", nargs="*", default=None)
    parser.add_argument("--test-sessions", nargs="*", default=None)
    parser.add_argument("--feature-key", default="stft", choices=["stft", "mel", "cqt"])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        tmp_s = pathlib.Path("experiments/phase0_hardware/shard_self_test/slices")
        tmp_o = pathlib.Path("experiments/phase0_hardware/shard_self_test/shards")
        tmp_s.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(11)
        for idx, sess in enumerate(["session_1", "session_2", "session_3"]):
            np.savez(tmp_s / f"s_{idx}.npz", audio=rng.normal(0, 0.05, (12000, 2)).astype(np.float32), label="a", user_id="u1", session_id=sess)
        man = pack_session_shards(tmp_s, tmp_o, target_shard_mb=150.0)
        assert len(man["train"]) == 1 and len(man["val"]) == 1 and len(man["test"]) == 1
        print("SHARDER_V2_SELF_TEST_PASS | train/val/test shards created by session_id")
    elif args.clean_v2_only or args.aligned_only:
        default_dir = "data/shards/brick1_keystrokes_v2_aligned" if args.aligned_only else "data/shards/brick1_keystrokes_v2_clean"
        out_dir = args.out_dir if args.out_dir != "data/shards/brick1_keystrokes" else default_dir
        rep = pack_clean_v2_shards(
            pathlib.Path(args.slices_dir),
            pathlib.Path(out_dir),
            feature_key=args.feature_key,
            aligned_only=bool(args.aligned_only),
            train_sessions=args.train_sessions,
            val_sessions=args.val_sessions,
            test_sessions=args.test_sessions,
        )
        print(json.dumps(rep, indent=2))
    else:
        m = pack_session_shards(pathlib.Path(args.slices_dir), pathlib.Path(args.out_dir), feature_key=args.feature_key)
        print(json.dumps(m, indent=2))