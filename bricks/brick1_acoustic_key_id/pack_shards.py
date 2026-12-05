from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, List

import cv2
import numpy as np

from bricks.brick1_acoustic_key_id.features import extract_features_3ch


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

            stft3, mel3, cqt3 = extract_features_3ch(audio)
            feat = {"stft": stft3, "mel": mel3, "cqt": cqt3}[feature_key]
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
    else:
        m = pack_session_shards(pathlib.Path(args.slices_dir), pathlib.Path(args.out_dir))
        print(json.dumps(m, indent=2))