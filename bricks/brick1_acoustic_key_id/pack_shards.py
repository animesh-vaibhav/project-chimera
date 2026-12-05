from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, List

import numpy as np
import pandas as pd

from bricks.brick1_acoustic_key_id.features import extract_features_3ch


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
        data = np.load(fp, allow_pickle=False)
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
        x_batch, y_batch, u_batch, s_batch = [], [], [], []
        cur_bytes = 0
        shard_idx = 0

        for fp in split_files:
            d = np.load(fp, allow_pickle=False)
            stft3, mel3, cqt3 = extract_features_3ch(d["audio"])
            feat = {"stft": stft3, "mel": mel3, "cqt": cqt3}[feature_key]
            feat_bytes = feat.nbytes
            if x_batch and (cur_bytes + feat_bytes > max_bytes):
                shard_name = f"brick1_{split_name}_shard_{shard_idx:03d}.npz"
                shard_path = out_shards_dir / shard_name
                np.savez(shard_path, x=np.stack(x_batch), y=np.array(y_batch), user_id=np.array(u_batch), session_id=np.array(s_batch))
                manifest[split_name].append(shard_name)
                shard_idx += 1
                x_batch, y_batch, u_batch, s_batch = [], [], [], []
                cur_bytes = 0
            x_batch.append(feat)
            y_batch.append(str(d["label"]) if "label" in d else "")
            u_batch.append(str(d["user_id"]) if "user_id" in d else "user_01")
            s_batch.append(str(d["session_id"]) if "session_id" in d else "session_1")
            cur_bytes += feat_bytes

        if x_batch:
            shard_name = f"brick1_{split_name}_shard_{shard_idx:03d}.npz"
            shard_path = out_shards_dir / shard_name
            np.savez(shard_path, x=np.stack(x_batch), y=np.array(y_batch), user_id=np.array(u_batch), session_id=np.array(s_batch))
            manifest[split_name].append(shard_name)

    (out_shards_dir / "shards_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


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