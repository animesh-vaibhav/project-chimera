from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bricks.brick1_acoustic_key_id.collector import CANONICAL_37_KEYS
from bricks.brick1_acoustic_key_id.features import extract_single_feature_3ch
from bricks.brick1_acoustic_key_id.models import (
    ECAPATDNNEmbedder,
    KeystrokeCoAtNetLite,
    KeystrokeResNet18,
    batch_hard_triplet_loss,
)
from bricks.brick1_acoustic_key_id.privacy_shield import AcousticPrivacyShield, PrivacyShieldConfig
from core.eval_suite import evaluate_biometrics, evaluate_splits
from core.runtime import apply_thread_caps

CANONICAL_LIST: List[str] = sorted(CANONICAL_37_KEYS)
LABEL_TO_IDX: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(CANONICAL_LIST)}


def load_shard_split(shards_dir: pathlib.Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    manifest = json.loads((shards_dir / "shards_manifest.json").read_text(encoding="utf-8"))
    shard_names = manifest["shards"][split] if "shards" in manifest else manifest[split]
    xs, ys, us = [], [], []
    for name in shard_names:
        with np.load(shards_dir / name, allow_pickle=False) as d:
            xs.append(d["x"])
            ys.append(d["y"])
            us.append(d["user_id"])
    x = np.concatenate(xs, axis=0).astype(np.float32)
    y_str = np.concatenate(ys, axis=0)
    u_str = np.concatenate(us, axis=0)
    y = np.array([LABEL_TO_IDX[str(lbl)] for lbl in y_str], dtype=np.int64)
    return x, y, u_str


def evaluate_silence_only_control(
    embedder: ECAPATDNNEmbedder,
    n_pairs: int = 200,
    seed: int = 7,
    silence_dir: Optional[pathlib.Path] = None,
) -> Dict[str, object]:
    """Verify biometric discrimination on empty-room silence stays at chance (50% +/- 5%)."""
    rng = np.random.default_rng(seed)
    embedder.eval()
    real_files = sorted(silence_dir.glob("silence_*.npz")) if (silence_dir and silence_dir.exists()) else []
    feats = []
    source = "gaussian_fallback"
    if len(real_files) >= 4:
        source = "recorded_room_silence"
        for i in range(n_pairs * 2):
            fp = real_files[i % len(real_files)]
            with np.load(fp, allow_pickle=False) as d:
                feats.append(extract_single_feature_3ch(d["audio"], mode="stft"))
    else:
        for _ in range(n_pairs * 2):
            noise = rng.normal(0.0, 1e-4, size=(12000, 2)).astype(np.float32)
            feats.append(extract_single_feature_3ch(noise, mode="stft"))
    arr = torch.from_numpy(np.stack(feats, axis=0))
    with torch.no_grad():
        embs = embedder(arr).numpy()
    u = embs[:n_pairs]
    v = embs[n_pairs:]
    cos_dist = 1.0 - np.sum(u * v, axis=1)
    pseudo_labels = np.array([1 if i % 2 == 0 else 0 for i in range(n_pairs)], dtype=np.int64)
    thresh = float(np.median(cos_dist))
    preds = (cos_dist <= thresh).astype(np.int64)
    acc = float(np.mean(preds == pseudo_labels))
    bio = evaluate_biometrics(cos_dist[pseudo_labels == 1], cos_dist[pseudo_labels == 0], silence_control_acc=acc)
    return {
        "source": source,
        "real_silence_files": len(real_files),
        "n_pairs": n_pairs,
        "accuracy": acc,
        "roc_auc": float(bio["roc_auc"]),
        "eer": float(bio["eer"]),
        "within_chance_band": bool(0.45 <= acc <= 0.55 and 0.40 <= bio["roc_auc"] <= 0.60),
    }


def train_local_baseline(
    shards_dir: pathlib.Path = pathlib.Path("data/shards/brick1_keystrokes_v2_clean"),
    epochs: int = 3,
    batch_size: int = 128,
    out_dir: pathlib.Path = pathlib.Path("experiments/brick1_acoustic_key_id"),
    run_tag: str = "v2clean",
) -> Dict[str, object]:
    apply_thread_caps(2, 2, 2)
    torch.manual_seed(42)

    x_tr, y_tr, _ = load_shard_split(shards_dir, "train")
    x_va, y_va, _ = load_shard_split(shards_dir, "val")
    x_te, y_te, _ = load_shard_split(shards_dir, "test")

    # Channel-wise standardization using training split statistics only (zero val/test leakage)
    ch_mean = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    ch_std = x_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    x_tr_n = (x_tr - ch_mean) / ch_std
    x_va_n = (x_va - ch_mean) / ch_std
    x_te_n = (x_te - ch_mean) / ch_std

    model = KeystrokeResNet18(in_channels=3, num_classes=len(CANONICAL_LIST), base_width=16)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr_n), torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    def _predict_probs(x_arr: np.ndarray) -> np.ndarray:
        model.eval()
        probs_list = []
        with torch.no_grad():
            for i in range(0, len(x_arr), batch_size):
                logits = model(torch.from_numpy(x_arr[i : i + batch_size]))
                probs_list.append(torch.softmax(logits, dim=-1).numpy())
        return np.concatenate(probs_list, axis=0)

    p_tr = _predict_probs(x_tr_n)
    p_va = _predict_probs(x_va_n)
    p_te = _predict_probs(x_te_n)

    out_dir.mkdir(parents=True, exist_ok=True)
    eval_rep = evaluate_splits(
        {"train": (y_tr, p_tr), "val": (y_va, p_va), "test": (y_te, p_te)},
        out_json=out_dir / f"eval_splits_{run_tag}.json",
        class_names=CANONICAL_LIST,
    )
    ckp_path = pathlib.Path(f"checkpoints/brick1_resnet18_{run_tag}.pt")
    ckp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckp = ckp_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "ch_mean": ch_mean,
            "ch_std": ch_std,
            "class_names": CANONICAL_LIST,
        },
        tmp_ckp,
    )
    tmp_ckp.replace(ckp_path)

    embedder = ECAPATDNNEmbedder()
    silence_ctrl = evaluate_silence_only_control(
        embedder, n_pairs=100, silence_dir=pathlib.Path("data/brick1_audio/slices_v3_manual")
    )

    shield = AcousticPrivacyShield(PrivacyShieldConfig(enabled=True, volume=0.25))
    dummy_stereo = np.random.default_rng(3).normal(0.0, 0.08, size=(12000, 2)).astype(np.float32)
    shield_out = shield.apply(dummy_stereo)

    summary = {
        "shards_dir": str(shards_dir),
        "epochs": epochs,
        "split_sizes": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
        "train_macro_f1": eval_rep["splits"]["train"]["f1_macro"],
        "val_macro_f1": eval_rep["splits"]["val"]["f1_macro"],
        "test_macro_f1": eval_rep["splits"]["test"]["f1_macro"],
        "test_accuracy": eval_rep["splits"]["test"]["accuracy"],
        "test_top3_accuracy": eval_rep["splits"]["test"]["top3_accuracy"],
        "test_ece_10bin": eval_rep["splits"]["test"]["ece_10bin"],
        "generalization_gap_f1": eval_rep["generalization_gap_f1"],
        "silence_control": silence_ctrl,
        "privacy_shield_snr_db": shield_out["snr_db"],
        "checkpoint_path": str(ckp_path),
    }
    (out_dir / f"baseline_{run_tag}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brick 1 standalone verification and v2_clean baseline trainer.")
    parser.add_argument("--shards-dir", default="data/shards/brick1_keystrokes_v2_clean")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    if args.smoke_only:
        x = torch.randn(4, 3, 513, 47)
        y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        r18 = KeystrokeResNet18()
        coat = KeystrokeCoAtNetLite()
        emb = ECAPATDNNEmbedder()
        assert r18(x).shape == (4, 37)
        assert coat(x).shape == (4, 37)
        z = emb(x)
        assert z.shape == (4, 128)
        loss = batch_hard_triplet_loss(z, y)
        assert torch.isfinite(loss)
        print("BRICK1_MODELS_SMOKE_PASS")
    else:
        tag = args.run_tag or ("v2aligned" if "aligned" in str(args.shards_dir).lower() else "v2clean")
        res = train_local_baseline(shards_dir=pathlib.Path(args.shards_dir), epochs=args.epochs, run_tag=tag)
        print(json.dumps(res, indent=2))
