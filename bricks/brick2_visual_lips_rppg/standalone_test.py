from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bricks.brick2_visual_lips_rppg.pipeline import (
    N_BLENDSHAPES,
    SILENT_COMMANDS_9,
    FaceLandmarkerAdapter,
    Lip3DCNNBaseline,
    LipTCNClassifier,
    compute_kinematic_156d,
)
from core.eval_suite import evaluate_splits
from core.runtime import apply_thread_caps


def make_synthetic_blendshape_dataset(n_per_class: int = 24, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    t = np.linspace(0.0, 2.0 * np.pi, 30, dtype=np.float32)
    for cls_idx in range(len(SILENT_COMMANDS_9)):
        for _ in range(n_per_class):
            seq = rng.normal(0.02, 0.01, size=(30, N_BLENDSHAPES)).astype(np.float32)
            if cls_idx > 0:
                seq[:, 25] += 0.35 * np.abs(np.sin(t * (0.5 + 0.15 * cls_idx)))
                seq[:, (cls_idx * 4) % N_BLENDSHAPES] += 0.45 * np.cos(t)
            xs.append(compute_kinematic_156d(seq))
            ys.append(cls_idx)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def run_brick2_benchmark(out_dir: pathlib.Path = pathlib.Path("experiments/brick2_visual_lips_rppg")) -> Dict[str, object]:
    apply_thread_caps(2, 2, 2)
    torch.manual_seed(42)

    x_tr, y_tr = make_synthetic_blendshape_dataset(n_per_class=24, seed=1)
    x_va, y_va = make_synthetic_blendshape_dataset(n_per_class=8, seed=2)
    x_te, y_te = make_synthetic_blendshape_dataset(n_per_class=10, seed=3)

    model = LipTCNClassifier()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss()

    xb_tr, yb_tr = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    for _ in range(25):
        model.train()
        opt.zero_grad()
        loss = crit(model(xb_tr), yb_tr)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        p_tr = torch.softmax(model(xb_tr), dim=-1).numpy()
        p_va = torch.softmax(model(torch.from_numpy(x_va)), dim=-1).numpy()
        p_te = torch.softmax(model(torch.from_numpy(x_te)), dim=-1).numpy()

    # Measure single-window 1D-TCN CPU inference latency (<4ms target)
    sample = torch.from_numpy(x_te[:1])
    for _ in range(5):
        with torch.no_grad():
            model(sample)
    t_lat = []
    for _ in range(40):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(sample)
        t_lat.append((time.perf_counter() - t0) * 1000.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    eval_rep = evaluate_splits(
        {"train": (y_tr, p_tr), "val": (y_va, p_va), "test": (y_te, p_te)},
        out_json=out_dir / "synthetic_eval_splits.json",
        class_names=list(SILENT_COMMANDS_9),
    )

    ckp = pathlib.Path("checkpoints/brick2_liptcn_synth.pt")
    ckp.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckp.with_suffix(".pt.tmp")
    torch.save({"model_state_dict": model.state_dict(), "commands": SILENT_COMMANDS_9}, tmp)
    tmp.replace(ckp)

    adapter = FaceLandmarkerAdapter()
    summary = {
        "commands": list(SILENT_COMMANDS_9),
        "mediapipe_asset_exists": adapter.asset_exists(),
        "synthetic_test_macro_f1": eval_rep["splits"]["test"]["f1_macro"],
        "synthetic_test_accuracy": eval_rep["splits"]["test"]["accuracy"],
        "tcn_cpu_p50_ms": float(np.percentile(t_lat, 50)),
        "tcn_cpu_p95_ms": float(np.percentile(t_lat, 95)),
        "checkpoint_path": str(ckp),
    }
    (out_dir / "baseline_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brick 2 standalone synthetic benchmark & latency verification.")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.smoke_only:
        assert tuple(LipTCNClassifier()(torch.zeros(1, 30, 156)).shape) == (1, 9)
        assert tuple(Lip3DCNNBaseline()(torch.zeros(1, 1, 30, 96, 96)).shape) == (1, 9)
        print("BRICK2_MODELS_SMOKE_PASS")
    else:
        print(json.dumps(run_brick2_benchmark(), indent=2))
