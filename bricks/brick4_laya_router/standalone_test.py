from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Dict

import laya
import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bricks.brick4_laya_router.calibrator import CalibratedChannelHead, calibrate_router_logits
from bricks.brick4_laya_router.conflict_generator import (
    WINNING_CHANNELS_6,
    generate_conflict_dataset,
    split_scenario_arrays,
)
from bricks.brick4_laya_router.continuous_learner import run_local_continuous_update
from core.runtime import apply_thread_caps


def run_brick4_benchmark(out_dir: pathlib.Path = pathlib.Path("experiments/brick4_laya_router")) -> Dict[str, object]:
    apply_thread_caps(2, 2, 2)
    torch.manual_seed(42)

    scenarios = generate_conflict_dataset(n_total=3000, seed=42, out_jsonl=out_dir / "conflict_scenarios_3000.jsonl")
    splits = split_scenario_arrays(scenarios)
    x_tr, y_tr, _ = splits["train"]
    x_va, y_va, _ = splits["val"]
    x_te, y_te, _ = splits["test"]

    head = CalibratedChannelHead(in_dim=8, num_choices=len(WINNING_CHANNELS_6))
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(head.parameters(), lr=4e-3)

    xb_tr, yb_tr = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    for _ in range(45):
        head.train()
        opt.zero_grad()
        loss = crit(head(xb_tr), yb_tr)
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        val_logits = head(torch.from_numpy(x_va)).numpy()
        test_logits = head(torch.from_numpy(x_te)).numpy()

    cal = calibrate_router_logits(val_logits, y_va, test_logits, y_te, max_selective_risk=0.02)

    # Single-tick CPU latency check (< 150 ms)
    sample = torch.from_numpy(x_te[:1])
    lat_ms = []
    for _ in range(40):
        t0 = time.perf_counter()
        with torch.no_grad():
            head(sample)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    adapt = run_local_continuous_update(head, x_va[:250], y_va[:250], epochs=8)

    # Verify laya 0.5.10 symbols
    laya_exports_ok = all(hasattr(laya, sym) for sym in ("Agent", "LayaRouter", "LayaTriage", "decide", "answer_confidence"))

    ckp = pathlib.Path("checkpoints/brick4_router_head.pt")
    ckp.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckp.with_suffix(".pt.tmp")
    torch.save({"model_state_dict": head.state_dict(), "temperature": cal.temperature, "tau_star": cal.tau_star}, tmp)
    tmp.replace(ckp)

    summary = {
        "n_scenarios": len(scenarios),
        "n_choices_winning_channel": len(WINNING_CHANNELS_6),
        "temperature_star": cal.temperature,
        "ece_before": cal.ece_before,
        "ece_after": cal.ece_after,
        "nll_before": cal.nll_before,
        "nll_after": cal.nll_after,
        "tau_star": cal.tau_star,
        "selective_risk_at_tau": cal.selective_risk_at_tau,
        "coverage_at_tau": cal.coverage_at_tau,
        "cpu_latency_p95_ms": float(np.percentile(lat_ms, 95)),
        "continuous_adapt_elapsed_s": adapt.elapsed_s,
        "laya_exports_verified": laya_exports_ok,
        "checkpoint_path": str(ckp),
    }
    (out_dir / "baseline_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brick 4 calibrated router benchmark.")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.smoke_only:
        assert tuple(CalibratedChannelHead()(torch.zeros(2, 8)).shape) == (2, 6)
        print("BRICK4_ROUTER_SMOKE_PASS")
    else:
        print(json.dumps(run_brick4_benchmark(), indent=2))
