from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Dict

import numpy as np
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bricks.brick3_low_snr_restorer.baselines import GTCRNRestorer, wiener_filter_16k
from bricks.brick3_low_snr_restorer.loss import CompositeRestorerLoss
from bricks.brick3_low_snr_restorer.restorer import (
    BRICK3_SAMPLE_RATE,
    UNet1DRestorer,
    si_sdr_db,
    simulate_degraded_transducer,
)
from core.runtime import apply_thread_caps


def run_brick3_benchmark(out_dir: pathlib.Path = pathlib.Path("experiments/brick3_low_snr_restorer")) -> Dict[str, object]:
    apply_thread_caps(2, 2, 2)
    torch.manual_seed(42)

    rng = np.random.default_rng(7)
    t = np.arange(BRICK3_SAMPLE_RATE, dtype=np.float32) / float(BRICK3_SAMPLE_RATE)

    clean_list, deg_list = [], []
    for idx in range(24):
        f0 = 350.0 + 40.0 * (idx % 6)
        env = np.exp(-((t - 0.35) ** 2) / (2 * 0.04 ** 2)) + 0.6 * np.exp(-((t - 0.70) ** 2) / (2 * 0.05 ** 2))
        clean = (0.35 * env * np.sin(2.0 * np.pi * f0 * t)).astype(np.float32)
        deg = simulate_degraded_transducer(clean, snr_db=-2.0, seed=100 + idx)
        clean_list.append(clean)
        deg_list.append(deg)

    clean_arr = np.stack(clean_list, axis=0)
    deg_arr = np.stack(deg_list, axis=0)

    x_tr = torch.from_numpy(deg_arr[:18]).unsqueeze(1)
    y_tr = torch.from_numpy(clean_arr[:18]).unsqueeze(1)
    x_te = torch.from_numpy(deg_arr[18:]).unsqueeze(1)
    y_te_np = clean_arr[18:]
    x_te_np = deg_arr[18:]

    net = UNet1DRestorer(base_channels=16)
    crit = CompositeRestorerLoss(w_sisdr=0.4, w_stft=0.6)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)

    for _ in range(20):
        net.train()
        opt.zero_grad()
        loss = crit(net(x_tr), y_tr)
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        est_te = net(x_te).squeeze(1).numpy()

    # CPU RTF benchmark for 1-second chunk
    chunk = x_te[:1]
    for _ in range(3):
        with torch.no_grad():
            net(chunk)
    t_lat = []
    for _ in range(20):
        t0 = time.perf_counter()
        with torch.no_grad():
            net(chunk)
        t_lat.append(time.perf_counter() - t0)
    rtf = float(np.percentile(t_lat, 95))

    deg_sisdr = float(np.mean([si_sdr_db(d, c) for d, c in zip(x_te_np, y_te_np)]))
    wiener_sisdr = float(np.mean([si_sdr_db(wiener_filter_16k(d), c) for d, c in zip(x_te_np, y_te_np)]))
    unet_sisdr = float(np.mean([si_sdr_db(e, c) for e, c in zip(est_te, y_te_np)]))

    out_dir.mkdir(parents=True, exist_ok=True)
    ckp = pathlib.Path("checkpoints/brick3_unet1d_synth.pt")
    ckp.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckp.with_suffix(".pt.tmp")
    torch.save({"model_state_dict": net.state_dict(), "sample_rate": BRICK3_SAMPLE_RATE}, tmp)
    tmp.replace(ckp)

    summary = {
        "sample_rate": BRICK3_SAMPLE_RATE,
        "degraded_sisdr_db": deg_sisdr,
        "wiener_sisdr_db": wiener_sisdr,
        "unet1d_sisdr_db": unet_sisdr,
        "delta_sisdr_vs_degraded_db": unet_sisdr - deg_sisdr,
        "cpu_rtf_p95": rtf,
        "rtf_under_0_25": bool(rtf < 0.25),
        "checkpoint_path": str(ckp),
    }
    (out_dir / "baseline_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brick 3 16 kHz mono audio restorer benchmark.")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.smoke_only:
        x = torch.randn(1, 1, BRICK3_SAMPLE_RATE)
        assert tuple(UNet1DRestorer()(x).shape) == (1, 1, BRICK3_SAMPLE_RATE)
        assert tuple(GTCRNRestorer()(x).shape) == (1, 1, BRICK3_SAMPLE_RATE)
        print("BRICK3_MODELS_SMOKE_PASS")
    else:
        print(json.dumps(run_brick3_benchmark(), indent=2))
