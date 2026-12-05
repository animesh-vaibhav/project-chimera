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

from bricks.brick5_flybrain_snn.ablations import run_dropout_ablation
from bricks.brick5_flybrain_snn.connectome_loader import load_subconnectome_graph
from bricks.brick5_flybrain_snn.dopamine_plasticity import DopamineThreeFactorPlasticity
from bricks.brick5_flybrain_snn.encoders import poisson_rate_encode, temporal_ipi_latency_encode
from bricks.brick5_flybrain_snn.snn import LiveSubConnectomeSNN
from core.runtime import apply_thread_caps
from core.schemas import RouterPacket


def run_brick5_benchmark(out_dir: pathlib.Path = pathlib.Path("experiments/brick5_flybrain_snn")) -> Dict[str, object]:
    apply_thread_caps(2, 2, 2)
    graph = load_subconnectome_graph(n_neurons=2400)
    snn = LiveSubConnectomeSNN(n_neurons=2400)

    lat_ms = []
    for i in range(30):
        t0 = time.perf_counter()
        snn.step_from_router(RouterPacket(sequence_id=i, routed_cmd="WALK", abstain=False))
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    # Dopamine 3-factor learning check
    plast = DopamineThreeFactorPlasticity(n_kc=100, n_mbon=8)
    w0 = plast.weights.clone()
    kc_spk = poisson_rate_encode(np.full(100, 60.0), steps=5, seed=1).mean(dim=0)
    mbon_spk = torch.ones(8) * 0.5
    w1 = plast.step(kc_spk, mbon_spk, dopamine_signal=1.0)
    plasticity_delta = float(torch.norm(w1 - w0).item())

    ablation = run_dropout_ablation(graph, dropout_levels=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5), n_seeds=10)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "graph_source": graph.source,
        "n_neurons": graph.n_neurons,
        "n_edges": int(len(graph.edge_src)),
        "live_step_p50_ms": float(np.percentile(lat_ms, 50)),
        "live_step_p95_ms": float(np.percentile(lat_ms, 95)),
        "step_under_15ms": bool(np.percentile(lat_ms, 95) < 15.0),
        "dopamine_weight_delta": plasticity_delta,
        "ablation": ablation,
    }
    (out_dir / "baseline_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brick 5 sub-connectome SNN benchmark & ablations.")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.smoke_only:
        s_p = poisson_rate_encode(np.array([50.0, 100.0]), steps=50)
        s_t = temporal_ipi_latency_encode(np.array([10.0, 25.0]), n_neurons=4, steps=50)
        assert tuple(s_p.shape) == (50, 2) and tuple(s_t.shape) == (50, 4)
        print("BRICK5_SNN_SMOKE_PASS")
    else:
        print(json.dumps(run_brick5_benchmark(), indent=2))
