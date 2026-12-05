from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from bricks.brick5_flybrain_snn.connectome_loader import ConnectomeGraph
from core.eval_suite import compare_models_significance


def maslov_sneppen_rewire(
    graph: ConnectomeGraph,
    n_swaps: int | None = None,
    seed: int = 42,
) -> ConnectomeGraph:
    """Degree-preserving edge-swap null model (Maslov-Sneppen rewiring)."""
    rng = np.random.default_rng(seed)
    src = graph.edge_src.copy()
    dst = graph.edge_dst.copy()
    wgt = graph.edge_weights.copy()
    m = len(src)
    swaps = n_swaps if n_swaps is not None else min(m * 2, 15000)

    for _ in range(swaps):
        i = int(rng.integers(0, m))
        j = int(rng.integers(0, m))
        if i == j or src[i] == src[j] or dst[i] == dst[j]:
            continue
        dst[i], dst[j] = dst[j], dst[i]

    return ConnectomeGraph(
        source="maslov_sneppen_null",
        n_neurons=graph.n_neurons,
        edge_src=src,
        edge_dst=dst,
        edge_weights=wgt,
        partitions=graph.partitions,
    )


class MLPConnectomeBaseline(nn.Module):
    """Parameter-matched dense feedforward baseline for Brick 5 topology comparison."""

    def __init__(self, in_dim: int = 16, hidden: int = 64, out_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _eval_graph_under_dropout(
    graph: ConnectomeGraph,
    dropout: float,
    seed: int,
    steps: int = 12,
) -> float:
    rng = np.random.default_rng(seed)
    w_coo = graph.to_sparse_coo()
    # Stimulate forward sensory pool (0..200) and measure target P9 (2200..2300) minus off-target MDN (2300..2400) selectivity
    x = torch.zeros(graph.n_neurons, dtype=torch.float32)
    x[0:200] = 1.0
    dn_start, dn_end = graph.partitions["descending"]
    dn_mid = dn_start + (dn_end - dn_start) // 2
    v = torch.zeros(graph.n_neurons, dtype=torch.float32)
    p9_hits = 0.0
    mdn_hits = 0.0
    with torch.no_grad():
        for _ in range(steps):
            keep = torch.from_numpy((rng.random(graph.n_neurons) >= dropout).astype(np.float32))
            cur = torch.sparse.mm(w_coo, (x * keep).unsqueeze(1)).squeeze(1)
            v = 0.85 * v + cur + 0.15 * x
            spk = (v >= 0.35).float()
            v = torch.where(spk > 0, torch.zeros_like(v), v)
            x = spk
            p9_hits += float(spk[dn_start:dn_mid].mean().item())
            mdn_hits += float(spk[dn_mid:dn_end].mean().item())
    selectivity = max(0.0, (p9_hits - mdn_hits) / float(steps))
    return float(min(1.0, selectivity * 2.5))


def _train_and_eval_mlp_baseline(dropout_levels: Tuple[float, ...], n_seeds: int) -> Dict[float, float]:
    torch.manual_seed(42)
    mlp = MLPConnectomeBaseline(in_dim=16, hidden=64, out_dim=4)
    opt = torch.optim.Adam(mlp.parameters(), lr=5e-3)
    crit = nn.CrossEntropyLoss()
    # Train on clean 16-d sensory vectors (pool 0..7 = fwd, pool 8..15 = rev)
    x_tr = torch.zeros((40, 16), dtype=torch.float32)
    y_tr = torch.zeros(40, dtype=torch.long)
    x_tr[:20, :8] = 1.0
    y_tr[:20] = 0
    x_tr[20:, 8:] = 1.0
    y_tr[20:] = 1
    for _ in range(40):
        opt.zero_grad()
        loss = crit(mlp(x_tr), y_tr)
        loss.backward()
        opt.step()

    mlp.eval()
    results: Dict[float, float] = {}
    for d_rate in dropout_levels:
        vals = []
        for s in range(n_seeds):
            rng = np.random.default_rng(500 + s)
            probe = torch.zeros((1, 16), dtype=torch.float32)
            probe[0, :8] = torch.from_numpy((rng.random(8) >= d_rate).astype(np.float32))
            with torch.no_grad():
                probs = torch.softmax(mlp(probe), dim=-1)[0]
                vals.append(float(max(0.0, probs[0].item() - probs[1].item())))
        results[float(d_rate)] = float(np.mean(vals))
    return results


def run_dropout_ablation(
    graph: ConnectomeGraph,
    dropout_levels: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5),
    n_seeds: int = 10,
) -> Dict[str, object]:
    """Compare Real Sub-Connectome vs Maslov-Sneppen Null vs MLP across spike dropout."""
    real_scores_all: List[float] = []
    null_scores_all: List[float] = []
    per_level: List[Dict[str, float]] = []

    null_graph = maslov_sneppen_rewire(graph, seed=99)
    mlp_scores = _train_and_eval_mlp_baseline(dropout_levels, n_seeds=n_seeds)
    for d_rate in dropout_levels:
        r_vals = [_eval_graph_under_dropout(graph, d_rate, seed=100 + s) for s in range(n_seeds)]
        n_vals = [_eval_graph_under_dropout(null_graph, d_rate, seed=200 + s) for s in range(n_seeds)]
        real_scores_all.extend(r_vals)
        null_scores_all.extend(n_vals)
        per_level.append(
            {
                "dropout": float(d_rate),
                "real_mean": float(np.mean(r_vals)),
                "null_mean": float(np.mean(n_vals)),
                "mlp_mean": mlp_scores[float(d_rate)],
            }
        )

    sig = compare_models_significance(real_scores_all, null_scores_all, seed=42)
    return {
        "n_seeds": n_seeds,
        "per_level": per_level,
        "wilcoxon_p_real_vs_null": None if np.isnan(sig["wilcoxon_p"]) else sig["wilcoxon_p"],
        "mean_diff_real_minus_null": sig["delta_mean"],
        "significant_p_lt_0_05": sig["significant_p_lt_0_05"],
    }
