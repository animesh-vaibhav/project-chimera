from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class ConnectomeGraph:
    source: str
    n_neurons: int
    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_weights: np.ndarray
    partitions: Dict[str, Tuple[int, int]]

    def to_sparse_coo(self) -> torch.Tensor:
        idx = torch.tensor(np.vstack([self.edge_dst, self.edge_src]), dtype=torch.long)
        vals = torch.tensor(self.edge_weights, dtype=torch.float32)
        return torch.sparse_coo_tensor(idx, vals, (self.n_neurons, self.n_neurons)).coalesce()


def load_subconnectome_graph(
    n_neurons: int = 2400,
    connectome_dir: pathlib.Path = pathlib.Path("assets/connectome"),
    seed: int = 42,
) -> ConnectomeGraph:
    """Load FlyWire v783 / MaleCNS sub-connectome if present, else construct structured bio-partitioned graph."""
    if not (2000 <= n_neurons <= 5000):
        raise ValueError(f"Live sub-connectome requires 2000..5000 neurons, got {n_neurons}")

    # Check for real FlyWire edge parquet/npz export
    pq_path = connectome_dir / "Connectivity_783.parquet"
    if pq_path.exists():
        import pandas as pd

        df = pd.read_parquet(pq_path)
        if {"pre", "post", "weight"}.issubset(df.columns):
            sub = df[(df["pre"] < n_neurons) & (df["post"] < n_neurons)]
            if len(sub) > 0:
                return ConnectomeGraph(
                    source="FlyWire_v783_parquet",
                    n_neurons=n_neurons,
                    edge_src=sub["pre"].to_numpy(dtype=np.int64),
                    edge_dst=sub["post"].to_numpy(dtype=np.int64),
                    edge_weights=sub["weight"].to_numpy(dtype=np.float32),
                    partitions={
                        "sensory": (0, 400),
                        "kenyon_cells": (400, 1800),
                        "mbon": (1800, 1900),
                        "central_complex": (1900, 2200),
                        "descending": (2200, n_neurons),
                    },
                )

    rng = np.random.default_rng(seed)
    partitions = {
        "sensory": (0, 400),
        "kenyon_cells": (400, 1800),
        "mbon": (1800, 1900),
        "central_complex": (1900, 2200),
        "descending": (2200, n_neurons),
    }

    srcs, dsts, wgts = [], [], []

    def _connect(pre_range: Tuple[int, int], post_range: Tuple[int, int], fanout: int, exc_prob: float, scale: float) -> None:
        p0, p1 = pre_range
        q0, q1 = post_range
        n_edges = (p1 - p0) * fanout
        s = rng.integers(p0, p1, size=n_edges, dtype=np.int64)
        d = rng.integers(q0, q1, size=n_edges, dtype=np.int64)
        signs = np.where(rng.random(n_edges) < exc_prob, 1.0, -1.0)
        w = (signs * rng.uniform(0.05, 0.15, size=n_edges) * scale).astype(np.float32)
        srcs.append(s)
        dsts.append(d)
        wgts.append(w)

    # Feedforward + recurrent Drosophila sensory -> MB / CX -> Descending pathway (channel-segregated P9 vs MDN)
    _connect((0, 200), (400, 1100), fanout=8, exc_prob=0.90, scale=2.2)       # fwd sensory -> fwd KCs
    _connect((200, 400), (1100, 1800), fanout=8, exc_prob=0.90, scale=2.2)    # rev sensory -> rev KCs
    _connect((400, 1100), (1800, 1850), fanout=4, exc_prob=0.85, scale=1.5)   # fwd KCs -> fwd MBONs
    _connect((1100, 1800), (1850, 1900), fanout=4, exc_prob=0.85, scale=1.5)  # rev KCs -> rev MBONs
    _connect((0, 200), (1900, 2050), fanout=6, exc_prob=0.90, scale=2.4)      # fwd sensory -> fwd CX
    _connect((200, 400), (2050, 2200), fanout=6, exc_prob=0.90, scale=2.4)    # rev sensory -> rev CX
    _connect((1900, 2050), (2200, 2300), fanout=8, exc_prob=0.92, scale=2.8)  # fwd CX -> P9 DNs
    _connect((2050, 2200), (2300, 2400), fanout=8, exc_prob=0.92, scale=2.8)  # rev CX -> MDN DNs
    _connect((1800, 1850), (2200, 2300), fanout=4, exc_prob=0.85, scale=1.8)  # fwd MBON -> P9 DNs
    _connect((1850, 1900), (2300, 2400), fanout=4, exc_prob=0.85, scale=1.8)  # rev MBON -> MDN DNs
    # Mutual lateral inhibition across antagonist CX pools
    _connect((1900, 2050), (2050, 2200), fanout=2, exc_prob=0.05, scale=1.0)
    _connect((2050, 2200), (1900, 2050), fanout=2, exc_prob=0.05, scale=1.0)

    return ConnectomeGraph(
        source="structured_drosophila_subconnectome",
        n_neurons=n_neurons,
        edge_src=np.concatenate(srcs),
        edge_dst=np.concatenate(dsts),
        edge_weights=np.concatenate(wgts),
        partitions=partitions,
    )
