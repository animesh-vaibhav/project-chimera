from __future__ import annotations

import numpy as np
import torch


def poisson_rate_encode(
    rates_hz: np.ndarray,
    steps: int = 50,
    dt_ms: float = 1.0,
    max_hz: float = 150.0,
    seed: int = 42,
) -> torch.Tensor:
    """Encode firing rates (0..150 Hz) into binary spike trains over a 50 ms bio window."""
    r = np.clip(np.asarray(rates_hz, dtype=np.float32), 0.0, max_hz)
    p = np.clip(r * (dt_ms / 1000.0), 0.0, 0.95)
    rng = np.random.default_rng(seed)
    spikes = (rng.random((steps, len(p))) < p[None, :]).astype(np.float32)
    return torch.from_numpy(spikes)


def temporal_ipi_latency_encode(
    ipi_ms: np.ndarray,
    n_neurons: int,
    steps: int = 50,
    dt_ms: float = 1.0,
) -> torch.Tensor:
    """Encode inter-peak intervals (ms) as first-spike latency across sensory neurons."""
    spikes = torch.zeros((steps, n_neurons), dtype=torch.float32)
    vals = np.asarray(ipi_ms, dtype=np.float32).reshape(-1)
    if len(vals) == 0:
        return spikes
    for i in range(min(n_neurons, len(vals))):
        t_idx = int(np.clip(round(float(vals[i]) / max(dt_ms, 0.1)), 0, steps - 1))
        spikes[t_idx, i] = 1.0
    return spikes
