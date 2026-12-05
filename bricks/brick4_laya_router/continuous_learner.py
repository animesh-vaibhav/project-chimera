from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from bricks.brick4_laya_router.calibrator import CalibratedChannelHead


@dataclass(frozen=True)
class AdaptationResult:
    n_samples: int
    epochs: int
    elapsed_s: float
    loss_before: float
    loss_after: float


def run_local_continuous_update(
    model: CalibratedChannelHead,
    features: np.ndarray,
    labels: np.ndarray,
    epochs: int = 12,
    lr: float = 2e-3,
) -> AdaptationResult:
    """Perform fast CPU local adaptation on 200-300 harvested edge cases."""
    t0 = time.perf_counter()
    x = torch.from_numpy(np.asarray(features, dtype=np.float32))
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    model.eval()
    with torch.no_grad():
        loss_before = float(crit(model(x), y).item())

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        loss_after = float(crit(model(x), y).item())

    return AdaptationResult(
        n_samples=int(len(y)),
        epochs=epochs,
        elapsed_s=time.perf_counter() - t0,
        loss_before=loss_before,
        loss_after=loss_after,
    )
