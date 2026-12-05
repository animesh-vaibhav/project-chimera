from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import optimize
from sklearn.metrics import log_loss

from core.eval_suite import compute_ece


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


@dataclass(frozen=True)
class CalibrationResult:
    temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float
    tau_star: float
    selective_risk_at_tau: float
    coverage_at_tau: float


def fit_temperature_nll(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Optimize scalar temperature T* > 0 minimizing validation negative log-likelihood."""
    n_classes = val_logits.shape[1]
    labels_all = np.arange(n_classes)

    def _obj(t: float) -> float:
        p = softmax_logits(val_logits, temperature=t)
        return float(log_loss(val_labels, p, labels=labels_all))

    res = optimize.minimize_scalar(_obj, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def select_risk_coverage_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    max_selective_risk: float = 0.02,
) -> Tuple[float, float, float]:
    """Find lowest confidence threshold tau* keeping error <= max_selective_risk."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == labels).astype(np.float64)

    best_tau = 0.99
    best_cov = 0.0
    best_risk = 0.0
    for tau in np.linspace(0.40, 0.99, 60):
        mask = conf >= tau
        cov = float(np.mean(mask))
        if cov == 0.0:
            continue
        risk = float(1.0 - np.mean(correct[mask]))
        if risk <= max_selective_risk and cov >= best_cov:
            best_tau = float(tau)
            best_cov = cov
            best_risk = risk
            break
    else:
        # Fallback to highest threshold with non-zero coverage
        mask = conf >= 0.90
        if np.any(mask):
            best_tau = 0.90
            best_cov = float(np.mean(mask))
            best_risk = float(1.0 - np.mean(correct[mask]))
    return best_tau, best_risk, best_cov


def calibrate_router_logits(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    max_selective_risk: float = 0.02,
) -> CalibrationResult:
    p_before = softmax_logits(test_logits, temperature=1.0)
    ece_before, _, _, _, _ = compute_ece(p_before, test_labels, n_bins=10)
    labels_all = np.arange(test_logits.shape[1])
    nll_before = float(log_loss(test_labels, p_before, labels=labels_all))

    t_star = fit_temperature_nll(val_logits, val_labels)
    p_val_cal = softmax_logits(val_logits, temperature=t_star)
    tau_star, _, _ = select_risk_coverage_threshold(p_val_cal, val_labels, max_selective_risk=max_selective_risk)

    p_after = softmax_logits(test_logits, temperature=t_star)
    ece_after, _, _, _, _ = compute_ece(p_after, test_labels, n_bins=10)
    nll_after = float(log_loss(test_labels, p_after, labels=labels_all))

    conf_te = np.max(p_after, axis=1)
    pred_te = np.argmax(p_after, axis=1)
    mask = conf_te >= tau_star
    cov = float(np.mean(mask))
    risk = float(1.0 - np.mean(pred_te[mask] == test_labels[mask])) if np.any(mask) else 0.0

    return CalibrationResult(
        temperature=t_star,
        ece_before=ece_before,
        ece_after=ece_after,
        nll_before=nll_before,
        nll_after=nll_after,
        tau_star=tau_star,
        selective_risk_at_tau=risk,
        coverage_at_tau=cov,
    )


class CalibratedChannelHead(nn.Module):
    """Compact neural routing head (<10 choices) compatible with temperature scaling."""

    def __init__(self, in_dim: int = 8, num_choices: int = 6) -> None:
        super().__init__()
        if num_choices > 10:
            raise ValueError(f"Choice head exceeds <=10 limit: {num_choices}")
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, num_choices),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
