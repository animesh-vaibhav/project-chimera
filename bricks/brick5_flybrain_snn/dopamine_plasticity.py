from __future__ import annotations

import torch


class DopamineThreeFactorPlasticity:
    """Backprop-free 3-factor KC -> MBON eligibility trace plasticity modulated by PAM/PPL1."""

    def __init__(
        self,
        n_kc: int,
        n_mbon: int,
        lr: float = 0.01,
        trace_decay: float = 0.85,
        w_min: float = -1.0,
        w_max: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.lr = lr
        self.trace_decay = trace_decay
        self.w_min = w_min
        self.w_max = w_max
        gen = torch.Generator().manual_seed(seed)
        self.weights = 0.1 * torch.rand((n_mbon, n_kc), generator=gen)
        self.eligibility = torch.zeros_like(self.weights)

    def step(
        self,
        kc_spikes: torch.Tensor,
        mbon_spikes: torch.Tensor,
        dopamine_signal: float,
    ) -> torch.Tensor:
        """Update eligibility trace and apply dW = eta * e * D(t)."""
        pre = kc_spikes.detach().reshape(1, -1)
        post = mbon_spikes.detach().reshape(-1, 1)
        self.eligibility = self.trace_decay * self.eligibility + torch.matmul(post, pre)
        if abs(dopamine_signal) > 1e-6:
            self.weights = torch.clamp(
                self.weights + self.lr * float(dopamine_signal) * self.eligibility,
                min=self.w_min,
                max=self.w_max,
            )
        return self.weights
