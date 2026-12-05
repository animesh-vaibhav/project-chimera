from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def si_sdr_loss(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative Scale-Invariant Signal-to-Distortion Ratio loss (lower is better)."""
    est = estimate.squeeze(1) if estimate.ndim == 3 else estimate
    tgt = target.squeeze(1) if target.ndim == 3 else target
    est = est - est.mean(dim=-1, keepdim=True)
    tgt = tgt - tgt.mean(dim=-1, keepdim=True)
    dot = torch.sum(est * tgt, dim=-1, keepdim=True)
    tgt_pow = torch.sum(tgt ** 2, dim=-1, keepdim=True) + eps
    proj = (dot / tgt_pow) * tgt
    noise = est - proj
    ratio = (torch.sum(proj ** 2, dim=-1) + eps) / (torch.sum(noise ** 2, dim=-1) + eps)
    return -10.0 * torch.log10(ratio).mean()


class MultiResSTFTLoss(nn.Module):
    """Multi-Resolution STFT spectral convergence + log-magnitude loss ({512, 1024, 2048})."""

    def __init__(self, fft_sizes: Tuple[int, ...] = (512, 1024, 2048)) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes

    def forward(self, estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        est = estimate.squeeze(1) if estimate.ndim == 3 else estimate
        tgt = target.squeeze(1) if target.ndim == 3 else target
        total = est.new_tensor(0.0)
        for n_fft in self.fft_sizes:
            hop = n_fft // 4
            win = torch.hann_window(n_fft, device=est.device, dtype=est.dtype)
            s_est = torch.abs(torch.stft(est, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)) + 1e-7
            s_tgt = torch.abs(torch.stft(tgt, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)) + 1e-7
            sc = torch.norm(s_tgt - s_est, p="fro") / (torch.norm(s_tgt, p="fro") + 1e-7)
            mag = F.l1_loss(torch.log(s_est), torch.log(s_tgt))
            total = total + sc + mag
        return total / float(len(self.fft_sizes))


class CompositeRestorerLoss(nn.Module):
    """Weighted Brick 3 objective: 0.4 * SI-SDR + 0.6 * MultiRes-STFT."""

    def __init__(self, w_sisdr: float = 0.4, w_stft: float = 0.6) -> None:
        super().__init__()
        self.w_sisdr = w_sisdr
        self.w_stft = w_stft
        self.mr_stft = MultiResSTFTLoss(fft_sizes=(512, 1024, 2048))

    def forward(self, estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.w_sisdr * si_sdr_loss(estimate, target) + self.w_stft * self.mr_stft(estimate, target)
