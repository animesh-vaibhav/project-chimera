from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy import signal


def wiener_filter_16k(degraded_16k: np.ndarray, mysize: int = 29) -> np.ndarray:
    """Traditional spectral/Wiener baseline on 16 kHz mono waveforms."""
    arr = np.asarray(degraded_16k, dtype=np.float64)
    filtered = signal.wiener(arr, mysize=mysize)
    filtered = np.nan_to_num(filtered, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(filtered, dtype=np.float32)


class GTCRNRestorer(nn.Module):
    """Lightweight Grouped Temporal Convolutional-Recurrent waveform restorer (16 kHz mono)."""

    def __init__(self, n_fft: int = 512, hop_length: int = 128, hidden: int = 64) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        n_bins = n_fft // 2 + 1
        self.enc = nn.Sequential(
            nn.Conv1d(n_bins, hidden, kernel_size=3, padding=1, groups=1),
            nn.ReLU(),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.mask_head = nn.Sequential(nn.Linear(hidden, n_bins), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_len = x.shape[-1]
        wav = x.squeeze(1) if x.ndim == 3 else x
        win = torch.hann_window(self.n_fft, device=wav.device, dtype=wav.dtype)
        spec = torch.stft(wav, n_fft=self.n_fft, hop_length=self.hop_length, window=win, return_complex=True)
        mag = torch.abs(spec)
        phase = torch.angle(spec)
        h = self.enc(torch.log1p(mag)).transpose(1, 2)
        h, _ = self.gru(h)
        mask = self.mask_head(h).transpose(1, 2)
        restored_spec = torch.polar(mag * mask, phase)
        out = torch.istft(restored_spec, n_fft=self.n_fft, hop_length=self.hop_length, window=win, length=orig_len)
        return out.unsqueeze(1)
