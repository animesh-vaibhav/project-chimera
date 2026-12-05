from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from bricks.brick3_low_snr_restorer.restorer import BRICK3_SAMPLE_RATE


@dataclass(frozen=True)
class PairedAlignmentResult:
    clean_aligned: np.ndarray
    degraded_aligned: np.ndarray
    lag_samples: int
    lag_ms: float


def align_paired_16k(
    clean_16k: np.ndarray,
    degraded_16k: np.ndarray,
    sample_rate: int = BRICK3_SAMPLE_RATE,
    max_lag_samples: int = 320,
) -> PairedAlignmentResult:
    """Align paired clean & degraded 16 kHz mono recordings via FFT cross-correlation (<1 ms error)."""
    c = np.asarray(clean_16k, dtype=np.float32).reshape(-1)
    d = np.asarray(degraded_16k, dtype=np.float32).reshape(-1)
    n = min(len(c), len(d))
    c, d = c[:n], d[:n]
    if n < 32:
        return PairedAlignmentResult(c, d, 0, 0.0)

    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(c - np.mean(c), n=n_fft) * np.conj(np.fft.rfft(d - np.mean(d), n=n_fft)), n=n_fft)
    win = np.concatenate([cc[-max_lag_samples:], cc[: max_lag_samples + 1]])
    lag = int(np.argmax(win)) - max_lag_samples
    lag_ms = (lag / float(sample_rate)) * 1000.0

    # Shift degraded relative to clean so they overlap synchronously
    if lag > 0:
        c_al = c[lag:]
        d_al = d[: len(c_al)]
    elif lag < 0:
        d_al = d[-lag:]
        c_al = c[: len(d_al)]
    else:
        c_al, d_al = c, d

    return PairedAlignmentResult(
        clean_aligned=np.ascontiguousarray(c_al, dtype=np.float32),
        degraded_aligned=np.ascontiguousarray(d_al, dtype=np.float32),
        lag_samples=lag,
        lag_ms=lag_ms,
    )
