from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def summarize_xai_explanations(
    blendshape_vector_52: np.ndarray,
    blendshape_names: Sequence[str] | None = None,
    spectrogram_3ch: np.ndarray | None = None,
) -> Dict[str, object]:
    """Extract Top-5 active blendshapes and Top-3 spectrogram frequency bands for UI XAI Inspector."""
    bs = np.asarray(blendshape_vector_52, dtype=np.float32).reshape(-1)
    names = list(blendshape_names) if blendshape_names and len(blendshape_names) == len(bs) else [f"bs_{i:02d}" for i in range(len(bs))]
    top_idx = np.argsort(np.abs(bs))[-5:][::-1]
    top_blendshapes: List[Dict[str, object]] = [
        {"name": names[int(i)], "activation": float(bs[int(i)])}
        for i in top_idx
    ]

    top_freq_bands: List[Dict[str, object]] = []
    if spectrogram_3ch is not None and spectrogram_3ch.ndim == 3:
        energy_per_bin = np.mean(spectrogram_3ch[:2], axis=(0, 2))
        n_bins = len(energy_per_bin)
        band_idx = np.argsort(energy_per_bin)[-3:][::-1]
        for b in band_idx:
            hz_est = float(b) * (24000.0 / max(1, n_bins - 1))
            top_freq_bands.append({"bin": int(b), "approx_hz": round(hz_est, 1), "energy": float(energy_per_bin[int(b)])})

    return {"top_blendshapes": top_blendshapes, "top_freq_bands": top_freq_bands}
