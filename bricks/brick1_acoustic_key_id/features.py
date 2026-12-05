from __future__ import annotations

import warnings
from typing import Tuple

import cv2
import librosa
import numpy as np

SAMPLE_RATE = 48000
SLICE_SAMPLES = 12000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128


def normalize_slice_length(audio_2ch: np.ndarray, target_samples: int = SLICE_SAMPLES) -> np.ndarray:
    """Ensure exact (target_samples, 2) float32 array without shape drift."""
    a = np.asarray(audio_2ch, dtype=np.float32)
    if a.ndim == 1:
        a = np.column_stack([a, a])
    if a.shape[1] < 2:
        a = np.column_stack([a[:, 0], a[:, 0]])
    elif a.shape[1] > 2:
        a = a[:, :2]
    n = a.shape[0]
    if n == target_samples:
        return np.ascontiguousarray(a, dtype=np.float32)
    if n > target_samples:
        start = (n - target_samples) // 2
        return np.ascontiguousarray(a[start : start + target_samples], dtype=np.float32)
    out = np.zeros((target_samples, 2), dtype=np.float32)
    out[:n] = a
    return out


def _align_2d(arr_2d: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    h_out, w_out = target_hw
    a = np.asarray(arr_2d, dtype=np.float32)
    if a.ndim != 2:
        a = np.atleast_2d(a).astype(np.float32)
    if a.shape == (h_out, w_out):
        return np.ascontiguousarray(a, dtype=np.float32)
    resized = cv2.resize(a, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized, dtype=np.float32)


def compute_cos_ipd(
    left: np.ndarray,
    right: np.ndarray,
    target_hw: Tuple[int, int],
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    stft_l = librosa.stft(y=left, n_fft=n_fft, hop_length=hop_length)
    stft_r = librosa.stft(y=right, n_fft=n_fft, hop_length=hop_length)
    cos_ipd_raw = np.cos(np.angle(stft_l * np.conj(stft_r))).astype(np.float32)
    return _align_2d(cos_ipd_raw, target_hw)


def extract_single_feature_3ch(
    audio_2ch: np.ndarray,
    mode: str = "stft",
    fs: int = SAMPLE_RATE,
) -> np.ndarray:
    """Extract a single 3-channel tensor [L, R, cos(IPD)] for 'stft', 'mel', or 'cqt'."""
    aligned = normalize_slice_length(audio_2ch, SLICE_SAMPLES)
    x_l = np.ascontiguousarray(aligned[:, 0], dtype=np.float32)
    x_r = np.ascontiguousarray(aligned[:, 1], dtype=np.float32)

    if mode == "stft":
        s_l = np.log1p(np.abs(librosa.stft(y=x_l, n_fft=N_FFT, hop_length=HOP_LENGTH))).astype(np.float32)
        s_r = np.log1p(np.abs(librosa.stft(y=x_r, n_fft=N_FFT, hop_length=HOP_LENGTH))).astype(np.float32)
        ipd = compute_cos_ipd(x_l, x_r, target_hw=s_l.shape, n_fft=N_FFT, hop_length=HOP_LENGTH)
        return np.stack((s_l, _align_2d(s_r, s_l.shape), ipd), axis=0).astype(np.float32)

    if mode == "mel":
        m_l = librosa.power_to_db(
            librosa.feature.melspectrogram(y=x_l, sr=fs, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS),
            ref=np.max,
        ).astype(np.float32)
        m_r = librosa.power_to_db(
            librosa.feature.melspectrogram(y=x_r, sr=fs, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS),
            ref=np.max,
        ).astype(np.float32)
        ipd = compute_cos_ipd(x_l, x_r, target_hw=m_l.shape, n_fft=N_FFT, hop_length=HOP_LENGTH)
        return np.stack((m_l, _align_2d(m_r, m_l.shape), ipd), axis=0).astype(np.float32)

    if mode == "cqt":
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="librosa")
            c_l = np.log1p(
                np.abs(librosa.cqt(y=x_l, sr=fs, hop_length=HOP_LENGTH, fmin=130.81, n_bins=84, bins_per_octave=24))
            ).astype(np.float32)
            c_r = np.log1p(
                np.abs(librosa.cqt(y=x_r, sr=fs, hop_length=HOP_LENGTH, fmin=130.81, n_bins=84, bins_per_octave=24))
            ).astype(np.float32)
        ipd = compute_cos_ipd(x_l, x_r, target_hw=c_l.shape, n_fft=N_FFT, hop_length=HOP_LENGTH)
        return np.stack((c_l, _align_2d(c_r, c_l.shape), ipd), axis=0).astype(np.float32)

    raise ValueError(f"Unsupported feature mode: {mode!r}")


def extract_features_3ch(
    audio_2ch: np.ndarray, fs: int = SAMPLE_RATE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 3-channel tensors [log1p(L), log1p(R), cos(IPD)] for STFT, Log-Mel, and CQT."""
    return (
        extract_single_feature_3ch(audio_2ch, mode="stft", fs=fs),
        extract_single_feature_3ch(audio_2ch, mode="mel", fs=fs),
        extract_single_feature_3ch(audio_2ch, mode="cqt", fs=fs),
    )


if __name__ == "__main__":
    odd = np.random.default_rng(0).normal(0, 0.05, size=(11987, 2)).astype(np.float32)
    stft3, mel3, cqt3 = extract_features_3ch(odd)
    assert stft3.shape == (3, 513, 47) and mel3.shape == (3, 128, 47) and cqt3.shape == (3, 84, 47)
    print(f"FEATURES_3CH_PASS | STFT={stft3.shape} | LogMel={mel3.shape} | CQT={cqt3.shape}")