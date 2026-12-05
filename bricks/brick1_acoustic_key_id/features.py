from __future__ import annotations

from typing import Tuple

import cv2
import librosa
import numpy as np

SAMPLE_RATE = 48000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128


def _align_2d(arr_2d: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Align any 2D array to exact (height, width) float32 grid."""
    h_out, w_out = target_hw
    a = np.asarray(arr_2d, dtype=np.float32)
    if a.shape == (h_out, w_out):
        return a
    resized = cv2.resize(a, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
    return np.asarray(resized, dtype=np.float32)


def compute_cos_ipd(
    left: np.ndarray,
    right: np.ndarray,
    target_hw: Tuple[int, int],
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Compute cosine of Inter-Channel Phase Difference aligned to (H, W)."""
    stft_l = librosa.stft(y=left, n_fft=n_fft, hop_length=hop_length)
    stft_r = librosa.stft(y=right, n_fft=n_fft, hop_length=hop_length)
    cos_ipd_raw = np.cos(np.angle(stft_l * np.conj(stft_r))).astype(np.float32)
    return _align_2d(cos_ipd_raw, target_hw)


def extract_features_3ch(
    audio_2ch: np.ndarray, fs: int = SAMPLE_RATE
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 3-channel tensors [log1p(L), log1p(R), cos(IPD)] for STFT, Log-Mel, and CQT."""
    if audio_2ch.ndim != 2 or audio_2ch.shape[1] < 2:
        raise ValueError(f"Expected stereo audio (N, 2), got shape {audio_2ch.shape}")

    x_l = np.ascontiguousarray(audio_2ch[:, 0], dtype=np.float32)
    x_r = np.ascontiguousarray(audio_2ch[:, 1], dtype=np.float32)

    # 1. 3-Channel Log1p Linear STFT
    s_l = np.log1p(np.abs(librosa.stft(y=x_l, n_fft=N_FFT, hop_length=HOP_LENGTH))).astype(np.float32)
    s_r = np.log1p(np.abs(librosa.stft(y=x_r, n_fft=N_FFT, hop_length=HOP_LENGTH))).astype(np.float32)
    ipd_stft = compute_cos_ipd(x_l, x_r, target_hw=s_l.shape, n_fft=N_FFT, hop_length=HOP_LENGTH)
    linear_stft_3ch = np.stack((s_l, _align_2d(s_r, s_l.shape), ipd_stft), axis=0).astype(np.float32)

    # 2. 3-Channel Log-Mel Spectrogram
    m_l = librosa.power_to_db(
        librosa.feature.melspectrogram(y=x_l, sr=fs, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS),
        ref=np.max,
    ).astype(np.float32)
    m_r = librosa.power_to_db(
        librosa.feature.melspectrogram(y=x_r, sr=fs, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS),
        ref=np.max,
    ).astype(np.float32)
    ipd_mel = compute_cos_ipd(x_l, x_r, target_hw=m_l.shape, n_fft=N_FFT, hop_length=HOP_LENGTH)
    log_mel_3ch = np.stack((m_l, _align_2d(m_r, m_l.shape), ipd_mel), axis=0).astype(np.float32)

    # 3. 3-Channel CQT (safe fmin for 48 kHz + 250 ms slices)
    c_l = np.log1p(
        np.abs(librosa.cqt(y=x_l, sr=fs, hop_length=HOP_LENGTH, fmin=130.81, n_bins=min(N_MELS, 84), bins_per_octave=24))
    ).astype(np.float32)
    c_r = np.log1p(
        np.abs(librosa.cqt(y=x_r, sr=fs, hop_length=HOP_LENGTH, fmin=130.81, n_bins=min(N_MELS, 84), bins_per_octave=24))
    ).astype(np.float32)
    ipd_cqt = compute_cos_ipd(x_l, x_r, target_hw=c_l.shape, n_fft=N_FFT, hop_length=HOP_LENGTH)
    cqt_3ch = np.stack((c_l, _align_2d(c_r, c_l.shape), ipd_cqt), axis=0).astype(np.float32)

    return linear_stft_3ch, log_mel_3ch, cqt_3ch


if __name__ == "__main__":
    dummy = np.random.default_rng(0).normal(0, 0.05, size=(12000, 2)).astype(np.float32)
    stft3, mel3, cqt3 = extract_features_3ch(dummy)
    assert stft3.shape[0] == 3 and mel3.shape[0] == 3 and cqt3.shape[0] == 3
    assert stft3.dtype == np.float32 and mel3.dtype == np.float32 and cqt3.dtype == np.float32
    print(f"FEATURES_3CH_PASS | STFT={stft3.shape} | LogMel={mel3.shape} | CQT={cqt3.shape}")