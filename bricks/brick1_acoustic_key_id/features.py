import pathlib
import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm

SAMPLE_RATE = 48000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128

def extract_features_single(audio_2ch, fs=SAMPLE_RATE):
    x0l = np.ascontiguousarray(audio_2ch[:, 0], dtype=np.float32)
    x1r = np.ascontiguousarray(audio_2ch[:, 1], dtype=np.float32)
    
    stft_l = np.abs(librosa.stft(y=x0l, n_fft=N_FFT, hop_length=HOP_LENGTH))
    stft_r = np.abs(librosa.stft(y=x1r, n_fft=N_FFT, hop_length=HOP_LENGTH))
    linear_stft = np.stack((stft_l, stft_r), axis=0)
    
    mel_l = librosa.feature.melspectrogram(y=x0l, sr=fs, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    mel_r = librosa.feature.melspectrogram(y=x1r, sr=fs, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    log_mel = np.stack((librosa.power_to_db(mel_l), librosa.power_to_db(mel_r)), axis=0)
    
    cqt_l = np.abs(librosa.cqt(y=x0l, sr=fs, hop_length=HOP_LENGTH, n_bins=N_MELS, bins_per_octave=24))
    cqt_r = np.abs(librosa.cqt(y=x1r, sr=fs, hop_length=HOP_LENGTH, n_bins=N_MELS, bins_per_octave=24))
    cqt = np.stack((cqt_l, cqt_r), axis=0)
    
    return linear_stft, log_mel, cqt

def process_all_slices():
    in_dir = pathlib.Path('data/brick1_audio/slices')
    out_dir = pathlib.Path('data/brick1_audio/cached')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    slices = list(in_dir.glob('*.npz'))
    print(f'=== PROCESSING {len(slices)} STEREO KEYSTROKE SLICES ===')
    
    records = []
    for p in tqdm(slices, desc='Extracting STFT/Mel/CQT'):
        data = np.load(p)
        audio = data['audio']
        key = str(data['key'])
        ts = int(data['timestamp'])
        
        linear, mel, cqt = extract_features_single(audio)
        
        feature_fn = out_dir / f"features_{p.stem}.npz"
        np.savez_compressed(feature_fn, stft=linear, mel=mel, cqt=cqt, key=key, timestamp=ts)
        
        records.append({'key': key, 'timestamp': ts, 'file': feature_fn.name})
    
    df = pd.DataFrame(records)
    meta_fn = pathlib.Path('data/brick1_audio/metadata/keystrokes_meta.parquet')
    meta_fn.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(meta_fn, engine='fastparquet')
    print(f'\n[SUCCESS] Extracted features saved to: {out_dir}')
    print(f'[SUCCESS] Parquet metadata saved to: {meta_fn}')

if __name__ == '__main__':
    process_all_slices()
