import pathlib
import numpy as np
import pandas as pd

df = pd.read_parquet('data/brick1_audio/metadata/keystrokes_meta.parquet')
cached_dir = pathlib.Path('data/brick1_audio/cached')
sample_file = df.iloc[0]['file']
sample = np.load(cached_dir / sample_file)

print(f'Total Slices: {len(df)} | Unique Classes: {df["key"].nunique()}')
print(f'STFT Shape:    {sample["stft"].shape}')
print(f'Log-Mel Shape: {sample["mel"].shape}')
print(f'CQT Shape:     {sample["cqt"].shape}')
print('--- Class Frequencies (Top 10) ---')
print(df['key'].value_counts().head(10))
