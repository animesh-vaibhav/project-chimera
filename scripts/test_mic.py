import sounddevice as sd
import numpy as np

SAMPLE_RATE = 48000
CHANNELS = 2
DURATION = 3.0

print('\n--- RECORDING 3 SECONDS. TYPE A FEW KEYS NOW... ---')
frames = int(DURATION * SAMPLE_RATE)
rec = sd.rec(frames, samplerate=SAMPLE_RATE, channels=CHANNELS, dtype='float32')
sd.wait()

level_ch0 = float(np.max(np.abs(rec[:, 0])))
level_ch1 = float(np.max(np.abs(rec[:, 1])))
max_peak = max(level_ch0, level_ch1)
rms_energy = float(np.sqrt(np.mean(rec ** 2)))

print('\n=== HARDWARE AUDIO CALIBRATION REPORT ===')
print(f'Left Channel Peak:  {level_ch0:.4f} | Right Channel Peak: {level_ch1:.4f}')
print(f'Maximum Peak:       {max_peak:.4f}')
print(f'Overall RMS Energy: {rms_energy:.4f}')

if max_peak >= 0.990:
    print('\n[WARNING] CLIPPING DETECTED! Reduce Windows Microphone volume to 65-75%.')
elif max_peak < 0.150:
    print('\n[WARNING] SIGNAL TOO WEAK! Increase Windows Microphone volume in Sound Settings.')
else:
    print('\n[SUCCESS] INPUT LEVEL IN IDEAL RANGE (0.50 - 0.85).')
