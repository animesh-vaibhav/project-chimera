import time
import pathlib
import threading
import numpy as np
import sounddevice as sd
from scipy import signal
from pynput import keyboard

SAMPLE_RATE = 48000
CHANNELS = 2
WINDOW_SEC = 0.300
WINDOW_SAMPLES = int(WINDOW_SEC * SAMPLE_RATE)
PRE_PEAK_SAMPLES = int(0.050 * SAMPLE_RATE)

class KeystrokeRecorder:
    def __init__(self, out_dir='data/brick1_audio/slices'):
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = SAMPLE_RATE
        self.channels = CHANNELS
        self.buffer_size = 48000 * 10
        self.ring_buffer = np.zeros((self.buffer_size, CHANNELS), dtype=np.float32)
        self.write_idx = 0
        self.lock = threading.Lock()
        self.sos = signal.butter(4, 100, 'hp', fs=SAMPLE_RATE, output='sos')
        self.count = 0

    def audio_callback(self, indata, frames, time_info, status):
        with self.lock:
            n = len(indata)
            end = (self.write_idx + n) % self.buffer_size
            if self.write_idx + n <= self.buffer_size:
                self.ring_buffer[self.write_idx:self.write_idx + n] = indata
            else:
                first = self.buffer_size - self.write_idx
                self.ring_buffer[self.write_idx:] = indata[:first]
                self.ring_buffer[:n - first] = indata[first:]
            self.write_idx = end

    def extract_slice(self):
        with self.lock:
            curr_idx = self.write_idx
            buf = np.empty_like(self.ring_buffer)
            buf[:] = self.ring_buffer
        search_len = int(0.050 * self.sample_rate)
        end = curr_idx
        start = (end - search_len) % self.buffer_size
        if start < end:
            segment = buf[start:end]
        else:
            segment = np.vstack((buf[start:], buf[:end]))
        energy = np.sum(segment ** 2, axis=1)
        if len(energy) == 0:
            return None
        peak_offset = int(np.argmax(energy))
        abs_peak = (start + peak_offset) % self.buffer_size
        slice_start = (abs_peak - PRE_PEAK_SAMPLES) % self.buffer_size
        slice_end = (slice_start + WINDOW_SAMPLES) % self.buffer_size
        if slice_start < slice_end:
            raw_slice = buf[slice_start:slice_end]
        else:
            raw_slice = np.vstack((buf[slice_start:], buf[:slice_end]))
        if np.max(np.abs(raw_slice)) >= 0.995:
            print('[WARNING] Key strike clipped (>= 0.995)! Discarded.')
            return None
        filtered = np.zeros_like(raw_slice)
        for c in range(self.channels):
            filtered[:, c] = signal.sosfilt(self.sos, raw_slice[:, c])
        return filtered

    def on_press(self, key):
        if key == keyboard.Key.esc:
            print('\n[STOP] ESC pressed. Shutting down acquisition engine...')
            return False
        try:
            key_name = key.char if hasattr(key, 'char') and key.char else str(key)
        except Exception:
            key_name = str(key)
        time.sleep(0.250)
        audio_slice = self.extract_slice()
        if audio_slice is not None:
            ts = int(time.perf_counter_ns())
            clean_name = ''.join([c for c in key_name if c.isalnum() or c in ('_', '-')]) or 'key'
            fn = self.out_dir / f'stroke_{clean_name}_{ts}.npz'
            np.savez_compressed(fn, audio=audio_slice, key=key_name, timestamp=ts)
            self.count += 1
            print(f'[{self.count}] Captured: {key_name} -> {fn.name}')

    def run(self):
        print('\n=====================================================')
        print('  PROJECT CHIMERA: BRICK 1 KEYSTROKE ACQUISITION')
        print('  Sampling: 48 kHz Stereo | Window: 300 ms (50ms pre / 250ms post)')
        print('  Butterworth 100 Hz HPF Active | Clipping Filter >= 0.995')
        print('=====================================================')
        print('>>> Type keys naturally. Press [ESC] when finished.\n')
        with sd.InputStream(samplerate=self.sample_rate, channels=self.channels, callback=self.audio_callback):
            with keyboard.Listener(on_press=self.on_press) as listener:
                listener.join()
        print(f'\n[DONE] Acquisition finished. Total clean strokes saved: {self.count}')

if __name__ == "__main__":
    recorder = KeystrokeRecorder()
    recorder.run()
