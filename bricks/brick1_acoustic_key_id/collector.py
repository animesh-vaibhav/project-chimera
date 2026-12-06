from __future__ import annotations

import argparse
import pathlib
import queue
import threading
import time
from typing import Optional

import numpy as np
import pandas as pd
import sounddevice as sd
from pynput import keyboard
from scipy import signal

from bricks.brick1_acoustic_key_id.desk_tap import Stage0EventGate, classify_desk_tap_zone, gcc_phat_parabolic_lag
from core.schemas import AudioEventType

SAMPLE_RATE = 48000
CHANNELS = 2
SLICE_SEC = 0.250
PRE_PEAK_SEC = 0.030
SLICE_SAMPLES = int(SLICE_SEC * SAMPLE_RATE)       # 12,000 samples (250 ms @ 48 kHz)
PRE_PEAK_SAMPLES = int(PRE_PEAK_SEC * SAMPLE_RATE) # 1,440 samples (30 ms pre-peak)

CANONICAL_37_KEYS = {*[chr(c) for c in range(ord("a"), ord("z") + 1)], *[str(d) for d in range(10)], "space"}


def normalize_canonical_key(key: object) -> Optional[str]:
    if key == keyboard.Key.space:
        return "space"
    ch = getattr(key, "char", None)
    if isinstance(ch, str) and len(ch) == 1:
        low = ch.lower()
        if low in CANONICAL_37_KEYS:
            return low
    return None


class StereoKeystrokeCollector:
    def __init__(
        self,
        session_id: str = "session_1",
        user_id: str = "user_01",
        out_dir: str = "data/brick1_audio/slices",
        peak_min: float = 0.02,
        peak_max: float = 0.99,
    ) -> None:
        self.session_id = session_id
        self.user_id = user_id
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.peak_min = peak_min
        self.peak_max = peak_max

        self.buffer_size = SAMPLE_RATE * 10
        self.ring_buffer = np.zeros((self.buffer_size, CHANNELS), dtype=np.float32)
        self.write_idx = 0
        self.lock = threading.Lock()
        self.sos = signal.butter(4, 100.0, btype="hp", fs=SAMPLE_RATE, output="sos")
        self._event_queue: queue.Queue[tuple[str, str, int, float, int]] = queue.Queue()
        self._stop_event = threading.Event()
        self._tap_timestamps_s: list[float] = []
        self._records: list[dict] = []
        self.saved_count = 0
        self.saved_label_counts: dict[str, int] = {}

    def audio_callback(self, indata: np.ndarray, frames: int, time_info: dict, status: sd.CallbackFlags) -> None:
        with self.lock:
            n = len(indata)
            if n == 0:
                return
            end = (self.write_idx + n) % self.buffer_size
            if self.write_idx + n <= self.buffer_size:
                self.ring_buffer[self.write_idx : self.write_idx + n] = indata
            else:
                first = self.buffer_size - self.write_idx
                self.ring_buffer[self.write_idx :] = indata[:first]
                self.ring_buffer[: n - first] = indata[first:]
            self.write_idx = end

    def _read_window(self, start: int, length: int) -> np.ndarray:
        start_mod = start % self.buffer_size
        if start_mod + length <= self.buffer_size:
            return self.ring_buffer[start_mod : start_mod + length].copy()
        first = self.buffer_size - start_mod
        return np.vstack((self.ring_buffer[start_mod:], self.ring_buffer[: length - first]))

    def extract_250ms_slice(self, event_ns: int, anchor_idx: Optional[int] = None) -> Optional[dict]:
        with self.lock:
            if anchor_idx is not None:
                # Search [-15 ms, +45 ms] around the exact ring-buffer write_idx at keypress time.
                pre_search = int(0.015 * SAMPLE_RATE)
                post_search = int(0.045 * SAMPLE_RATE)
                search_len = pre_search + post_search
                start_search = (anchor_idx - pre_search) % self.buffer_size
            else:
                curr_idx = self.write_idx
                search_len = int(0.060 * SAMPLE_RATE)
                start_search = (curr_idx - search_len) % self.buffer_size
            segment = self._read_window(start_search, search_len)

        mono_energy = np.sum(segment ** 2, axis=1)
        if len(mono_energy) == 0:
            return None
        peak_rel = int(np.argmax(mono_energy))
        abs_peak = (start_search + peak_rel) % self.buffer_size
        slice_start = (abs_peak - PRE_PEAK_SAMPLES) % self.buffer_size

        with self.lock:
            raw_slice = self._read_window(slice_start, SLICE_SAMPLES)

        peak_amp = float(np.max(np.abs(raw_slice)))
        clipped = int(np.sum(np.abs(raw_slice) >= 0.999))
        if clipped > 0 or peak_amp >= self.peak_max or peak_amp < self.peak_min:
            return None

        filtered = np.empty_like(raw_slice)
        for ch in range(CHANNELS):
            filtered[:, ch] = signal.sosfilt(self.sos, raw_slice[:, ch])

        burst_start = max(0, PRE_PEAK_SAMPLES - 1200)
        burst_end = min(SLICE_SAMPLES, PRE_PEAK_SAMPLES + 3600)
        lag_samples, lag_us = gcc_phat_parabolic_lag(filtered[burst_start:burst_end], SAMPLE_RATE)
        rms_val = float(np.sqrt(np.mean(filtered ** 2)) + 1e-9)

        return {
            "audio": filtered.astype(np.float32),
            "peak_amp": peak_amp,
            "rms_val": rms_val,
            "clipped_samples": clipped,
            "tdoa_lag_samples": lag_samples,
            "tdoa_lag_us": lag_us,
            "event_ns": event_ns,
        }

    def _on_press(self, key: object) -> Optional[bool]:
        if key == keyboard.Key.esc:
            self._stop_event.set()
            return False
        canon = normalize_canonical_key(key)
        if canon is None:
            return None
        now_ns = time.perf_counter_ns()
        now_s = time.monotonic()
        with self.lock:
            press_write_idx = self.write_idx
        self._event_queue.put(("KEYSTROKE", canon, now_ns, now_s, press_write_idx))
        return None

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set() or not self._event_queue.empty():
            try:
                ev_type, label, ev_ns, ev_s, press_write_idx = self._event_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            target_sleep = SLICE_SEC - PRE_PEAK_SEC + 0.015
            while not self._stop_event.is_set():
                rem = target_sleep - (time.monotonic() - ev_s)
                if rem <= 0:
                    break
                time.sleep(min(rem, 0.02))

            extracted = self.extract_250ms_slice(ev_ns, anchor_idx=press_write_idx)
            if extracted is None:
                continue

            desk_cmd = None
            if ev_type == "DESK_TAP":
                self._tap_timestamps_s.append(ev_s)
                desk_cmd = classify_desk_tap_zone(extracted["tdoa_lag_samples"], self._tap_timestamps_s, ev_s)

            fname = f"{ev_type.lower()}_{self.session_id}_{self.user_id}_{label}_{ev_ns}.npz"
            out_file = self.out_dir / fname
            np.savez_compressed(
                out_file,
                audio=extracted["audio"],
                label=label,
                event_type=ev_type,
                desk_tap_cmd=desk_cmd or "",
                session_id=self.session_id,
                user_id=self.user_id,
                timestamp_ns=ev_ns,
                tdoa_lag_samples=extracted["tdoa_lag_samples"],
            )
            self.saved_count += 1
            self.saved_label_counts[label] = self.saved_label_counts.get(label, 0) + 1
            self._records.append(
                {
                    "file": fname,
                    "label": label,
                    "event_type": ev_type,
                    "desk_tap_cmd": desk_cmd,
                    "session_id": self.session_id,
                    "user_id": self.user_id,
                    "timestamp_ns": ev_ns,
                    "peak_amp": extracted["peak_amp"],
                    "rms_val": extracted["rms_val"],
                    "clipped_samples": extracted["clipped_samples"],
                    "tdoa_lag_samples": extracted["tdoa_lag_samples"],
                    "tdoa_lag_us": extracted["tdoa_lag_us"],
                }
            )
            print(f"[{self.saved_count}] {ev_type}:{label} lag={extracted['tdoa_lag_samples']:+.2f}s -> {fname}")

    def run(self) -> None:
        self._stop_event.clear()
        worker = threading.Thread(target=self._worker_loop, daemon=True)
        worker.start()
        print(f"Recording 48kHz stereo 250ms slices | session={self.session_id} user={self.user_id} | [ESC] to stop")
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32", callback=self.audio_callback):
                with keyboard.Listener(on_press=self._on_press) as listener:
                    listener.join()
        finally:
            self._stop_event.set()
            worker.join(timeout=2.0)
            if self._records:
                meta_dir = pathlib.Path("data/brick1_audio/metadata")
                meta_dir.mkdir(parents=True, exist_ok=True)
                meta_path = meta_dir / f"slices_{self.session_id}_{self.user_id}.parquet"
                if meta_path.exists():
                    part = 2
                    while (meta_dir / f"slices_{self.session_id}_{self.user_id}_part{part}.parquet").exists():
                        part += 1
                    meta_path = meta_dir / f"slices_{self.session_id}_{self.user_id}_part{part}.parquet"
                pd.DataFrame(self._records).to_parquet(meta_path, engine="fastparquet", index=False)
                print(f"Saved {len(self._records)} metadata rows -> {meta_path}")
                missing = sorted(k for k in CANONICAL_37_KEYS if self.saved_label_counts.get(k, 0) < 10)
                print(f"Key balance summary: {len(self.saved_label_counts)}/37 canonical keys captured; keys with <10 hits ({len(missing)}): {missing[:15]}")

    def record_silence_control(self, duration_s: float = 20.0) -> int:
        """Capture real empty-room 48 kHz stereo 250 ms slices with zero key presses."""
        n_slices = max(4, int(duration_s / SLICE_SEC))
        n_samples = int(n_slices * SLICE_SAMPLES)
        print(f"Recording {duration_s:.1f}s empty-room SILENCE_CONTROL (do not touch keyboard or desk)...")
        rec = sd.rec(n_samples, samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32")
        sd.wait()
        saved = 0
        for i in range(n_slices):
            seg = rec[i * SLICE_SAMPLES : (i + 1) * SLICE_SAMPLES]
            filtered = np.empty_like(seg)
            for ch in range(CHANNELS):
                filtered[:, ch] = signal.sosfilt(self.sos, seg[:, ch])
            ev_ns = time.perf_counter_ns()
            fname = f"silence_{self.session_id}_{self.user_id}_{ev_ns}_{i:03d}.npz"
            np.savez_compressed(
                self.out_dir / fname,
                audio=filtered.astype(np.float32),
                label="SILENCE",
                event_type="SILENCE_CONTROL",
                desk_tap_cmd="",
                session_id=self.session_id,
                user_id=self.user_id,
                timestamp_ns=ev_ns,
                tdoa_lag_samples=0.0,
            )
            saved += 1
        print(f"Saved {saved} real SILENCE_CONTROL slices -> {self.out_dir}")
        return saved

    def record_desk_taps(self, duration_s: float = 20.0) -> int:
        """Capture physical Sub-Brick 1D desk taps (Left / Right / Double / Triple)."""
        print(f"Recording {duration_s:.1f}s physical DESK_TAP calibration (tap left/right palm rests)...")
        rec = sd.rec(int(duration_s * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32")
        sd.wait()
        gate = Stage0EventGate(sample_rate=SAMPLE_RATE)
        step = int(0.100 * SAMPLE_RATE)
        tap_times: list[float] = []
        saved = 0
        i = PRE_PEAK_SAMPLES
        while i + (SLICE_SAMPLES - PRE_PEAK_SAMPLES) <= len(rec):
            burst = rec[i - int(0.02 * SAMPLE_RATE) : i + int(0.08 * SAMPLE_RATE)]
            res = gate.classify(burst)
            if res.event_type == AudioEventType.DESK_TAP:
                sl = rec[i - PRE_PEAK_SAMPLES : i + (SLICE_SAMPLES - PRE_PEAK_SAMPLES)]
                filtered = np.empty_like(sl)
                for ch in range(CHANNELS):
                    filtered[:, ch] = signal.sosfilt(self.sos, sl[:, ch])
                lag_samples, _ = gcc_phat_parabolic_lag(filtered[PRE_PEAK_SAMPLES - 1200 : PRE_PEAK_SAMPLES + 3600], SAMPLE_RATE)
                t_s = float(i) / float(SAMPLE_RATE)
                tap_times.append(t_s)
                zone = classify_desk_tap_zone(lag_samples, tap_times, t_s) or "TAP_CENTER"
                ev_ns = time.perf_counter_ns()
                fname = f"desk_tap_{self.session_id}_{self.user_id}_{zone}_{ev_ns}.npz"
                np.savez_compressed(
                    self.out_dir / fname,
                    audio=filtered.astype(np.float32),
                    label=zone,
                    event_type="DESK_TAP",
                    desk_tap_cmd=zone,
                    session_id=self.session_id,
                    user_id=self.user_id,
                    timestamp_ns=ev_ns,
                    tdoa_lag_samples=lag_samples,
                )
                saved += 1
                print(f"  [TAP {saved}] zone={zone} lag={lag_samples:+.2f} samples")
                i += int(0.25 * SAMPLE_RATE)
            else:
                i += step
        print(f"Saved {saved} real DESK_TAP slices -> {self.out_dir}")
        return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", default="session_1")
    parser.add_argument("--user-id", default="user_01")
    parser.add_argument("--out-dir", default="data/brick1_audio/slices")
    parser.add_argument("--silence-seconds", type=float, default=0.0, help="Record N seconds of real room SILENCE_CONTROL slices.")
    parser.add_argument("--desk-tap-seconds", type=float, default=0.0, help="Record N seconds of physical Sub-Brick 1D DESK_TAP slices.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        rec = StereoKeystrokeCollector(session_id="test_sess", user_id="test_u", out_dir="experiments/phase0_hardware/collector_self_test")
        t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
        # Keypress impulse at t=0.50s plus a stronger subsequent event at t=0.70s (200ms later)
        left_sig = 0.25 * np.exp(-((t - 0.5) ** 2) / (2 * 0.001 ** 2))
        left_sig += 0.40 * np.exp(-((t - 0.70) ** 2) / (2 * 0.001 ** 2))
        right_sig = np.roll(left_sig, 3)
        rec.ring_buffer = np.column_stack([left_sig, right_sig]).astype(np.float32)
        press_idx = int(0.50 * SAMPLE_RATE)
        rec.write_idx = int(0.735 * SAMPLE_RATE)
        out = rec.extract_250ms_slice(time.perf_counter_ns(), anchor_idx=press_idx)
        assert out is not None and out["audio"].shape == (SLICE_SAMPLES, 2)
        local_win = out["audio"][: PRE_PEAK_SAMPLES + 1440]
        peak_idx = int(np.argmax(np.sum(local_win ** 2, axis=1)))
        assert abs(peak_idx - PRE_PEAK_SAMPLES) <= 64, f"Misaligned peak at {peak_idx}"
        assert abs(out["tdoa_lag_samples"] - (-3.0)) < 0.5
        print(f"COLLECTOR_V2_SELF_TEST_PASS | shape={out['audio'].shape} | peak_idx={peak_idx} | lag={out['tdoa_lag_samples']:+.2f} samples ({out['tdoa_lag_us']:+.1f} us)")
    elif args.silence_seconds > 0:
        StereoKeystrokeCollector(session_id=args.session_id, user_id=args.user_id, out_dir=args.out_dir).record_silence_control(args.silence_seconds)
    elif args.desk_tap_seconds > 0:
        StereoKeystrokeCollector(session_id=args.session_id, user_id=args.user_id, out_dir=args.out_dir).record_desk_taps(args.desk_tap_seconds)
    else:
        StereoKeystrokeCollector(session_id=args.session_id, user_id=args.user_id, out_dir=args.out_dir).run()