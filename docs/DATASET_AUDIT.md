# Project CHIMERA — Brick 1 Dataset Forensics & Quality Report

**Audit Date:** 2026-12-05  
**Scope:** Live filesystem inspection of `data/brick1_audio/` and `data/shards/brick1_keystrokes/` (zero files modified or deleted).

## 1. Live Filesystem Inventory

| Directory / File Group | Count | Total Size | Format / Array Spec |
|---|---:|---:|---|
| `data/brick1_audio/slices/*.npz` | **4,336** | `399,682,687` B | `3,998` v2.0 `keystroke_session_*` `(12000, 2)` `float32` (`250 ms @ 48 kHz`) + `338` legacy `stroke_*` `(14400, 2)` `float32` (`300 ms @ 48 kHz`) |
| `data/brick1_audio/cached/*.npz` | **252** | `77,807,212` B | Legacy pilot features: `stft=(2,513,57)`, `mel=(2,128,57)`, `cqt=(2,128,57)` |
| `data/brick1_audio/metadata/*.parquet` | **7** | `194,049` B | `keystrokes_meta.parquet` (`252` rows, `72` unique `key`) + 6 `slices_session_{1,2,3}_user_{01,02}.parquet` (`3,347` rows total) |
| `data/shards/brick1_keystrokes/*.npz` | **9** | `1,254,893,785` B | `4` train (`1,996` rows), `2` val (`1,033` rows), `3` test (`1,307` rows) = `4,336` rows; `x=(N, 3, 513, 47)` `float32` |

## 2. Data Quality & Integrity Measurements (`slices/*.npz`)

- **File Integrity:** `4,336` valid `.npz` archives, `0` corrupted files, `0` `NaN`/`Inf` arrays.
- **Clipping & Dynamic Range:** `0` slices with peak `>= 0.995`; `383` slices with peak `< 0.02` (weak amplitude, flagged for SNR review).
- **Duplicate Waveforms:** `4` exact duplicate audio byte-hashes detected via SHA-256.
- **Label Coverage (`74` unique labels across `slices/*.npz`):**
  - **Target Canonical Classes (`37`):** All 37 canonical keys (`a–z`, `0–9`, `space`) are present (`min = 35`, `max = 487`, `missing = 0`).
  - **Non-Canonical / Special / Unsupported Keys (`37` labels from legacy `stroke_*`):** `Key.space` (`30`), `<255>` (`7`), punctuation (`-`, `,`, `.`, `/`, `=`, `[`, `]`, `\`, `` ` ``, `'`, `;`), modifiers/controls (`Key.shift`, `Key.shift_r`, `Key.ctrl_l`, `Key.alt_l`, `Key.cmd`, `Key.caps_lock`, `Key.tab`, `Key.enter`, `Key.backspace`, `Key.delete`, `Key.insert`, `Key.home`, `Key.end`, `Key.page_up`, `Key.page_down`, `Key.f2`, arrows, media keys).
- **Session & User Breakdown (`3,998` v2.0 files + `338` legacy):**
  - `session_1`: `1,658` (`user_01`: `1,151` [only `500` in parquet — `651` extra un-parqueted], `user_02`: `507`)
  - `session_2`: `1,033` (`user_01`: `528`, `user_02`: `505`)
  - `session_3`: `1,307` (`user_01`: `793`, `user_02`: `514`)
  - `<MISSING>` metadata inside `.npz`: `338` legacy `stroke_*` files (no `session_id`, `user_id`, or `event_type`).

## 3. Critical Forensic Findings

1. **Audio/Key Timestamp Alignment Bug in Historical `slices/` (ALL `3,998` v2.0 Files Audited):**
   - Pre-fix `_worker_loop()` slept `235 ms` after `_on_press()` and `extract_250ms_slice()` searched `[curr_idx - 60ms, curr_idx]` without snapping to `write_idx` at `_on_press()`.
   - **Full-corpus measurement (`3,998` v2.0 slices):** Peak sample index percentiles `[0, 10, 25, 50, 75, 90, 100]` = `[0.0, 926.0, 1440.0, 3639.0, 7335.75, 9995.3, 11997.0]`. Only **`1,195 / 3,998` (`29.9%`)** peak near `1440 ± 200` samples (`[1240, 1640]`).
   - **IPI Root Cause:** Per-session-user median IPIs are `198.7–251.2 ms` (`session_1_user_01: 208.4 ms`, `user_02: 229.0 ms`, `session_2_user_01: 251.2 ms`, `user_02: 229.8 ms`, `session_3_user_01: 198.7 ms`, `user_02: 237.4 ms`), causing the `235 ms` sleep to snap onto the *subsequent* keypress or key-up transient in `70.1%` of slices.
   - **SNR & Post-HPF Amplitude:** Median SNR = `18.28 dB` (`5th pct = 7.72 dB`, `95th pct = 32.05 dB`); `233` slices have post-HPF `peak_amp < 0.02`. (`collector.py` was repaired for future recordings.)
2. **Legacy Contamination in `data/shards/brick1_keystrokes/`:**
   - `pack_shards.py` defaulted `<MISSING>` `session_id` to `"session_1"` (`train`) and `<MISSING>` `user_id` to `"user_01"`, mixing `338` legacy 300 ms `stroke_*` slices (including non-canonical labels) into `brick1_train_shard_000..003.npz`.

## 4. Task Suitability Assessment (Part D)

| Task | Suitable? | Justification & Required Action |
|---|---|---|
| **A. Acoustic Keystroke Classification (37 classes)** | **Yes (with clean re-sharding)** | Use only the `3,998` v2.0 canonical `keystroke_session_*` slices in a new `data/shards/brick1_keystrokes_v2_clean/` split strictly by `session_id` (`session_1`=train, `session_2`=val, `session_3`=test), deduplicating the 4 exact duplicates. Note delayed-peak variance in existing slices when interpreting baseline accuracy. |
| **B. Continuous Natural Typing** | **No** | Dataset contains isolated 250 ms triggered slices, not continuous unsegmented typing audio. |
| **C. Typist Identification** | **Preliminary Only** | Only 2 users (`user_01`, `user_02`), `silence_control_verified: false`, and no 3–5 impostors; requires interleaved same-sitting multi-user capture + silence control before security claims. |
| **D. Keystroke Timing Biometrics (Dwell/Flight)** | **No** | Parquet metadata records `timestamp_ns` for press events only; no key-up / dwell durations are stored. |
