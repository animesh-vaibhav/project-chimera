# Project CHIMERA — Initial Engineering Audit Report

**Report Date:** 2026-12-05  
**Phase:** Phase 0 (Initial Audit & Baseline)  
**Branch:** `feat/phase-0-foundation`  
**External Backup:** `C:\Users\KIIT\Desktop\chimera_backups\backup_20261205_225942\repo_snapshot` (`4,846` files, `2,252,455,936` bytes, SHA-256 `verified: true`)

## 1. Executive Summary
Project CHIMERA already has a healthy Python `3.12.10` `.venv` (`pip check` clean, `onnxruntime-directml 1.24.4`, `flygym 2.1.1`, `mujoco 3.16.0`, `mediapipe 1.2.3`, `laya 0.5.10`, `torch 2.15.0+cpu`, `snntorch 1.0.0`), typed v2.0 schemas/config/bus/eval contracts, Brick 1–6 adapters, and `16/16` passing unit tests. However, **zero trained `.onnx`/`.pt` models exist yet**, Process A <-> Process B socket IPC and the Mission Control UI are unimplemented, and forensics uncovered three concrete bugs/gaps that must be fixed immediately in Phase 0 and Phase 1:
1. `bricks/brick4_laya_router/router.py` inflates `top_k` / binary confidence `< 0.5` via complement class creation (`0.42 -> 0.58`, `0.45 -> 0.55`).
2. `bricks/brick1_acoustic_key_id/collector.py` sleeps `235 ms` before reading `self.write_idx`, snapping to `[curr_idx - 60ms, curr_idx]` instead of the keypress instant (`36/200` sampled v2 slices aligned at sample `1440`).
3. `data/shards/brick1_keystrokes/` mixes `338` legacy 300 ms `stroke_*` slices (37 non-canonical labels, missing session/user IDs) into `train` shards.

## 2. Verification Baseline Recorded Before Phase 0 Edits
- `.\.venv\Scripts\python.exe -m pip check` -> `No broken requirements found.` (exit `0`)
- `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> `Ran 16 tests in 3.506s`, `OK` (exit `0`)
- Hardware probe -> `Windows-11-10.0.26300-SP0`, `31.28 GB` RAM, `AMD Radeon (TM) 860M Graphics`, 48 kHz 2-ch stereo audio inputs detected, DSHOW webcam `(0, 640, 480)` detected.

## 3. Next Planned Milestone
Complete Phase 0 foundation modules (`core/kill_switch.py`, `core/fsm.py`, `core/onnx_runner.py`, `scripts/check_hardware.py`, `scripts/calibrate_room.py`), fix `router.py` confidence calculation, protect private `slices_session_*.parquet` files in `.gitignore`, verify all tests pass, and commit/push `feat/phase-0-foundation`.
