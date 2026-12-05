# Project CHIMERA — Git & GitHub Workflow

**Remote:** `origin` (`https://github.com/animesh-vaibhav/project-chimera.git`)  
**Protected Main Branch:** `main` (never merge unverified code; never force-push or rewrite history).

## Branching Convention
- `feat/phase-0-foundation` — Core schemas, bus, config, runtime, kill-switches, FSM, ONNX runner, permanent docs, and audit baseline.
- `feat/brick1-acoustic-key-id` — Brick 1 (+ Sub-Brick 1D) collector alignment fix, clean v2.0 shards, CNN/ECAPA-TDNN/Triplet models, NLP beam decoder, Privacy Shield.
- `feat/brick2-visual-lipreader` — Brick 2 FaceLandmarker live stream, V-VAD, gaze tracker, 1D-TCN / 3D-CNN, exploratory rPPG.
- `feat/brick3-audio-restorer` — Brick 3 16 kHz mono restorer, Multi-Res STFT + SI-SDR, Wiener/GTCRN/1D-UNet.
- `feat/brick4-system1-router` — Brick 4 calibrated Laya router, 3k-scenario dataset, ECE temperature scaling & selective abstention.
- `feat/brick5-connectome-snn` — Brick 5 FlyWire/MaleCNS sub-connectome, 3-factor dopamine plasticity, Maslov-Sneppen ablations.
- `feat/brick6-neuromechfly` — Brick 6 Process B FlyGym 2.1.1 main-thread runner, arena, CPG/VNC, Bio-Freeze, ascending feedback.
- `feat/phase-7-integration` — Process A <-> Process B localhost IPC, PnC Tiers 1–5, ML extensions, 15-min stress tests.
- `feat/phase-8-packaging` — FastAPI + WebSocket Mission Control UI (`127.0.0.1:8765`), 7 panels, 4 presets, `start_chimera.bat`/`.sh`.
- `feat/phase-9-presentation` — `generate_all_plots.py` (23 300-DPI figures), `README.md` final matrix, `demo_backup.jsonl` & interview script.

## Pre-Commit & Pre-Push Checklist
1. Run `.\.venv\Scripts\python.exe -m pip check` and `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
2. Inspect `git status` and `git diff --cached` to confirm **zero secrets**, **zero raw `.npz`/`.wav`/`.mp4` recordings**, and **zero untracked private `slices_session_*.parquet` files** are staged.
3. Commit using Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `exp:`, `chore:`).
4. Push only verified feature branches (`git push -u origin <branch>`).
5. Publish release tags (`v0.1-brick1-solo` ... `v1.0-chimera-portable`) only after phase acceptance tests pass and are reviewed.
