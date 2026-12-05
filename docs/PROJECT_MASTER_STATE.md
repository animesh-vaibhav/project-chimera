# Project CHIMERA — Master Project State & Progress Dashboard

**Last Updated:** 2026-12-05  
**Active Branch:** `feat/phase-0-foundation`  
**Verified External Backup:** `C:\Users\KIIT\Desktop\chimera_backups\backup_20261205_225942\repo_snapshot` (`4,846` files, `2,252,455,936` bytes, `verified: true`)  
**Current Test Suite Baseline:** `19/19` unit/contract tests passing (`unittest discover -s tests -v`), `pip check` clean.

> **Accounting Rule:** Progress percentages are computed strictly from **verified acceptance criteria** in [`docs/REQUIREMENTS_TRACEABILITY.csv`](REQUIREMENTS_TRACEABILITY.csv), never from files created or lines of code written. States distinguish: `NOT_STARTED`, `IMPLEMENTED`, `EXECUTED`, `TESTED`, `VERIFIED`, `BENCHMARKED`, `TRAINED`, `INTEGRATED`, `DEMONSTRATION_READY`.

## Phase Progress Summary

| Phase | Scope | Total Reqs | Implemented | Tested | Passing | Failing | Blocked | Not Started | Verified % | Integration Status | Est. Remaining Effort |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Phase 0** | Foundation, Hardware Prep, Contracts & Backup | 12 | 12 | 12 | 12 | 0 | 0 | 0 | 100.0% | Core schemas/bus/config/kill_switch/fsm/onnx_runner/hardware check verified | Done (ready for commit) |
| **Phase 1** | Brick 1 (+1D) Acoustic Key ID, Typist ID, NLP, Desk-Tap | 14 | 5 | 4 | 4 | 2 | 0 | 7 | 28.6% | `collector.py` alignment & `pack_shards.py` v2 clean build need fixes; models/training pending | ~2–3 days + cloud GPU |
| **Phase 2** | Brick 2 Visual Lip-Reading, Gaze & Exploratory rPPG | 9 | 3 | 2 | 2 | 0 | 0 | 6 | 22.2% | Adapter & model shapes verified; live webcam/V-VAD/gaze/training pending | ~2–3 days + cloud GPU |
| **Phase 3** | Brick 3 Degraded Audio Restoration (`16 kHz` mono) | 7 | 3 | 2 | 2 | 0 | 0 | 4 | 28.6% | Derived stream/sim/U-Net shapes verified; Multi-Res STFT, GTCRN, training pending | ~2 days + cloud GPU |
| **Phase 4** | Brick 4 Calibrated Laya System 1 Router | 9 | 3 | 2 | 2 | 0 | 0 | 6 | 22.2% | Rule fallback & confidence scaling fixed/verified; 3k scenario gen & ECE calibration pending | ~1.5 days + cloud GPU |
| **Phase 5** | Brick 5 *Drosophila* Connectome SNN | 7 | 2 | 2 | 2 | 0 | 0 | 5 | 28.6% | Random COO sub-connectome latency verified; FlyWire loader, dopamine, ablations pending | ~2 days |
| **Phase 6** | Brick 6 NeuroMechFly / FlyGym 2.1.1 Dual-Process | 7 | 3 | 2 | 2 | 0 | 0 | 4 | 28.6% | `FlatGroundWorld` + `Simulation(world=...)` & `BrainToVNCMapper` verified; Process B IPC runner/arena pending | ~2 days |
| **Phase 7** | PnC Tiers 1–5 & Kill-Switch Cross-Sensor Recovery | 8 | 2 | 2 | 2 | 0 | 0 | 6 | 25.0% | Mock vertical slice verified (6 scenarios); Process A/B UDP IPC, extensions & 15-min stress test pending | ~2 days |
| **Phase 8** | Mission Control UI (`127.0.0.1:8765`) & Launchers | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 0.0% | FastAPI server, 7 panels, 4 presets, `start_chimera.bat`/`.sh` not started | ~2 days |
| **Phase 9** | 23 Publication Plots, Playbook & Live Demo | 5 | 1 | 1 | 1 | 0 | 0 | 4 | 20.0% | `eval_suite.py` self-test verified; `generate_all_plots.py` & demo replay pending | ~1.5 days |
| **TOTAL** | **Full CHIMERA Syllabus (Phases 0–9)** | **84** | **34** | **29** | **29** | **2** | **0** | **48** | **34.5%** | **Phase 0 foundation verified; Brick 1–6 training & dual-process integration next** | **~16–18 days** |

## Readiness Dimension Breakdown

| Dimension | Current Verified State |
|---|---|
| **Code Completion** | Core schemas/bus/config/runtime/eval_suite + Brick 1–6 adapters exist (`~37%` of modules). |
| **Test Completion** | `19` stdlib `unittest` checks pass; opt-in FlyGym world init smoke test passes. |
| **Model Training Completion** | **0%** — zero trained `.pt` or `.onnx` weights exist yet (only `checkpoints/dry_run_ckp.pt`). |
| **Model Evaluation Completion** | **0%** on real datasets (`eval_suite.py` verified on synthetic self-test only). |
| **Hardware Verification** | **Partial** — 48 kHz stereo mic array, 640x480 webcam, DirectML ORT providers, and FlyGym 2.1.1 world init verified; live desk-tap hard negatives & live webcam `LIVE_STREAM` loop pending. |
| **Full-System Integration** | **Mock-first vertical slice only** (`core/vertical_slice.py`); Process A <-> Process B localhost socket IPC pending. |
| **Demonstration Readiness** | **Not ready** (requires Mission Control UI, Process B stepping runner, trained/calibrated weights, and `demo_backup.jsonl` replay). |
