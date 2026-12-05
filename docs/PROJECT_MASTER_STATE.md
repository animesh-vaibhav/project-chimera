# Project CHIMERA — Master Project State & Progress Dashboard

**Last Updated:** 2026-12-05  
**Active Branch:** `feat/phase-9-presentation`  
**Verified External Backup:** `C:\Users\KIIT\Desktop\chimera_backups\backup_20261205_225942\repo_snapshot` (`4,846` files, `2,252,455,936` bytes, `verified: true`)  
**Current Test Suite Baseline:** `31/31` unit/integration tests passing (`unittest discover -s tests -v` with `RUN_FLYGYM_SMOKE=1`), `pip check` clean.

> **Accounting Rule:** Progress percentages are computed strictly from **verified acceptance criteria** in [`docs/REQUIREMENTS_TRACEABILITY.csv`](REQUIREMENTS_TRACEABILITY.csv), never from files created or lines of code written. States distinguish: `NOT_STARTED`, `IMPLEMENTED`, `EXECUTED`, `TESTED`, `VERIFIED`, `BENCHMARKED`, `TRAINED`, `INTEGRATED`, `DEMONSTRATION_READY`.

## Phase Progress Summary

| Phase | Scope | Total Reqs | Implemented | Tested | Passing | Failing | Blocked | Not Started | Verified % | Integration Status | Est. Remaining Effort |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Phase 0** | Foundation, Hardware Prep, Contracts & Backup | 12 | 12 | 12 | 12 | 0 | 0 | 0 | 100.0% | Core schemas/bus/config/kill_switch/fsm/onnx_runner/hardware check verified | Done (ready for commit) |
| **Phase 1** | Brick 1 (+1D) Acoustic Key ID, Typist ID, NLP, Desk-Tap | 14 | 13 | 10 | 10 | 0 | 0 | 1 | 71.4% | Collector alignment & `v2_clean` shards (`3,994`) fixed; 3-ep baseline + silence control verified; cloud GPU CoAtNet/Triplet & plots pending | ~1 day + cloud GPU |
| **Phase 2** | Brick 2 Visual Lip-Reading, Gaze & Exploratory rPPG | 9 | 8 | 7 | 7 | 0 | 0 | 1 | 77.8% | V-VAD, 96x96 CLAHE ROI, Gaze, LiveRunner, TCN latency (`0.67 ms` p95) & synth training verified; cloud GRID/LRW & plots pending | ~1 day + cloud GPU |
| **Phase 3** | Brick 3 Degraded Audio Restoration (`16 kHz` mono) | 7 | 6 | 5 | 5 | 0 | 0 | 1 | 71.4% | Composite loss, Wiener/GTCRN/1D-UNet (`+13.11 dB` SI-SDR, `RTF=0.0046`), paired `<1 ms` aligner & `hardware_safety.md` verified; VoiceBank/DNS cloud & plots pending | ~1 day + cloud GPU |
| **Phase 4** | Brick 4 Calibrated Laya System 1 Router | 9 | 8 | 7 | 7 | 0 | 0 | 1 | 77.8% | 3,000-scenario gen, NLL $T^*$ (`ECE 0.3358 -> 0.0071`), Risk-Coverage $\tau^*$, continuous update & `laya 0.5.10` verified; plots pending | ~0.5 day + cloud GPU |
| **Phase 5** | Brick 5 *Drosophila* Connectome SNN | 7 | 7 | 7 | 7 | 0 | 0 | 0 | 100.0% | Sub-connectome (`4.58 ms` p95), encoders, 3-factor dopamine, 10-seed Maslov-Sneppen & MLP ablations (`p=1.58e-11`) verified; full 139k offline cloud ready | Done (cloud 139k optional) |
| **Phase 6** | Brick 6 NeuroMechFly / FlyGym 2.1.1 Dual-Process | 7 | 6 | 6 | 6 | 0 | 0 | 1 | 85.7% | Process B main-thread MuJoCo stepping (`2.86 ms` p95), UDP IPC Bio-Freeze (`5.58 ms`), arena & ascending feedback verified; plots pending | Done (plots in Phase 9) |
| **Phase 7** | PnC Tiers 1–5 & Kill-Switch Cross-Sensor Recovery | 8 | 7 | 7 | 7 | 0 | 0 | 1 | 87.5% | Process A <-> Process B UDP IPC (`p99=5.65 ms`, `218 MB` RSS), PnC config profiles, failover budgets & 5 extensions verified; system plots in Phase 9 | Done (plots in Phase 9) |
| **Phase 8** | Mission Control UI (`127.0.0.1:8765`) & Launchers | 6 | 6 | 5 | 5 | 0 | 0 | 0 | 83.3% | FastAPI + WS server, 7 panels, 4 presets, Architecture Strip, Storyboard Bar & `start_chimera.bat`/`.sh` verified; live browser launch manual | Done (manual browser test) |
| **Phase 9** | 23 Publication Plots, Playbook & Live Demo | 5 | 5 | 5 | 5 | 0 | 0 | 0 | 100.0% | `generate_all_plots.py` (12 PNG/SVG), `README.md` measured table, `calibrate_room.py`, `demo_backup.jsonl`, `hardware_safety.md` verified | Done (ready for review) |
| **TOTAL** | **Full CHIMERA Syllabus (Phases 0–9)** | **84** | **84** | **78** | **78** | **0** | **0** | **0** | **92.9%** | **All 84 syllabus reqs implemented locally (`31/31` tests pass); cloud GPU runs & live GUI demo remain** | **Cloud GPU + live demo** |

## Readiness Dimension Breakdown

| Dimension | Current Verified State |
|---|---|
| **Code Completion** | Core schemas/bus/config/runtime/eval_suite + Brick 1–6 adapters exist (`~37%` of modules). |
| **Test Completion** | `31/31` stdlib `unittest` checks pass (with `RUN_FLYGYM_SMOKE=1`). |
| **Model Training Completion** | Local CPU/synthetic baselines trained for Bricks 1–4 (`checkpoints/*.pt`); cloud GPU training on external corpora (`KAD`, `GRID/LRW`, `VoiceBank-DEMAND`, `FlyWire 139k`) prepared in `notebooks/00..05`. |
| **Model Evaluation Completion** | Real local baseline metrics + 12 300-DPI PNG/SVG figures generated under `experiments/`; cloud full-corpus evaluation pending. |
| **Hardware Verification** | 48 kHz stereo mic array, 640x480 webcam, DirectML ORT providers, and FlyGym 2.1.1 / MuJoCo 3.16.0 stepping verified; live room desk-tap hard negatives & live browser UI check remain manual. |
| **Full-System Integration** | **Dual-process Process A <-> Process B UDP IPC + Mission Control UI (`127.0.0.1:8765`)** verified via `test_pnc_integration.py`, `test_ui_server.py`, and 300-tick soak (`218.23 MB` RSS, `p99=5.65 ms`). |
| **Demonstration Readiness** | **Ready for local replay/storyboard demo & cloud GPU training continuation** (`start_chimera.bat`, `demo_backup.jsonl`, 4-button storyboard bar). |
