# Project CHIMERA — Master Project State & Progress Dashboard

**Last Updated:** 2026-12-06  
**Active Branch:** `feat/forensic-remediation`  
**Verified External Backup:** `C:\Users\KIIT\Desktop\chimera_backups\backup_20261205_225942\repo_snapshot` (`4,846` files, `2,252,455,936` bytes, `verified: true`)  
**Pre-Remediation Backup:** `_chimera_backups/pre_remediation_20261206_005305/repo_snapshot` (`5,117` files, `3,412,857,273` bytes, `verified: true`)  
**Current Test Suite Baseline:** `33/33` `unittest` checks pass (`RUN_FLYGYM_SMOKE=1`), `pip check` clean. See [`CHIMERA_FORENSIC_VERIFICATION_REPORT.md`](reports/CHIMERA_FORENSIC_VERIFICATION_REPORT.md) for strict empirical readiness breakdown (note: Windows sandbox blocks `asyncio` `socketpair()` and `127.0.0.1` UDP/TCP loopback, so IPC/ASGI tests run outside sandbox or in normal local PowerShell).

> **Accounting Rule:** Progress percentages are computed strictly from **verified acceptance criteria** in [`docs/REQUIREMENTS_TRACEABILITY.csv`](REQUIREMENTS_TRACEABILITY.csv) and [`docs/reports/CHIMERA_FORENSIC_VERIFICATION_REPORT.md`](reports/CHIMERA_FORENSIC_VERIFICATION_REPORT.md), distinguishing code/mock tests from real datasets, real hardware, and cloud training.

## Phase Progress Summary (Forensically Recalibrated + Remediated)

| Phase | Scope | Total Reqs | Implemented | Executed | Passed (Honest) | Failed / Buggy | Blocked (Data/Cloud) | Remaining | Verified % | Integration Status | Est. Remaining Effort |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Phase 0** | Foundation, Hardware Prep, Contracts & Backup | 12 | 12 | 12 | 11 | 0 | 0 | 1 | 91.7% | Schemas/bus/kill_switch/fsm/backup verified; ONNX parity untested locally (`onnx` absent) | ~0.5 day |
| **Phase 1** | Brick 1 (+1D) Acoustic Key ID, Typist ID, NLP, Desk-Tap | 14 | 13 | 10 | 7 | 0 | 3 | 7 | 50.0% | Real-data Brick 1 waveform/Mel + 3,998-slice alignment audit plots generated; `1,195/3,998` v2 slices aligned at `1440`; CoAtNet/Triplet/KAD/ONNX pending | ~3 days + cloud GPU |
| **Phase 2** | Brick 2 Visual Lip-Reading, Gaze & Exploratory rPPG | 9 | 8 | 6 | 5 | 0 | 3 | 4 | 55.6% | `process_bgr_frame` + `FaceLandmarker` verified; GRID/LRW, UBFC-rPPG, consistent live cam & ONNX pending | ~2 days + cloud GPU |
| **Phase 3** | Brick 3 Degraded Audio Restoration (`16 kHz` mono) | 7 | 6 | 5 | 4 | 0 | 2 | 3 | 57.1% | Composite loss & synth UNet verified; VoiceBank/DNS, real hardware & ONNX pending | ~2 days + cloud GPU |
| **Phase 4** | Brick 4 Calibrated Laya System 1 Router | 9 | 8 | 8 | 6 | 0 | 1 | 3 | 66.7% | `KI-09` fixed (`"typed-decisions"` verified); offline HF Laya weights & full prompt eval pending | ~1 day + HF download |
| **Phase 5** | Brick 5 *Drosophila* Connectome SNN | 7 | 7 | 6 | 5 | 0 | 2 | 2 | 71.4% | `KI-11` fixed (`LiveSubConnectomeSNN` wired to `connectome_loader`); FlyWire v783/MaleCNS absent locally | ~1 day + FlyWire |
| **Phase 6** | Brick 6 NeuroMechFly / FlyGym 2.1.1 Dual-Process | 7 | 7 | 6 | 6 | 0 | 0 | 1 | 85.7% | `KI-10` fixed: MuJoCo neutral tripod gait (`final_x_mm=0.4960`), `Bio-Freeze` `Kp=400`, `udp_freeze=5.20ms`; full 5 plots remain | ~0.5 day |
| **Phase 7** | PnC Tiers 1–5 & Kill-Switch Cross-Sensor Recovery | 8 | 7 | 7 | 6 | 0 | 0 | 2 | 75.0% | Mock/UDP PnC verified; live-sensor threads & 15-min live soak pending | ~1.5 days |
| **Phase 8** | Mission Control UI (`127.0.0.1:8765`) & Launchers | 6 | 6 | 5 | 3 | 0 | 0 | 3 | 50.0% | ASGI HTTP (`GET /`, `/api/health`, storyboard) + WS `/ws/telemetry` protocol verified; `start_chimera.bat` & live cam/audio feeds pending | ~0.5 day |
| **Phase 9** | Publication Plots, Playbook & Live Demo | 5 | 5 | 5 | 3 | 0 | 0 | 2 | 60.0% | `16` PNG/SVG baseline + real Brick 1 audit figures (`8` charts); remaining ~33 syllabus plots & live demo pending | ~1–2 days |
| **TOTAL** | **Full CHIMERA Syllabus (Phases 0–9)** | **84** | **79** | **70** | **56** | **0** | **11** | **28** | **66.7%** | **4 critical/high code bugs fixed & verified (`33/33` tests); external data + cloud training + live wiring remain** | **~12–16 days** |

## Readiness Dimension Breakdown

| Dimension | Current Verified State |
|---|---|
| **Code Completion** | `79 / 84` (`94.0%`) modules/adapters exist on disk and pass offline/synthetic contracts. |
| **Test Completion** | `33/33` stdlib `unittest` checks pass (includes ASGI HTTP/WS, Laya valid key check, 400-step MuJoCo locomotion smoke, real Brick 1 audit). |
| **Model Training Completion** | **`~5%`** — 1 local 3-epoch Brick 1 baseline (`12.5%` acc); Bricks 2–4 trained on synthetic data only; notebooks `00..05` upgraded cleanly (`[None]`, awaiting GPU run); `0` `.onnx` exports. |
| **Model Evaluation Completion** | `16` PNG/SVG figures generated (`8` charts, including real-data Brick 1 waveform/Mel + 3,998-file alignment audit); ~33 syllabus diagnostic plots `PENDING`. |
| **Hardware Verification** | 48 kHz stereo mic live capture (`peak=0.225`) & DirectML provider verified; webcam intermittent (`opened=False` in last probe). |
| **Full-System Integration** | **`~42%`** — Process A <-> Process B UDP IPC, MuJoCo tripod gait (`0.496 mm` / 20 steps), `Bio-Freeze` (`5.20 ms`), and FastAPI/WS server verified; live mic/cam threads not yet closed around runtime. |
| **Demonstration Readiness** | **Replay / Storyboard + MuJoCo Physics Prototype** (live sensor & cloud-trained `.onnx` demo awaits HF Laya weights, external corpora, and GPU runs). |
