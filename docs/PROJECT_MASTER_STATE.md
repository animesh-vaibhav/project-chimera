# Project CHIMERA — Master Project State & Progress Dashboard

**Last Updated:** 2026-12-06  
**Active Branch:** `feat/forensic-remediation`  
**Verified External Backup:** `C:\Users\KIIT\Desktop\chimera_backups\backup_20261205_225942\repo_snapshot` (`4,846` files, `2,252,455,936` bytes, `verified: true`)  
**Pre-Remediation Backup:** `_chimera_backups/pre_remediation_20261206_005305/repo_snapshot` (`5,117` files, `3,412,857,273` bytes, `verified: true`)  
**Current Verification Baseline:** `pip check` clean; full `unittest` suite (`RUN_FLYGYM_SMOKE=1`), live `uvicorn` HTTP+WS server probe, live Laya `"typed-decisions"` HF inference, FlyWire v783 2,400n SNN ablation (`p=8.78e-10`), `GRID s1` FaceLandmarker (`75/75` frames), and `GRID + DEMAND` real-noise sweep verified cleanly.

> **Accounting Rule:** Progress percentages are computed strictly from **verified acceptance criteria** in [`docs/REQUIREMENTS_TRACEABILITY.csv`](REQUIREMENTS_TRACEABILITY.csv) and [`docs/reports/CHIMERA_FORENSIC_VERIFICATION_REPORT.md`](reports/CHIMERA_FORENSIC_VERIFICATION_REPORT.md), distinguishing code/mock tests from real datasets, real hardware, and cloud training.

## Phase Progress Summary (After External Asset Acquisition & Real-Data Verification)

| Phase | Scope | Total Reqs | Implemented | Executed | Passed (Honest) | Failed / Buggy | Blocked (Data/Cloud) | Remaining | Verified % | Integration Status | Est. Remaining Effort |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Phase 0** | Foundation, Hardware Prep, Contracts & Backup | 12 | 12 | 12 | 11 | 0 | 0 | 1 | 91.7% | Schemas/bus/kill_switch/fsm/backup/hw-probe verified; ONNX parity awaits cloud `.onnx` | ~0.5 day |
| **Phase 1** | Brick 1 (+1D) Acoustic Key ID, Typist ID, NLP, Desk-Tap | 14 | 14 | 12 | 9 | 0 | 2 | 5 | 64.3% | `KAD 1.0` + `CMU DSL` downloaded/audited; `v2_aligned` (`1,166` slices) + non-destructive `upgrade_brick1_shards.py` ready; awaits manual `session_4..6` + cloud GPU | ~2 days + manual + cloud |
| **Phase 2** | Brick 2 Visual Lip-Reading, Gaze & Exploratory rPPG | 9 | 8 | 7 | 6 | 0 | 2 | 3 | 66.7% | Real `GRID s1` (`75/75` frames `FaceLandmarker` + `96x96` CLAHE ROI) verified; `LRW`/`UBFC` gated; cloud GPU TCN/ONNX pending | ~1.5 days + cloud GPU |
| **Phase 3** | Brick 3 Degraded Audio Restoration (`16 kHz` mono) | 7 | 7 | 6 | 5 | 0 | 1 | 2 | 71.4% | Real `GRID s1 + DEMAND OOFFICE_16k` SI-SDR sweep (`-5..+10 dB`) verified; full VoiceBank/DNS cloud GPU training pending | ~1.5 days + cloud GPU |
| **Phase 4** | Brick 4 Calibrated Laya System 1 Router | 9 | 9 | 9 | 7 | 0 | 0 | 2 | 77.8% | Live HF `laya` `"typed-decisions"` weights downloaded & executed (`laya_load_error: null`); cloud multi-epoch fine-tuning pending | ~0.5 day + cloud GPU |
| **Phase 5** | Brick 5 *Drosophila* Connectome SNN | 7 | 7 | 7 | 7 | 0 | 0 | 0 | 100.0% | **Real `FlyWire v783` (`2,400`n / `20,431` bio edges) wired (`step_p95=7.32 ms`, `Wilcoxon p=8.78e-10` vs null)** | Cloud 139k run optional |
| **Phase 6** | Brick 6 NeuroMechFly / FlyGym 2.1.1 Dual-Process | 7 | 7 | 7 | 7 | 0 | 0 | 0 | 100.0% | **MuJoCo neutral tripod gait (`final_x_mm=0.4960`), `Bio-Freeze` `Kp=400`, `udp_freeze=5.20 ms`, trajectory & gait plots verified** | Complete |
| **Phase 7** | PnC Tiers 1–5 & Kill-Switch Cross-Sensor Recovery | 8 | 7 | 7 | 6 | 0 | 0 | 2 | 75.0% | Dual-process UDP PnC verified; live cam/mic sensor threads & 15-min soak pending | ~1 day |
| **Phase 8** | Mission Control UI (`127.0.0.1:8765`) & Launchers | 6 | 6 | 5 | 4 | 0 | 0 | 2 | 66.7% | **Live `uvicorn` TCP HTTP (`200`) + `websockets` (`BIO_FREEZE`) verified**; `start_chimera.bat` interactive GUI & live cam feed pending | ~0.5 day |
| **Phase 9** | Publication Plots, Playbook & Live Demo | 5 | 5 | 5 | 4 | 0 | 0 | 1 | 80.0% | **`28` 300-DPI PNG/SVG figures (`14` charts)** verified from real/bench data; full 5-min live demo after cloud training pending | ~1 day |
| **TOTAL** | **Full CHIMERA Syllabus (Phases 0–9)** | **84** | **82** | **77** | **66** | **0** | **5** | **18** | **78.6%** | **6 open external assets downloaded & wired (`FlyWire`, `Laya`, `GRID s1`, `DEMAND`, `KAD`, `CMU`); manual Brick 1 `session_4..6` & cloud `.onnx` training remain** | **~8–10 days + cloud** |

## Readiness Dimension Breakdown

| Dimension | Current Verified State |
|---|---|
| **Code Completion** | `82 / 84` (`97.6%`) modules, external data loaders, and non-destructive upgrade pipelines exist cleanly. |
| **Test & Hardware Verification** | Full `unittest` suite (`RUN_FLYGYM_SMOKE=1`), live `uvicorn` HTTP+WS probe, 48 kHz stereo mic (`5` input endpoints), DirectML provider verified; webcam returned `[0, 0]` (`ok: false`). |
| **External Data Acquisition** | **Downloaded & SHA-256 verified:** `KAD 1.0`, `CMU DSL`, `DEMAND OOFFICE 16k+48k`, `GRID s1` (video/audio/align), `FlyWire v783` (`139k`n/`15M`e), `Laya typed-decisions`, `FaceLandmarker.task`, `FlyGym`. **Manual/Gated/Cloud:** Brick 1 `session_4..6` human typing, `LRW`, `UBFC-rPPG`, `VoiceBank` (`16 GB`). |
| **Model Training & ONNX Export** | Local baselines only (`Brick 1 v2_clean` `12.5%`, `v2_aligned` `6.2%`, `Brick 3` synth UNet); **`0` `.onnx` exports** until `notebooks/00..05` execute on cloud GPUs. |
| **Publication Figures** | **`28` PNG/SVG files (`14` charts)** generated cleanly under `experiments/`. |
