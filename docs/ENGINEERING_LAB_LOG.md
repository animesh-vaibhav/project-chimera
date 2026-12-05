# Project CHIMERA — Engineering Lab Log

## Entry #001 | 2026-12-02 | Phase 0.1 Environment Provisioning & DirectML Fix
- Created Windows 11 isolated `.venv` (Python 3.12.10 64-bit) with full verified stack (`torch 2.15.0`, `snntorch 1.0.0`, `mediapipe 1.2.3` + `face_landmarker.task`, `laya 0.5.10`, `flygym 2.1.1`, `mujoco 3.16.0`).
- Resolved `onnxruntime` / `onnxruntime-gpu` collision by pinning exclusively `onnxruntime-directml==1.24.4` (`['DmlExecutionProvider', 'CPUExecutionProvider']`). Status: PASS.

## Entry #002 | 2026-12-03 | Phase 0.1 Audio Unfiltering
- Verified HP Next Gen AI PC app exposes no audio DSP toggles; disabled Windows Audio Enhancements in `mmsys.cpl` and set `2ch 24-bit 48000 Hz (Studio Quality)`. Status: PASS.

## Entry #003 | 2026-12-05 | Stereo Gain Calibration & Desk-Tap TDOA Physics Proof
- Lowered mic gain to eliminate `1.0000` clipping; verified `Peak: 0.3465 | Clipped: 0 | Crest: 15.4`.
- Measured repeatable symmetric stereo GCC-PHAT lag across 100 ms peak-snapped bursts: Left tap = `-3 samples (-62.5 us)`, Right tap = `+3 samples (+62.5 us)`.
- Finding: Broadband ILD remained flat (`-0.20 dB` static capsule offset); locked Sub-Brick 1D to parabolic sub-sample GCC-PHAT TDOA and Brick 1A 3rd tensor channel to IPD (`ADR-011`, `ADR-012`). Status: PASS.

## Entry #004 | 2026-12-05 | Phase 0.2–0.3 Consolidation, Forensic Audit & SOTA Eval Suite
- Verified `requirements_local_py312.txt` freeze; relocated loose root scripts into `bricks/brick1_acoustic_key_id/` and `scripts/`; removed corrupted `collect_balanced.py` and redundant `reqs.txt`; enforced Git LFS on `.task` and `.parquet`.
- Fixed fatal YAML syntax error on last line of `chimera_config.yaml` and froze v2.0 contract (`48 kHz`, `250 ms`, 3-ch stereo `[L, R, IPD]`, Sub-Brick 1D, 156-dim blendshapes, 6-channel Laya router).
- Upgraded `core/eval_suite.py` to full Train/Val/Test SOTA metrics, Biometrics, Wilcoxon/McNemar significance, and 300-DPI PNG/SVG plotters (`--self-test` PASS).
- Audited `306e5045` Brick 1 pilot dataset (`252 slices / 72 unnormalized classes`, `300 ms` slices, 2-ch unlogged STFT, missing `session_id`) -> scheduled for Phase 1.1–1.2 remediation next.
## Entry #005 | 2026-12-05 | Phase 0 Self-Test Proof & Phase 1 Branch Cut
- Verified `python -m core.eval_suite --self-test` PASS (`Test F1: 0.8765`, `GenGap: 0.0600`, `EER: 0.0000`, `p_mcnemar: 3.21e-31`); all 7 JSON/PNG/SVG artifacts committed on `main`.
- Pruned 7 empty legacy short-name directories in `experiments/` to enforce canonical v2.0 paths.
- Cut feature branch `feat/brick1-acoustic-key-id` for Phase 1.1-1.2 remediation.
## Entry #006 | 2026-12-05 | Phase 1.0-1.2 Core Bus Alignment, Desk-Tap & 3-Ch Stereo Pipeline
- Upgraded `core/schemas.py` (`HardwareStatus`, `AudioEventType`, `TypistBiometricPacket`, `RouterPacket`) and `core/bus.py` (`RLock`, bounded ring buffer, per-brick status map).
- Authored `ADR-011` and `ADR-012`; implemented `desk_tap.py` (parabolic GCC-PHAT TDOA + virtual surface buttons), upgraded `collector.py` to 250 ms (`30 ms` pre-peak / `220 ms` post-peak) 48 kHz stereo with canonical 37 keys and session metadata, upgraded `features.py` to 3-ch `[L, R, cos(IPD)]` (`STFT=(3,513,47)`, `LogMel=(3,128,47)`, `CQT=(3,84,47)`), and added `pack_shards.py` for session-split `.npz` sharding (`SHARDER_V2_SELF_TEST_PASS`).

## Entry #007 | 2026-12-05 | Agent Pack Audit, Verified Backup, Typed Contracts & Mock-First Vertical Slice
- Audited repository against `docs/agent_context/CHIMERA_Agent_Pack_20261205_221917/` (4,818 non-`.venv`/cache files, 2,251,163,575 bytes) and created SHA-256 verified backup at `_chimera_backups/2026-12-05_222626/repo_snapshot` (`verified: true`, 0 missing/mismatched files).
- Added canonical `README.md`, `docs/ENVIRONMENT_BASELINE.md`, `docs/adr/ADR-013-v2-contracts-laya-adapter-and-flygym211.md`, and `.gitignore` exclusions for `_chimera_backups/` and `_chimera_audit/`.
- Upgraded `core/schemas.py` & `core/bus.py` with `NaN`/`Inf` rejection, non-negative monotonic timestamp enforcement, `<=10` choice-head enums, and full `acoustic_probs` retention; added `core/config.py`, `core/runtime.py` (thread caps, ORT warmup helpers, `FaultIsolatedWorker`, `SessionReplayer`), and `core/vertical_slice.py`.
- Added modular Brick 1–6 adapters (`desk_tap.py` Stage-0 gate, `nlp_decoder.py` deterministic QWERTY beam + raw `PASSWORD_OR_CODE` bypass, `pack_shards.py` read-only provenance audit, `brick2_visual_lips_rppg/pipeline.py`, `brick3_low_snr_restorer/restorer.py`, `brick4_laya_router/router.py`, `brick5_flybrain_snn/snn.py`, `brick6_neuromechfly/sim_bridge.py` using `FlatGroundWorld` + `NeuroMechFly` + `flygym.Simulation(world=...)`).
- Added `unittest` suite under `tests/` (`16/16` unit/integration tests + opt-in FlyGym `Simulation(world=...)` smoke test PASS; `pip check` clean).

## Entry #008 | 2026-12-05 | Phase 0 Controls, Brick 1 Alignment Repair & Clean v2_clean Shards
- Created verified external backup (`C:\Users\KIIT\Desktop\chimera_backups\backup_20261205_225942\repo_snapshot`, `4,846` files, `2,252,455,936` bytes, SHA-256 `verified: true`) and permanent `docs/` suite + `REQUIREMENTS_TRACEABILITY.csv` on `feat/phase-0-foundation`.
- Implemented `core/kill_switch.py`, `core/fsm.py`, `core/onnx_runner.py`, `scripts/check_hardware.py`, `scripts/calibrate_room.py`, and fixed `bricks/brick4_laya_router/router.py` complement confidence bug.
- Fixed `bricks/brick1_acoustic_key_id/collector.py` keypress `press_write_idx` alignment, built `data/shards/brick1_keystrokes_v2_clean/` (`3,994` canonical v2.0 slices; excluded `338` legacy `stroke_*` and `4` duplicates), added `models.py`, `privacy_shield.py`, `standalone_test.py`, and `notebooks/00..01`.
- Verified `21/21` unit tests pass and ran 3-epoch CPU baseline (`test_accuracy=0.125`, `top3=0.2163`, `silence_control=0.4700`). Status: PASS.

## Entry #009 | 2026-12-05 | Phases 2–9 Vertical Implementation, Dual-Process IPC, Mission Control UI & Plot Suite
- Completed Phase 2–6 standalone modules & benchmarks on dedicated feature branches (`feat/brick2-visual-lipreader`, `feat/brick3-audio-restorer`, `feat/brick4-system1-router`, `feat/brick5-connectome-snn`, `feat/brick6-neuromechfly`), including real FlyGym 2.1.1 MuJoCo stepping (`2.86 ms` p95) and UDP Bio-Freeze (`5.58 ms`).
- Completed Phase 7 dual-process Process A <-> Process B UDP IPC, PnC Tiers 1–5 config profiles, 5 `bricks/extensions/` modules, and 300-tick soak (`218.23 MB` RSS, `p99=5.65 ms`) on `feat/phase-7-integration`.
- Completed Phase 8 FastAPI + WebSocket Mission Control UI (`ui/server.py`, 7 panels, 4 presets, `start_chimera.bat`/`.sh`) on `feat/phase-8-packaging` and Phase 9 `scripts/generate_all_plots.py` (12 300-DPI PNG/SVG figures) + `README.md` measured evaluation table on `feat/phase-9-presentation`.
- Final verification (`RUN_FLYGYM_SMOKE=1`): `31/31` unit & integration tests PASS; `pip check` clean. Status: PASS.
