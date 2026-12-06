# Changelog — Project CHIMERA

All notable engineering milestones, audits, fixes, and test results are recorded chronologically here.

## [External Asset Acquisition & Real-Data Verification] — 2026-12-06 (`feat/forensic-remediation`)
### Added & Integrated
- Downloaded, SHA-256 verified, and extracted open public assets via `scripts/download_public_assets.py`: `KAD 1.0` (`46` 48 kHz stereo wavs), `CMU DSL` (`20,400` trials / `51` subjects), `DEMAND OOFFICE_16k` & `OOFFICE_48k`, `GRID s1` (`1,001` videos, `1,000` audio, `1,000` alignments), `FlyWire v783` (`139,255` neurons, `15.09M` edges), and `Laya` (`"typed-decisions"`) HF model weights.
- Built real biological FlyWire v783 2,400-neuron subgraph `assets/connectome/Connectivity_783.parquet` (`20,431` synapses) via `bricks/brick5_flybrain_snn/prepare_flywire.py`; verified `step_p95=7.32 ms` and 10-seed ablation `p=8.78e-10`.
- Added non-destructive Brick 1 upgrade pipeline: `--out-dir` & `_partN.parquet` non-overwrite protection in `collector.py`, `--aligned-only` & multi-session support in `pack_shards.py`, `data/shards/brick1_keystrokes_v2_aligned/` (`1,166` aligned slices), and `scripts/upgrade_brick1_shards.py` for future manual `session_4..6` captures.
- Added `scripts/evaluate_external_assets.py`, real live Laya invocation in `LayaRouterAdapter`, live `uvicorn` HTTP+WS probe verification, and expanded `scripts/generate_all_plots.py` to `28` 300-DPI PNG/SVG figures (`14` charts).

## [Forensic Verification & Remediation] — 2026-12-06 (`feat/forensic-remediation`)
### Fixed
- **Brick 4 (`KI-09`):** Changed `chimera_config.yaml` and `bricks/brick4_laya_router/router.py` `model_id` from invalid `"convaiinnovations/laya"` to `"typed-decisions"` (`laya==0.5.10`), with graceful offline fallback logging.
- **Brick 5 (`KI-11`):** Wired `connectome_loader.load_subconnectome_graph()` into `LiveSubConnectomeSNN` instead of random sparse edges (`graph_source`, `partitions`, `last_synops`).
- **Brick 6 (`KI-10`):** Added `KinematicPosePreset.NEUTRAL`, `fly.add_leg_adhesion()`, alternating tripod gait + L/R steering, and `Bio-Freeze` `mj_model` gain stiffening (`Kp=400.0`) in `arena.py` & `process_b_runner.py` (`standalone_test --use-mujoco`: `final_x_mm=0.4960`, `udp_freeze_latency_ms=5.2032`, 400-step `WALK` > `IDLE`).
- **Brick 2 (`KI-12`):** Added `process_bgr_frame()` (`mp_vision.FaceLandmarker` `IMAGE` mode) to `bricks/brick2_visual_lips_rppg/live_runner.py`.
- **UI Server WebSocket Disconnect & ASGI Protocol Test:** Updated `ws_telemetry` in `ui/server.py` to check `ws.receive()` (`timeout=0.2`) for clean disconnect exit, and fixed ASGI `FileResponse` disconnect synchronization in `tests/test_ui_server.py::test_asgi_http_and_websocket_protocol`.

### Added & Verified
- Permanent forensic reports & provenance (`docs/DATASET_PROVENANCE.csv`, `docs/reports/CHIMERA_FORENSIC_VERIFICATION_REPORT.md`), pre-remediation snapshot backup (`_chimera_backups/pre_remediation_20261206_005305`), real Brick 1 diagnostic plots (`16` total PNG/SVG files across `8` charts), and upgraded cloud-ready `notebooks/00..05` (`[None]`, ready for GPU run).
- Verified `33/33` `unittest` checks pass (`RUN_FLYGYM_SMOKE=1`) and `pip check` clean.

## [Phase 9 Final Baseline] — 2026-12-05 (`feat/phase-9-presentation`)
### Added
- `scripts/generate_all_plots.py` generating `12` verified 300-DPI PNG/SVG figures from measured experiment JSONs across Bricks 1–6 and system integration.
- Updated `README.md` with Measured Master Evaluation Table, Quick-Start launcher instructions (`start_chimera.bat`), and safety guardrails.
- Added `tests/test_generate_plots.py` and verified `31/31` unit/integration tests pass (`RUN_FLYGYM_SMOKE=1`).

## [Phase 8 Mission Control UI] — 2026-12-05 (`feat/phase-8-packaging`)
### Added
- `ui/layout_manager.py`, `ui_layout.json` (7 panels, 4 presets), `ui/server.py` (FastAPI + WebSocket hub, storyboard endpoints, noise slider, replay, enrollment, CSV export), `ui/dashboard/` (`index.html`, `style.css`, `app.js`), `start_chimera.bat`, `start_chimera.sh`, `experiments/system_pnc_integration/demo_backup.jsonl`, and `tests/test_ui_server.py`.
- Verified `30/30` unit/integration tests pass.

## [Phase 7 Integration] — 2026-12-05 (`feat/phase-7-integration`)
### Added
- `core/process_a_runner.py`, 5 `bricks/extensions/` modules (`bidirectional_feedback`, `cross_modal_distill`, `active_harvester`, `fatigue_estimator`, `xai_inspector`), `scripts/stress_test_check.py`, `tests/test_extensions.py`, `tests/test_pnc_integration.py`.
- Verified `29/29` unit/integration tests pass, 300-tick dual-process UDP soak (`218.23 MB` RSS, `p99=5.65 ms`).

## [Phase 6 Baseline] — 2026-12-05 (`feat/brick6-neuromechfly`)
### Added
- `bricks/brick6_neuromechfly/arena.py`, `ascending_feedback.py`, `process_b_runner.py` (localhost UDP IPC + FlyGym 2.1.1 main-thread MuJoCo stepping), `standalone_test.py`, and `tests/test_brick6_process_b.py`.
- Verified `27/27` unit/integration tests pass with `RUN_FLYGYM_SMOKE=1`, real MuJoCo stepping `p95=2.86 ms`, and UDP Bio-Freeze latency `5.58 ms` (`<= 100 ms`).

## [Phase 5 Baseline] — 2026-12-05 (`feat/brick5-connectome-snn`)
### Added
- `bricks/brick5_flybrain_snn/connectome_loader.py`, `encoders.py`, `dopamine_plasticity.py`, `ablations.py`, `standalone_test.py`, `notebooks/05_brick5_full_connectome_ablations.ipynb`, and `tests/test_brick5_snn.py`.
- Verified `26/26` unit tests pass, live 2,400-neuron step `p95=4.58 ms`, and 10-seed Maslov-Sneppen ablation (`p=1.58e-11`, `+0.2865` selectivity advantage).

## [Phase 4 Baseline] — 2026-12-05 (`feat/brick4-system1-router`)
### Added
- `bricks/brick4_laya_router/conflict_generator.py` (3,000-scenario 6-regime dataset), `calibrator.py` (scalar NLL $T^*$ + Risk-Coverage $\tau^*$), `continuous_learner.py`, `standalone_test.py`, `notebooks/04_brick4_laya_finetune_calibration.ipynb`, and `tests/test_brick4_router.py`.
- Verified `25/25` unit tests pass, `ECE 0.3358 -> 0.0071`, selective risk `0.0%` (`<= 2.0%`), `laya==0.5.10` exports verified.

## [Phase 3 Baseline] — 2026-12-05 (`feat/brick3-audio-restorer`)
### Added
- `bricks/brick3_low_snr_restorer/loss.py` (`0.4 SI-SDR + 0.6 MultiRes-STFT {512, 1024, 2048}`), `baselines.py` (`wiener_filter_16k`, `GTCRNRestorer`), `paired_collector.py` (`align_paired_16k`), `standalone_test.py`, `docs/hardware_safety.md`, `notebooks/03_brick3_1d_unet_denoiser.ipynb`, and `tests/test_brick3_restorer.py`.
- Verified `24/24` unit tests pass, `+13.11 dB` SI-SDR improvement over degraded input, and CPU `RTF=0.0046` (`< 0.25`).

## [Phase 2 Baseline] — 2026-12-05 (`feat/brick2-visual-lipreader`)
### Added
- `bricks/brick2_visual_lips_rppg/gaze_tracker.py` (`CoarseGazeAndBlinkTracker`), `vvad.py` (`LipVVAD`, `crop_lip_roi_96x96`), `live_runner.py` (`Brick2LivePipeline`), `standalone_test.py`, `notebooks/02_brick2_blendshape_and_lip_vision.ipynb`, and `tests/test_brick2_pipeline.py`.
- Verified `23/23` unit tests pass, synthetic `LipTCNClassifier` `test_macro_f1=0.8519`, and CPU inference `p95=0.67 ms`.

## [Phase 1 Baseline] — 2026-12-05 (`feat/brick1-acoustic-key-id`)
### Added
- `bricks/brick1_acoustic_key_id/models.py` (`KeystrokeResNet18`, `KeystrokeCoAtNetLite`, `ECAPATDNNEmbedder`, `batch_hard_triplet_loss`).
- `bricks/brick1_acoustic_key_id/privacy_shield.py` (`AcousticPrivacyShield`) and `standalone_test.py`.
- `notebooks/00_cloud_checkpoint_template.ipynb` and `notebooks/01_brick1_acoustic_cnn_and_triplet.ipynb`.
- Clean versioned shards `data/shards/brick1_keystrokes_v2_clean/` (`3,994` canonical v2.0 samples).

### Fixed
- Fixed keypress-to-audio alignment in `bricks/brick1_acoustic_key_id/collector.py` (`press_write_idx` snapshot).
- Added `--clean-v2-only` mode in `pack_shards.py` and refactored `extract_single_feature_3ch` in `features.py`.
- Verified `21/21` unit tests pass, `test_accuracy=0.125`, `top3=0.2163`, and Silence-Only Control `0.4700`.

## [Unreleased] — 2026-12-05 (`feat/phase-0-foundation`)
### Added
- Verified external pre-edit backup at `C:\Users\KIIT\Desktop\chimera_backups\backup_20261205_225942\repo_snapshot` (`4,846` files, `2,252,455,936` bytes, SHA-256 `verified: true`).
- Permanent engineering documentation suite (`docs/PROJECT_MASTER_STATE.md`, `docs/ARCHITECTURE.md`, `docs/REQUIREMENTS_TRACEABILITY.csv`, `docs/ARCHITECTURAL_DECISIONS.md`, `docs/DEPENDENCY_AUDIT.md`, `docs/DATASET_AUDIT.md`, `docs/GIT_WORKFLOW.md`, `docs/TESTING_STRATEGY.md`, `docs/KNOWN_ISSUES.md`, `docs/ROADMAP.md`, `docs/reports/2026-12-05_phase0_initial_audit.md`).
- Inherited Phase 0 & Brick 1–6 foundation modules (`README.md`, `docs/ENVIRONMENT_BASELINE.md`, `docs/adr/ADR-013...md`, `core/config.py`, `core/runtime.py`, `core/vertical_slice.py`, `bricks/brick1_acoustic_key_id/nlp_decoder.py`, `bricks/brick2..6` adapters, and `tests/`).
- Phase 0 core controls & hardware utilities (`core/kill_switch.py`, `core/fsm.py`, `core/onnx_runner.py`, `scripts/check_hardware.py`, `scripts/calibrate_room.py`, `tests/test_core_controls.py`).

### Fixed
- Fixed `bricks/brick4_laya_router/router.py` confidence-complement inflation bug (`0.42 -> 0.58` / `0.45 -> 0.55`) and added regression test.
- Added `data/brick1_audio/metadata/slices_session_*.parquet` exclusion to `.gitignore` to keep private keyboard recordings out of future commits.
- Verified `19/19` unit tests pass (`unittest discover -s tests -v`), `pip check` clean, and `core.vertical_slice --ticks 6` passing.

## [v0.0-phase0-foundation] — 2026-12-05 (`main` @ `cd0255dd` / `7aabd42c`)
- Initialized repository tree, Git LFS rules, pinned `requirements_local_py312.txt`, `chimera_config.yaml`, `core/schemas.py`, `core/bus.py`, `core/eval_suite.py`, and `--self-test` proof artifacts.
