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