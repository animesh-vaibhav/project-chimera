# Project CHIMERA

**Local-First Multimodal Sensor-Fusion & Bio-Inspired Robotics Benchmark**

Project CHIMERA studies how an embodied simulated agent (**NeuroMechFly / FlyGym 2.1.1**) maintains perception and stable locomotion when sensory channels degrade, conflict, or fail. It runs locally on Windows 11 (`Python 3.12.10`, 32 GB RAM, integrated AMD Radeon via `onnxruntime-directml`) with dual-process separation between perception/routing/UI (Process A) and main-thread MuJoCo physics (Process B), paired with resumable cloud GPU training notebooks (`notebooks/00..05`).

> **Evidence & Scope Guardrail:** This repository is a safety-bounded ML engineering and sensor-fusion demonstrator. Exploratory hypotheses (Sub-Brick 1D desk-tap TDOA localization, rPPG liveness, and typist verification) are explicitly bounded with `ABSTAIN_STATIONARY` / `BIO_FREEZE` fallbacks and require controlled multi-session/hard-negative validation before any accuracy or security claims are made.

## Architecture: Six Top-Level Bricks (+ Sub-Brick 1D)

| Brick | Module Path | Scope & Working Contract | Status |
|---|---|---|---|
| **Brick 1** (+ **1D**) | `bricks/brick1_acoustic_key_id/` | 48 kHz stereo keystroke classification (37 canonical classes `a-z, 0-9, space`, 250 ms slices, 3-ch `[L, R, cos(IPD)]`), ResNet-18/CoAtNet/ECAPA-TDNN, deterministic QWERTY beam NLP (`T=0.0` raw stream for `PASSWORD_OR_CODE`), Privacy Shield, and **Sub-Brick 1D** Stage-0 gate + GCC-PHAT desk-tap virtual buttons | Anchored collector, `v2_clean` shards (`3,994`), 3-ep CPU baseline + Silence Control verified (`cloud GPU pending`) |
| **Brick 2** | `bricks/brick2_visual_lips_rppg/` | MediaPipe Tasks `FaceLandmarker` (`LIVE_STREAM` live / `VIDEO` offline), V-VAD, 2-zone gaze suppression, 156-dim kinematic blendshapes 1D-TCN primary + 96×96 CLAHE 3D-CNN baseline, **8 commands + `IDLE`**, exploratory POS rPPG | V-VAD, gaze, live pipeline, synthetic TCN benchmark (`0.67 ms` p95) verified (`cloud GRID/LRW pending`) |
| **Brick 3** | `bricks/brick3_low_snr_restorer/` | Explicitly derived **16 kHz mono** stream (never mutates Brick 1's 48 kHz stereo path), controlled degraded transducer sim, `0.4 SI-SDR + 0.6 MultiRes-STFT`, Wiener/GTCRN/1D-UNet, paired `<1 ms` aligner | Composite loss, baselines, paired aligner, `+13.11 dB` SI-SDR synth benchmark (`RTF=0.0046`) verified |
| **Brick 4** | `bricks/brick4_laya_router/` | Calibrated System-1 Router (`<=10` options/head: 6 `winning_channels`, 4 `text_domains`, 9 commands), scalar NLL temperature scaling on `answer_confidence` (`max(p)`), Risk-Coverage `<=2%` risk, `ABSTAIN_STATIONARY`, impostor `FREEZE` | `LayaRouterAdapter` (`laya==0.5.10`), 3,000-scenario gen, ECE calibration (`0.3358 -> 0.0071`), continuous learner verified |
| **Brick 5** | `bricks/brick5_flybrain_snn/` | Two-tier *Drosophila* connectome SNN: **live sub-connectome** (`2k-5k` neurons, `snntorch.Leaky` + COO sparse) vs **offline full-connectome** (`127k-166k`), 3-factor `KC->MBON` dopamine plasticity, Maslov-Sneppen & MLP ablations | Live `2,400`-neuron step (`4.58 ms` p95), 10-seed dropout ablation (`p=1.58e-11` vs null) verified |
| **Brick 6** | `bricks/brick6_neuromechfly/` | FlyGym 2.1.1 (`FlatGroundWorld` + `NeuroMechFly`) + MuJoCo 3.16.0 on **Process B main thread**, localhost UDP IPC (`9876`), arena/obstacles/odor, ascending feedback, `Bio-Freeze` (`Kp=400, Kd=20`) | Real MuJoCo stepping (`2.86 ms` p95) & UDP Bio-Freeze (`5.58 ms <= 100 ms`) verified |
| **Extensions & UI** | `bricks/extensions/`, `ui/` | 5 ML extensions + FastAPI/WebSocket Mission Control (`127.0.0.1:8765`, 7 panels, 4 presets, 4-button storyboard, noise slider, enrollment, CSV export) + `start_chimera.bat`/`.sh` | Verified via `unittest` (`32/32` suite) |

## Measured Benchmark Summary (Verified Local Runs)

> All metrics below are directly measured from verified artifacts under `experiments/`. Full multi-epoch cloud GPU training on external corpora (`KAD`, `GRID/LRW`, `VoiceBank-DEMAND`, `FlyWire 139k`) is prepared in `notebooks/00..05`.

| Subsystem | Dataset / Regime | Key Measured Metric | Artifact Source |
|---|---|---|---|
| **Brick 1A/1B** | `brick1_keystrokes_v2_clean` (`1657/1033/1304` session split, 3 CPU epochs) + Silence Control | Top-1 `0.125`, Top-3 `0.2163`, Silence-Only Control `0.4700` (`within_chance_band: true`) | [`baseline_v2clean_metrics.json`](experiments/brick1_acoustic_key_id/baseline_v2clean_metrics.json) |
| **Brick 2** | Synthetic 9-class `(T=30, 156)` blendshapes | Test Macro-F1 `0.8519`, Acc `0.8889`, CPU p95 `0.67 ms` (`< 4 ms`) | [`baseline_metrics.json`](experiments/brick2_visual_lips_rppg/baseline_metrics.json) |
| **Brick 3** | Synthetic 16 kHz degraded transducer (`-2 dB` SNR) | SI-SDR `-3.07 dB -> +10.03 dB` (`+13.11 dB` gain), CPU RTF p95 `0.0046` (`< 0.25`) | [`baseline_metrics.json`](experiments/brick3_low_snr_restorer/baseline_metrics.json) |
| **Brick 4** | 3,000-scenario 6-regime conflict dataset | ECE `0.3358 -> 0.0071` (`T*=0.10`), NLL `0.4237 -> 0.0073`, Selective Risk `0.0%`, p95 `0.072 ms` | [`baseline_metrics.json`](experiments/brick4_laya_router/baseline_metrics.json) |
| **Brick 5** | 2,400-neuron sub-connectome (10 seeds, 0–50% dropout) | Live step p95 `4.58 ms` (`< 15 ms`), Real vs Null `+0.2865` (`p = 1.58e-11`) | [`baseline_metrics.json`](experiments/brick5_flybrain_snn/baseline_metrics.json) |
| **Brick 6** | FlyGym 2.1.1 MuJoCo + localhost UDP IPC | Step p95 `2.86 ms`, Bio-Freeze UDP latency `5.58 ms` (`<= 100 ms`), `Kp=400.0` | [`baseline_metrics.json`](experiments/brick6_neuromechfly/baseline_metrics.json) |
| **Phase 7 Soak** | 300-tick Process A <-> Process B UDP soak | Tick p50 `3.80 ms`, p99 `5.65 ms`, Process RSS `218.23 MB` (`< 10 GB`) | [`stress_metrics.json`](experiments/system_pnc_integration/stress_metrics.json) |

## Repository Map & Permanent Engineering Docs

- **Master Progress & Traceability:** [`docs/PROJECT_MASTER_STATE.md`](docs/PROJECT_MASTER_STATE.md), [`docs/REQUIREMENTS_TRACEABILITY.csv`](docs/REQUIREMENTS_TRACEABILITY.csv), [`CHANGELOG.md`](CHANGELOG.md)
- **Architecture & Decisions:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/ARCHITECTURAL_DECISIONS.md`](docs/ARCHITECTURAL_DECISIONS.md), [`docs/adr/ADR-011-stereo-desk-tap-subbrick.md`](docs/adr/ADR-011-stereo-desk-tap-subbrick.md), [`ADR-012`](docs/adr/ADR-012-stereo-3ch-and-qwerty-beam-nlp.md), [`ADR-013`](docs/adr/ADR-013-v2-contracts-laya-adapter-and-flygym211.md)
- **Audits, Safety & Original Archive:** [`docs/DEPENDENCY_AUDIT.md`](docs/DEPENDENCY_AUDIT.md), [`docs/DATASET_AUDIT.md`](docs/DATASET_AUDIT.md), [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md), [`docs/hardware_safety.md`](docs/hardware_safety.md), [`SOURCE_ARCHIVE_INDEX.md`](docs/agent_context/CHIMERA_Agent_Pack_20261205_221917/SOURCE_ARCHIVE_INDEX.md)

## Quickstart & Verification (Windows PowerShell, `.venv`)

Run commands from the repository root (`C:\Users\KIIT\Desktop\project-chimera`):

```powershell
# 1. One-command dual-process launch (Process B main-thread + Process A Mission Control at http://127.0.0.1:8765)
.\start_chimera.bat

# 2. Verify environment, hardware, and package consistency
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_hardware.py --probe-devices

# 3. Run the full unit & integration test suite (with optional FlyGym MuJoCo smoke enabled)
$env:RUN_FLYGYM_SMOKE="1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 4. Run mock-first vertical slice & regenerate verified 300-DPI PNG/SVG figures
.\.venv\Scripts\python.exe -m core.vertical_slice --ticks 12
.\.venv\Scripts\python.exe scripts/generate_all_plots.py
```
