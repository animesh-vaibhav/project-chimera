# Project CHIMERA

**Local-First Multimodal Sensor-Fusion & Bio-Inspired Robotics Benchmark**

Project CHIMERA studies how an embodied simulated agent (**NeuroMechFly / FlyGym 2.1.1**) maintains perception and stable locomotion when sensory channels degrade, conflict, or fail. It targets a Windows 11 laptop (`Python 3.12.10`, 32 GB RAM, integrated AMD Radeon via `onnxruntime-directml`) for local acquisition, inference, routing, and visualization, with cloud GPU notebooks for heavier model training.

> **Evidence & Scope Guardrail:** This repository is a safety-bounded ML engineering and sensor-fusion demonstrator. Exploratory hypotheses (Sub-Brick 1D desk-tap TDOA localization, rPPG liveness, and typist verification) are explicitly flagged as requiring controlled multi-session/hard-negative validation before any accuracy or security claims are made.

## Architecture: Six Top-Level Bricks (+ Sub-Brick 1D)

| Brick | Module Path | Scope & Working Contract | Status |
|---|---|---|---|
| **Brick 1** (+ **1D**) | `bricks/brick1_acoustic_key_id/` | 48 kHz stereo keystroke classification (37 canonical classes `a-z, 0-9, space`, 250 ms slices, 3-ch `[L, R, cos(IPD)]`), typist biometrics, deterministic QWERTY beam NLP (`T=0.0` raw stream for `PASSWORD_OR_CODE`), and **Sub-Brick 1D** Stage-0 event gate + GCC-PHAT desk-tap virtual buttons | Collector, features, desk-tap TDOA, Stage-0 gate, NLP beam decoder, sharder & tests |
| **Brick 2** | `bricks/brick2_visual_lips_rppg/` | MediaPipe Tasks `FaceLandmarker` (`LIVE_STREAM` live / `VIDEO` offline), 156-dim kinematic blendshapes (`52 + delta + delta-delta`) 1D-TCN primary + 96×96 3D-CNN baseline, **8 commands + `IDLE`**, gaze suppression, exploratory rPPG | Pipeline adapter, TCN/3D-CNN shapes & tests (training/live UI pending) |
| **Brick 3** | `bricks/brick3_low_snr_restorer/` | Explicitly derived **16 kHz mono** stream (never mutates Brick 1's 48 kHz stereo path), controlled degraded transducer simulation, SI-SDR + multi-res STFT loss, 1D U-Net restorer | Adapter, simulator, U-Net & tests |
| **Brick 4** | `bricks/brick4_laya_router/` | Calibrated System-1 Router (`<=10` options per Choice head: 6 `winning_channels`, 4 `text_domains`, 9 commands), scalar temperature scaling on `answer_confidence` (`max(p)`), `ABSTAIN_STATIONARY`, impostor `FREEZE`, domain gating | `LayaRouterAdapter` (wraps `laya==0.5.10` + deterministic fallback) & tests |
| **Brick 5** | `bricks/brick5_flybrain_snn/` | Two-tier *Drosophila* connectome SNN: **live sub-connectome** (`2k-5k` neurons, `snntorch.Leaky` + COO sparse) vs **offline full-connectome** (`127k-166k`) benchmark | Live sub-connectome & offline config adapter + tests |
| **Brick 6** | `bricks/brick6_neuromechfly/` | FlyGym 2.1.1 (`Simulation(world=FlatGroundWorld(...))`) + MuJoCo 3.16.0 on **Process B main thread**, bounded localhost IPC, `DNa02/P9/MDN/aDN` mapping & `Bio-Freeze` | Adapter, Brain-to-VNC mapper, IPC receiver & opt-in FlyGym test |

### Dual-Process Execution Boundary
- **Process A (Sensors, Models, Bus & API):** Audio/vision workers wrapped in fault-isolated watchdogs (`HARDWARE_MISSING` / `KILLED_BY_SWITCH`), bounded `TelemetryBus` (`core/bus.py`), Pydantic v2 finite-number validation (`core/schemas.py`), Brick 4 router, thread caps (`2` threads/library) and 3-pass ONNX warmups (`core/runtime.py`).
- **Process B (Simulation & Rendering):** Owns the main thread for FlyGym 2.1.1 / MuJoCo / OpenGL rendering (`bricks/brick6_neuromechfly/sim_bridge.py`), reading bounded commands with stale-command timeout (`FREEZE`/`IDLE`).

## Repository Map & Key Documentation

- **Master Config:** [`chimera_config.yaml`](chimera_config.yaml) | Typed loader: [`core/config.py`](core/config.py)
- **Core Contracts & Evaluation:** [`core/schemas.py`](core/schemas.py), [`core/bus.py`](core/bus.py), [`core/runtime.py`](core/runtime.py), [`core/eval_suite.py`](core/eval_suite.py), [`core/vertical_slice.py`](core/vertical_slice.py)
- **Engineering Lab Log & ADRs:** [`docs/ENGINEERING_LAB_LOG.md`](docs/ENGINEERING_LAB_LOG.md), [`docs/adr/ADR-011-stereo-desk-tap-subbrick.md`](docs/adr/ADR-011-stereo-desk-tap-subbrick.md), [`docs/adr/ADR-012-stereo-3ch-and-qwerty-beam-nlp.md`](docs/adr/ADR-012-stereo-3ch-and-qwerty-beam-nlp.md), [`docs/adr/ADR-013-v2-contracts-laya-adapter-and-flygym211.md`](docs/adr/ADR-013-v2-contracts-laya-adapter-and-flygym211.md)
- **Environment & Packages:** [`docs/ENVIRONMENT_BASELINE.md`](docs/ENVIRONMENT_BASELINE.md), [`requirements_local_py312.txt`](requirements_local_py312.txt), [`requirements_cloud_train.txt`](requirements_cloud_train.txt)
- **Agent Context & Original Source Archive:** [`docs/agent_context/CHIMERA_Agent_Pack_20261205_221917/SOURCE_ARCHIVE_INDEX.md`](docs/agent_context/CHIMERA_Agent_Pack_20261205_221917/SOURCE_ARCHIVE_INDEX.md) (archives all 13 original specs, transcripts, and SHA-256 manifest read-only)

## Quickstart & Verification (Windows PowerShell, `.venv`)

Run commands from the repository root (`C:\Users\KIIT\Desktop\project-chimera`):

```powershell
# 1. Verify package consistency & environment
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m core.runtime

# 2. Run the mock-first end-to-end vertical slice (no mic/camera required)
.\.venv\Scripts\python.exe -m core.vertical_slice --ticks 8

# 3. Run the unit & integration test suite (hardware/OpenGL tests are opt-in)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 4. Run evaluation suite self-test (writes 300-DPI plots to experiments/phase0_hardware/eval_self_test/)
.\.venv\Scripts\python.exe -m core.eval_suite --self-test
```
