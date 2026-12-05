# Project CHIMERA — Canonical Architecture Specification

**Source Authority:** Resolved from current repo/tests, verified Windows 11 hardware probes, forensic audit, dry-run review, desk-tapping addendum, and Master Engineering Syllabus (`docs/agent_context/CHIMERA_Agent_Pack_20261205_221917/`).

## 1. Six Top-Level Bricks (+ Sub-Brick 1D)

1. **Brick 1 — Acoustic Key & Cadence ML (`bricks/brick1_acoustic_key_id/`):**
   - **1A Keystroke Classification:** 48 kHz / 24-bit 2-ch stereo (`250 ms` slice: `30 ms` pre-peak / `220 ms` post-peak), 100 Hz 4th-order Butterworth HPF, 3-channel tensor `[log1p(L), log1p(R), cos(IPD)]`, `37` canonical classes (`a–z`, `0–9`, `space`). Emits full 37-way probability vectors.
   - **1B Typist Biometrics:** 128-D L2-normalized embedding trained with Batch-Hard Triplet Margin Loss (`margin=0.20`, `eer_threshold=0.34`), combining acoustic strike timbre + acoustic Inter-Peak Intervals (IPI). Mandatory Silence-Only Control (`50% ± 3%`).
   - **1C Deterministic QWERTY Beam NLP:** Log-linear beam search across temperatures `[0.0, 0.2, 0.7, 1.2]` (no stochastic Top-p). Strictly preserves raw `T=0.0` stream for `PASSWORD_OR_CODE` and benchmarking.
   - **1D Stereo Desk-Tap Sub-Brick:** Embedded inside Brick 1 (not a 7th top-level brick). Uses Stage-0 transient gate `{KEYSTROKE, DESK_TAP, AMBIENT_THUD}` + sub-sample parabolic GCC-PHAT TDOA to map `TAP_LEFT -> LEFT`, `TAP_RIGHT -> RIGHT`, `DOUBLE_TAP_FRONT -> WALK/STOP`, `TRIPLE_TAP_ANY -> FREEZE`.
2. **Brick 2 — Visual Lip-Reading, Gaze & Exploratory Vitals (`bricks/brick2_visual_lips_rppg/`):**
   - MediaPipe Tasks `FaceLandmarker` (`assets/face_landmarker.task`) in `LIVE_STREAM` (live) / `VIDEO` (offline) mode.
   - Primary: 156-dim kinematic blendshapes (`52 + delta + delta-delta`) fed to a 4-layer dilated 1D-TCN. Baseline: 96x96 grayscale CLAHE lip-crop 3D-CNN.
   - Vocabulary: **8 commands** (`WALK, STOP, LEFT, RIGHT, BACK, FORAGE, GROOM, FREEZE`) + `IDLE` (`9` classes total).
   - Gaze zone `LOOKING_AT_KEYBOARD` suppresses lip command triggers. Exploratory POS rPPG + blink/micro-motion provides secondary liveness.
3. **Brick 3 — Low-SNR Degraded Audio Restoration (`bricks/brick3_low_snr_restorer/`):**
   - Operates strictly on an explicitly named **16 kHz mono derived stream** (`derive_16khz_mono`), never mutating Brick 1's 48 kHz stereo stream.
   - Causal 1D U-Net / GTCRN restorer trained with `0.4 * SI-SDR + 0.6 * MultiRes-STFT ({512, 1024, 2048})`.
4. **Brick 4 — Calibrated System 1 Decision Router (`bricks/brick4_laya_router/`):**
   - `LayaRouterAdapter` wrapping `laya==0.5.10` (`convaiinnovations/laya`) + deterministic fallback.
   - All categorical Choice heads capped at **`<= 10` options** (`winning_channel`: 6, `text_domain`: 4, `resolved_command`: 9).
   - Post-hoc scalar temperature scaling matched strictly to `answer_confidence = max(p)`, selective abstention (`abstain_threshold = 0.72` -> `ABSTAIN_STATIONARY` / `IDLE`), and immediate impostor lockout (`FREEZE`).
5. **Brick 5 — *Drosophila* Connectome SNN (`bricks/brick5_flybrain_snn/`):**
   - Two-tier split: **Live Sub-Connectome** (`2,000–5,000` LIF neurons via `snntorch.Leaky` + sparse COO matrix, `< 15 ms/step`) vs. **Offline Full-Brain Benchmark** (`127k–166k` neurons for FlyWire v783 / MaleCNS topology ablations).
   - 3-factor `KC -> MBON` dopamine eligibility plasticity + Maslov-Sneppen null-model & MLP dropout ablations.
6. **Brick 6 — NeuroMechFly / FlyGym 2.1.1 Embodied Twin (`bricks/brick6_neuromechfly/`):**
   - Runs `flygym.Simulation(world=FlatGroundWorld(...))` + MuJoCo `3.16.0` strictly on **Process B's main thread**.
   - `BrainToVNCMapper` translates DN firing (`P9`, `DNa02`, `MDN`, `aDN`) to locomotion drives and enforces `Bio-Freeze` (`Kp=400, Kd=20`) on impostor lockout or stale IPC timeout.

## 2. Dual-Process Execution & Telemetry Bus

```
[Process A: Sensors, ONNX DirectML, Bus, Router, FastAPI UI (127.0.0.1:8765)]
  Mic (48kHz stereo) ---> Brick 1 (+1D) / Brick 3 (16kHz mono) --\
  Webcam (30 FPS) ------> Brick 2 (FaceLandmarker + 1D-TCN) -----+--> TelemetryBus --> Brick 4 LayaRouter
  KillSwitches / Watchdogs / FSM --------------------------------/          |
                                                                            v (UDP/WS localhost:9876)
[Process B: Main-Thread Physics & OpenGL] <---------------------------------+
  IPCCommandReceiver (stale timeout -> FREEZE) --> Brick 5 SNN (2k-5k COO) --> Brick 6 VNC --> FlyGym 2.1.1 / MuJoCo
```

- **Thread Caps (`core/runtime.py`):** `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`, `cv2.setNumThreads(2)`, `ort.SessionOptions().intra_op_num_threads=2`, plus 3 dummy ONNX warmup passes before live UI startup.
- **Validation (`core/schemas.py` & `core/bus.py`):** All packets reject `NaN`/`Inf`, negative timestamps/sequence IDs, out-of-range probabilities, and non-monotonic per-channel timestamps.
