# Project CHIMERA — Canonical project baseline

**Prepared:** 2026-12-05 from user-provided syllabus, audits, dry-run notes, addendum and PowerShell transcripts.  
**Status:** Baseline for an audit and safe integration; not a claim that the entire system is implemented.

## Project purpose

Project CHIMERA is a local-first multimodal sensor-fusion and bio-inspired robotics research demonstrator. It studies how an embodied simulated agent maintains perception and stable locomotion when sensory channels become degraded, unavailable, or conflict. It targets a Windows laptop with 32 GB RAM and integrated AMD graphics for local acquisition/inference/visualization, with free/low-cost cloud GPU sessions for heavier training.

The uploaded specification frames it as ML engineering and sensor-fusion research. Implement it as a transparent, safety-bounded robotics benchmark with clear operator control and an explicit abstention/freeze state. Avoid presenting speculative biometrics, security claims, or sensor-failover assumptions as proven capabilities.

## Six top-level bricks

| Brick | Name | Main discipline | Working scope |
|---|---|---|---|
| 1 | Acoustic Key & Cadence ML | Audio classification + metric learning | Stereo keystroke audio; acoustic key classification; typist rhythm/identity experiments. |
| 2 | Silent Lip-Reading & Vitals | Spatiotemporal CV + physiological signal processing | FaceLandmarker geometry/blendshapes, eight silent commands + IDLE, exploratory rPPG and coarse gaze gating. |
| 3 | Low-SNR Audio Restoration | Waveform denoising | Restore controlled degraded transducer/audio streams; use an explicitly configured derived sample rate. |
| 4 | Calibrated System-1 Router | Decision fusion + selective abstention | Typed telemetry, operator/sensor quality, command domain, calibrated choices/scores, no free-form command generation. |
| 5 | Drosophila Connectome SNN | Neuromorphic computing | Small live sub-connectome for interactive control; large connectome as offline benchmark. |
| 6 | NeuroMechFly / FlyGym | Embodied simulation | MuJoCo-based locomotion and sensorimotor digital twin. |

**Sub-Brick 1D:** Stereo acoustic surface tapping is part of Brick 1, not a seventh top-level brick. A lightweight event gate distinguishes `KEYSTROKE`, `DESK_TAP`, and `AMBIENT_THUD`; stereo spatial features then estimate desk zones. This remains a research hypothesis until tested against real left/center/right taps and hard negatives.

## Core architecture

- Modular, isolated bricks with standalone acquisition, preprocessing, inference, evaluation and test entrypoints.
- One typed telemetry contract with monotonic event timestamps, source identity, confidence/quality, sensor health and payload validation.
- Mock-first vertical integration: mocked sensors -> bus -> router -> commands/status -> UI; replace mocks one source at a time.
- Process A: sensors, preprocessing, ONNX/Laya inference, telemetry and local API/UI server.
- Process B: FlyGym/MuJoCo simulation and rendering on its required thread; exchange commands/state over localhost IPC (UDP/WebSocket or another tested transport).
- Strict worker isolation and watchdogs. A missing camera or microphone marks that sensor unavailable rather than crashing the whole application.
- Recorded replay mode and a short room/environment calibration are part of the demo path.

## Working design decisions distilled from later reviews

1. Keep **six** top-level bricks; Sub-Brick 1D belongs to Brick 1.
2. Python 3.12.x is the recorded compatibility baseline because FlyGym 2.x requires Python >=3.12. The actual active interpreter must be checked before any action.
3. Brick 1 capture stays 48 kHz stereo as seen in the hardware acquisition logs. Do not silently downmix the primary capture. Brick 3 may use a named 16 kHz mono derivative.
4. Resolve the source disagreement between a 250 ms slice in the desk-tap addendum and a 300 ms window in recorder logs by examining the actual recorder/config and comparing latency vs. classifier performance.
5. Brick 2 primary inference is a lightweight temporal model over 52 facial blendshapes and selected landmark trajectories; the 96x96 video 3D-CNN is a benchmark baseline. Use MediaPipe Tasks FaceLandmarker, not the deprecated legacy Face Mesh API.
6. The silent vocabulary is eight distinct commands (`WALK`, `STOP`, `LEFT`, `RIGHT`, `BACK`, `FORAGE`, `GROOM`, `FREEZE`) plus `IDLE`.
7. Keep every router categorical Choice head to **10 or fewer** options. The earlier 17-option design is superseded by later forensic review.
8. Preserve the complete 36-class acoustic probability vector to the NLP/domain layer. Keep raw argmax/no-NLP output for benchmarking and password/code domains; do not let natural-language correction alter arbitrary code or passwords.
9. Run FlyGym rendering separately from API/background worker threads.
10. Split Brick 5 into a small real-time sub-connectome and a large offline connectome benchmark.
11. Treat TDOA desk zone localization, rPPG liveness and typist authentication as hypotheses that need controlled evaluation, confidence calibration, anti-leakage splits and false-trigger measurements.

## Hardware/runtime context from logs

- Windows PowerShell 5.1; repository path observed as `C:\Users\KIIT\Desktop\project-chimera`.
- Active environment path logged as `.venv\Scripts\python.exe`.
- Python **3.12.10**, 64-bit CPython, Windows AMD64.
- Audio acquisition recorder logs: 48 kHz, 2 channels, 300 ms windows, 50 ms pre / 250 ms post; Butterworth 100 Hz high-pass; clipping reject threshold >=0.995.
- MediaPipe FaceLandmarker smoke test reported 52 blendshapes.
- ONNX Runtime final recorded provider list: `DmlExecutionProvider`, `CPUExecutionProvider`.
- LIF `snntorch` smoke test produced a tensor output.
- Later data audit log reported 252 slices/rows, 72 unique labels, with STFT `(2, 513, 57)`, Log-Mel `(2, 128, 57)`, CQT `(2, 128, 57)`.
- An earlier, separate transcript snapshot reported 46 clean strokes and 94 total `.npz` files. These snapshots must not be added together or treated as current counts.

## Evidence boundaries

The uploaded material included architectural Markdown files, PowerShell terminal transcripts, and a JDK installer. It did **not** include the local CHIMERA repository itself, raw `.npz` recordings, `.parquet` metadata, trained weights, or a standalone `face_landmarker.task` file. The local agent must inspect the actual repository and produce fresh hashes/counts before implementation.
