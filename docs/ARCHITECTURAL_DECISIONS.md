# Project CHIMERA — Architectural Decisions Record (Consolidated)

Individual numbered ADRs live under `docs/adr/`:
- [`ADR-011-stereo-desk-tap-subbrick.md`](adr/ADR-011-stereo-desk-tap-subbrick.md)
- [`ADR-012-stereo-3ch-and-qwerty-beam-nlp.md`](adr/ADR-012-stereo-3ch-and-qwerty-beam-nlp.md)
- [`ADR-013-v2-contracts-laya-adapter-and-flygym211.md`](adr/ADR-013-v2-contracts-laya-adapter-and-flygym211.md)

## Complete Conflict Resolution Matrix (16 Syllabus Contradictions)

Original specifications in `docs/agent_context/CHIMERA_Agent_Pack_20261205_221917/original_uploads/` are preserved read-only. Conflicts are resolved strictly by the project hierarchy: **(1) current repo/tests -> (2) verified hardware/runtime -> (3) forensic audit, dry-run & addendum -> (4) master syllabus -> (5) earlier drafts**.

| ID | Topic | Older / Superseded Spec | Final Adopted Resolution | Rationale / Evidence |
|---|---|---|---|---|
| **CR-01** | Top-level bricks vs. Desk Tapping | 6 bricks without surface tap (Drafts/Master) | **6 top-level bricks**; surface tapping is **Sub-Brick 1D** inside Brick 1 (`ADR-011`) | Prevents brick sprawl; reuses 48 kHz stereo mic array behind Stage-0 gate |
| **CR-02** | Python version | Python 3.10 / 3.11 (Draft-P1) | **Python 3.12.10** (`>=3.12,<3.16`) | `flygym==2.1.1` requires Python `>=3.12,<3.16`; `.venv` verified on 3.12.10 |
| **CR-03** | Brick 1 sample rate & channels | 44.1 kHz mono (Draft-P1 / Master §4.3) | **48 kHz / 24-bit 2-ch stereo** (`[log1p(L), log1p(R), cos(IPD)]`) (`ADR-012`) | Verified hardware mic capability & existing `4,336` `.npz` slices at 48 kHz stereo |
| **CR-04** | Brick 1 slice window | 300 ms `(14400, 2)` (`record_dataset.py` pilot) | **250 ms** (`12000` samples: `30 ms` pre / `220 ms` post) | Live `collector.py`, `features.py`, `chimera_config.yaml`, and `3,998` v2 slices use 250 ms |
| **CR-05** | Brick 1 target vocabulary | 36 classes (`a–z, 0–9`) vs `72` raw pilot labels | **37 canonical classes** (`a–z`, `0–9`, `space`); preserve raw `keystrokes_meta.parquet` | All 6 `slices_session_*.parquet` files use 37 canonical classes |
| **CR-06** | Brick 1C NLP decoding | `Temp 1.2 + Top-p 0.90` sampling | **Deterministic QWERTY log-linear beam search** across `[0.0, 0.2, 0.7, 1.2]` (`ADR-012`) | Eliminates stochastic hallucination; preserves raw `T=0.0` for `PASSWORD_OR_CODE` |
| **CR-07** | Brick 1B biometric collection | Separate sessions + OS keyhooks only | **Interleaved same-sitting** + **Silence-Only Control** (`50% ± 3%`) + Acoustic IPI/ECAPA option | Prevents sitting/room-noise shortcut learning and works when keyhooks are killed |
| **CR-08** | Brick 2 API & representation | Legacy `mp.solutions.face_mesh`, 16 cmds, 3D-CNN primary | MediaPipe Tasks `FaceLandmarker` (`LIVE_STREAM`/`VIDEO`), **8 cmds + `IDLE`**, **156-dim 1D-TCN primary** + 3D-CNN baseline | `mp.solutions.face_mesh` is deprecated; `assets/face_landmarker.task` verified |
| **CR-09** | Brick 2 gaze & rPPG thresholds | 5 gaze zones; `SNR < 3.5 dB` | **2 functional gaze zones** (`LOOKING_AT_KEYBOARD` suppresses vs active); exploratory rPPG (`SNR >= 3.5 dB` + blink/motion fallback) | Reduces false lip triggers during typing; acknowledges auto-exposure sensitivity |
| **CR-10** | Brick 3 stream & hardware | Linux ALSA `hdajackretask` primary; `{256, 512, 1024}` STFT | **Explicit 16 kHz mono derived stream** (`derive_16khz_mono`); USB adapter / controlled simulator primary; `{512, 1024, 2048}` STFT | Protects Brick 1 48 kHz path; avoids firmware-locked TRRS jack blockers |
| **CR-11** | Brick 4 Choice heads & Laya API | 17-option Head D; `LayaApp` snippet syntax | **All Choice heads `<= 10` options** (`6` channels, `4` domains, `9` commands); `LayaRouterAdapter` for `laya==0.5.10` (`ADR-013`) | 11+ options destabilize temperature clamping; `LayaApp` does not exist in `laya==0.5.10` |
| **CR-12** | Brick 5 scale & sparse format | Real-time 166k brain / CSR sparse / `tau=5ms` | **Live sub-connectome (`2k–5k`, `coo`)** vs **Offline full-brain (`127k–166k`)** benchmark; `V_reset=-55 mV, tau_m=10 ms` | Real-time CPU budget (`<15 ms/step`) and PyTorch CPU `coo` stability |
| **CR-13** | Brick 6 FlyGym API & Threading | Zero-arg `flygym.Simulation()`, FastAPI thread | **Process A / Process B split**; `Simulation(world=FlatGroundWorld(...))` strictly on Process B main thread | Verified `flygym 2.1.1` signature & avoids GLFW/OpenGL thread crashes |
| **CR-14** | ONNX Runtime & OpenCV packaging | Co-installed `onnxruntime` variants; duplicate OpenCV | **Exclusive `onnxruntime-directml==1.24.4`**; keep existing `.venv` OpenCV untouched until probe venv test | Prevents DirectML provider overwrite (`DmlExecutionProvider` verified) |
| **CR-15** | Unity bridge & `.exe` packaging | `bridges/unity/`, `bridges/ros2/`, PyInstaller `.exe` | **Pruned from active scope**; use `start_chimera.bat` / `start_chimera.sh` | Eliminates 30–50 hrs packaging bloat while keeping local reproducibility |
| **CR-16** | Legacy `stroke_*` mixed into shards | Implicitly mapped `<MISSING>` session to `session_1` | Preserve raw shards untouched; create **`brick1_keystrokes_v2_clean/`** filtering to v2.0 `keystroke_*` canonical 37 classes | Prevents 300 ms / non-canonical label contamination in training |
