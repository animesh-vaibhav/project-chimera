# Project CHIMERA — Dependency & Environment Audit

**Audit Date:** 2026-12-05  
**Host OS:** `Windows-11-10.0.26300-SP0` | **RAM:** `31.28 GB` (`19.59 GB` free at audit) | **GPU:** `AMD Radeon (TM) 860M Graphics` (`32.0.32029.2010`)  
**Active Interpreter:** `C:\Users\KIIT\Desktop\project-chimera\.venv\Scripts\python.exe` (`Python 3.12.10`, 64-bit)  
**Consistency Check:** `.\.venv\Scripts\python.exe -m pip check` -> `No broken requirements found.`

## 1. Installed vs. Required Compatibility Matrix

| Component | Installed Version | Required Syllabus Contract | Compatibility Status | Action Policy |
|---|---|---|---|---|
| `Python` | `3.12.10` (x64) | `>=3.12,<3.16` (FlyGym 2.1.1) | **PASS** | Preserve `.venv`; do not replace interpreter |
| `onnxruntime-directml` | `1.24.4` | Exclusive DirectML ORT wheel | **PASS** (`['DmlExecutionProvider', 'CPUExecutionProvider']`) | Never install `onnxruntime` or `onnxruntime-gpu` alongside it |
| `torch` / `torchvision` | `2.15.0+cpu` / `0.29.2` | `>=2.5.0` | **PASS (CPU)** (`cuda: False`) | Local CPU baselines + cloud T4 training |
| `snntorch` | `1.0.0` | `>=0.9.1` | **PASS** | Verified with `snntorch.Leaky` + sparse COO |
| `mediapipe` | `1.2.3` | Tasks API (`>=0.10.21`) | **PASS** (`assets/face_landmarker.task` present) | Hold at `1.2.3`; avoid `1.3.x` pre-release |
| `flygym` / `mujoco` | `2.1.1` / `3.16.0` | `flygym>=2.0.1`, `mujoco>=3.16,<3.17` | **PASS** (`Simulation(world=FlatGroundWorld(...))`) | Keep pinned; use 2.1.1 `BaseWorld` API |
| `laya` (`vegaml`) | `0.5.10` (`0.20.5`) | `>=0.5.0` | **ADAPTED** (exports `LayaRouter`, no `LayaApp`) | Wrapped behind `LayaRouterAdapter`; test `0.5.12` in probe venv only |
| `fastapi` / `uvicorn` / `pydantic` | `0.165.0` / `0.55.0` / `2.14.4` | Local WS server + Pydantic v2 | **PASS** | Keep pinned; `0.165.1` patch optional in probe venv |
| `numpy` / `scipy` / `pandas` | `2.5.5` / `1.18.1` / `3.1.2` | `numpy>=2,<3`, `scipy>=1.15,<2` | **PASS** | Keep pinned; note `fastparquet` emits `Pandas4Warning` (non-fatal) |
| `opencv-python` & `opencv-contrib-python` | Both `5.1.0.95` | Single `cv2` provider | **WARN (Dual-install)** | Leave untouched in `.venv`; test deduplication in separate probe env |
| `sounddevice` / `soundfile` / `librosa` / `pynput` | `0.5.6` / `0.14.0` / `1.0.1` / `1.8.2` | 48 kHz stereo audio & key hooks | **PASS** | Verified 48 kHz 2-ch input devices present |
| `pytest` / `httpx` | Not installed | Optional test runner | **ABSENT** | Use Python stdlib `unittest` across all tests |

## 2. Live Hardware Device Inventory (Measured)
- **Audio Capture (`sounddevice`):** `IN[15] Microphone (Realtek(R) Audio)` (`2 ch`, `48000.0 Hz`), `IN[18] Stereo Mix` (`2 ch`, `48000.0 Hz`), plus 8 additional Windows audio endpoint mappings.
- **Webcam (`cv2.CAP_DSHOW`):** Device index `0` opened at `640x480`.
- **Pinned Manifests:** [`requirements_local_py312.txt`](../requirements_local_py312.txt) (local `.venv` freeze), [`requirements_cloud_train.txt`](../requirements_cloud_train.txt) (Colab/Kaggle training).

## 3. Breaking-Change & Upgrade Warnings
1. **Never run `pip install -U` or install `laya`/`onnxruntime` blindly:** plain `onnxruntime` overwrites `onnxruntime-directml` DLLs and breaks `DmlExecutionProvider`.
2. **Laya `0.5.10 -> 0.5.12`:** Must be tested in a separate probe venv against `LayaRouterAdapter` before promoting.
3. **OpenCV dual-install:** Uninstalling one of `opencv-python` / `opencv-contrib-python` in place can strip `cv2` files; test in an isolated probe venv first.
