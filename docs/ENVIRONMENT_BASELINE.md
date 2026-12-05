# Project CHIMERA — Verified Environment Baseline

**Verified:** 2026-12-05 on Windows 11 (`Windows-11-10.0.26300-SP0`)  
**Interpreter:** `C:\Users\KIIT\Desktop\project-chimera\.venv\Scripts\python.exe` (`Python 3.12.10`, 64-bit)  
**Consistency check:** `python -m pip check` -> `No broken requirements found.`

## Active Runtime Stack (Preserved Untouched)

| Component | Observed Version | Status / Notes |
|---|---|---|
| Python | `3.12.10` (x64) | Satisfies `flygym 2.1.1` (`>=3.12,<3.16`); preserve `.venv` |
| `onnxruntime-directml` | `1.24.4` | Exclusive ORT install; providers: `['DmlExecutionProvider', 'CPUExecutionProvider']` |
| `onnxruntime` / `onnxruntime-gpu` | Not installed | Intentionally absent to prevent DLL/provider conflicts |
| `flygym` / `mujoco` | `2.1.1` / `3.16.0` | `Simulation(world=BaseWorld)` verified (`FlatGroundWorld` in `flygym.compose.world`) |
| `mediapipe` | `1.2.3` | Tasks API `FaceLandmarker` + `assets/face_landmarker.task` (hold vs 1.3.x pre-release) |
| `laya` / `vegaml` | `0.5.10` / `0.20.5` | Exports `Agent`, `LayaRouter`, `LayaTriage`, `decide`, `answer_confidence` |
| `torch` / `torchvision` / `snntorch` | `2.15.0` / `0.29.2` / `1.0.0` | CPU verified locally; heavier training runs in cloud GPU notebooks |
| `opencv-python` & `opencv-contrib-python` | Both `5.1.0.95` | Dual-install left untouched; deduplication should be tested in a separate probe env |
| `numpy` / `scipy` / `pandas` | `2.5.5` / `1.18.1` / `3.1.2` | Current baseline (`requirements_local_py312.txt`) |
| `fastapi` / `uvicorn` / `websockets` / `pydantic` | `0.165.0` / `0.55.0` / `17.4` / `2.14.4` | `fastapi.testclient` available; `pytest`/`httpx` not installed (tests use stdlib `unittest`) |
| `sounddevice` / `soundfile` / `librosa` / `pynput` | `0.5.6` / `0.14.0` / `1.0.1` / `1.8.2` | 48 kHz stereo audio & keyboard hooks |

## Upgrade Candidates (Require Separate Probe Environment)

- `laya` `0.5.10` -> `0.5.12`: review API changes (`Agent`, `LayaRouter`, `decide`) against `LayaRouterAdapter` in a probe venv before upgrading.
- `fastapi` `0.165.0` -> `0.165.1`: low-risk patch candidate; probe before promoting.
- `opencv-python` + `opencv-contrib-python`: test keeping only the single OpenCV distribution required by `mediapipe` in a clean probe env.
- `mediapipe` `1.2.3`: hold until `1.3.x` exits pre-release and passes `FaceLandmarker` tests.

See [`requirements_local_py312.txt`](../requirements_local_py312.txt) for the full pinned `pip freeze` snapshot and [`docs/agent_context/CHIMERA_Agent_Pack_20261205_221917/ENGINEERING_AUDIT_AND_VERSION_MATRIX.md`](agent_context/CHIMERA_Agent_Pack_20261205_221917/ENGINEERING_AUDIT_AND_VERSION_MATRIX.md) for full provenance.
