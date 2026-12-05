# Project CHIMERA — Engineering audit and version matrix

**Audit date:** 2026-12-05  
**Evidence:** user-provided Master Engineering Syllabus, Phase 0–3 manual, Phase 4–9 continuation, forensic audit, end-to-end dry run, stereo desk-tapping/NLP addendum and PowerShell transcripts. External package pages checked on 2026-12-05; links are at the end.

## Executive assessment

The uploaded project materials describe a coherent research direction but are not yet a reproducible repository specification. Some documents are early drafts; later audits and logs introduce important changes. The environment has progressed well beyond an empty setup: the logs show successful imports for the principal packages, a MediaPipe FaceLandmarker smoke test, an SNN LIF smoke test, a FlyGym 2.1.1 installation, and a final ONNX DirectML provider check. However, **successful imports are not an end-to-end system test**. The actual current machine state must be re-measured.

Most important: avoid a destructive package refresh. The current installed package set is fairly recent and was explicitly smoke-tested in the logs. First establish the live baseline with `pip freeze`, `pip check`, package import/API tests, project tests and dataset manifests. Only then trial upgrades in a separate environment.

## Historical observed versions from terminal transcripts

These versions are what the uploaded logs recorded, not a live query of the current PC. The active local environment may have changed since the log was created.

| Component | Version recorded in logs | Evidence/status | Recommendation |
|---|---:|---|---|
| Python | 3.12.10, 64-bit | Interpreter path under project `.venv` recorded. | Preserve current interpreter while validating dependency compatibility. Python 3.12.16 is now a source-only security release; Python.org says 3.12.10 was the last full 3.12 bug-fix release with Windows installers. Plan a separate supported-runtime probe rather than trying to in-place upgrade 3.12.10. |
| pip / setuptools / wheel | 26.3 / 84.2.1 / 0.48.0 | Installation log shows successful update. | No urgent change; confirm with current `pip --version` / `pip show`. |
| NumPy / SciPy / pandas | 2.5.5 / 1.18.1 / 3.1.2 | Installed successfully; these were also the current stable PyPI releases checked on 2026-12-05. | Already current in the transcript; keep as baseline until `pip check` and model tests prove compatibility. |
| PyYAML / fastparquet | 6.0.4 / 2026.11.0 | Installed successfully. | Preserve; validate parquet read/write in the actual project. |
| scikit-learn / matplotlib / seaborn | 1.9.1 / 3.11.2 / 0.13.2 | Installed successfully; scikit-learn 1.9.1 and matplotlib 3.11.2 were current stable releases checked on 2026-12-05. | Already current in the transcript; do not take prerelease ML/scientific dependencies without tests. |
| Pydantic | 2.14.4 | Installed successfully; current release checked on 2026-12-05. | Already current in the transcript; keep v2 schema style consistent; validate finite numbers and strict telemetry payloads. |
| sounddevice / librosa / pynput / soundfile | 0.5.6 / 1.0.1 / 1.8.2 / 0.14.0 | Installed successfully; audio device query was attempted. | Validate device enumeration, stereo format, loopback/noise conditions, callback overrun and permissions on live PC. |
| OpenCV distributions | `opencv-python` 5.1.0.95 **and** `opencv-contrib-python` 5.1.0.95 | Both appeared in pip install logs; `cv2` import worked. | Potential packaging collision because both distributions provide `cv2`. Do not uninstall in place. Inventory current `pip show` and test a clean probe environment with only the distribution required by MediaPipe. |
| MediaPipe | 1.2.3 | FaceLandmarker Tasks API initialized and reported 52 blendshapes. | Preserve this tested baseline. PyPI showed 1.3.0 on Dec 3, 2026, but it was identified as an alpha/pre-release in the review; do not promote it without API/stability tests. |
| PyTorch / torchvision / snnTorch | 2.15.0 / 0.29.2 / 1.0.0 | Installed; `snntorch.Leaky` smoke test passed. PyTorch 2.15.0 was the current release checked on 2026-12-05. | Already current in the transcript; validate exact installed builds and CPU behaviour. Do not infer AMD GPU training support from ONNX DirectML support. |
| Laya | 0.5.10 | Import succeeded; module export list included `Agent`, `DecisionResult`, etc. | **Migration candidate, not a blind patch.** PyPI 0.5.12 was published Dec 2, 2026 and its quickstart/API has evolved. The older syllabus' `LayaApp`/typed-head examples may not match the installed/current API. Build a thin adapter against the exact pinned API and test calibration semantics. |
| FastAPI / Uvicorn / websockets | 0.165.0 / 0.55.0 / 17.4 | Installed and imported. | FastAPI 0.165.1 was published Dec 3, 2026; test the patch update in a probe environment. Not a blocker to architecture work. |
| FlyGym / MuJoCo | 2.1.1 / 3.16.0 | Both installed in a later log. | Keep version; constructor/API must be used correctly. FlyGym 2.x has an API redesign compared with older versions. |
| ONNX Runtime | final state `onnxruntime-directml` 1.24.4 | Final provider check printed `['DmlExecutionProvider', 'CPUExecutionProvider']`; pip list showed only `onnxruntime-directml`. | Preserve exactly one runtime package in the environment. Do not install `onnxruntime`, `onnxruntime-gpu` and `onnxruntime-directml` together. The logs show the user tried all three and then explicitly uninstalled all before reinstalling DirectML. |
| Laya optional ORT | Not proven | No validated Laya ONNX adapter/model was shown in the uploads. | Verify whether Laya uses its own runtime/provider or downloads models; do not assume the project is already using ONNX for Laya. |
| JDK | Installer for Oracle JDK 27, Windows x64, 187.59 MB | The uploaded executable SHA-256 matches Oracle's published checksum recorded in this pack. | Not needed by the Python-first CHIMERA core. JDK 27 is the latest feature release, not LTS; JDK 25 is Oracle's LTS. Do not execute this installer as part of setup unless a separately identified tool requires Java. |

### Key package compatibility observations

- The transcript shows FlyGym 2.1.1 depends on `mujoco>=3.16,<3.17`, Python `>=3.12,<3.16`, NumPy `>=2,<3`, SciPy `>=1.15,<2`, plus its visualisation dependencies. The logged Python 3.12.10 / NumPy 2.5.5 / SciPy 1.18.1 satisfy these declared ranges.
- The FlyGym import worked. Calling `flygym.Simulation()` failed with `TypeError: Simulation.__init__() missing 1 required positional argument: 'world'`. That is a wrong/incomplete constructor call, not an install failure. Read FlyGym 2.1.1 examples/API and instantiate a proper world; do not downgrade FlyGym to hide the error.
- The pip transcript shows `laya==0.5.10`, then `fastapi==0.165.0`. Current PyPI pages showed Laya 0.5.12 (Dec 2) and FastAPI 0.165.1 (Dec 3). These are upgrade candidates only after confirming API compatibility and tests.
- The final ONNX DirectML provider result is strong evidence that the DirectML binary loaded. It does not by itself prove that a particular ONNX model runs correctly or that the AMD iGPU is used efficiently. Test a representative model and log actual provider assignment/latency.
- Do not equate `onnxruntime-gpu`'s CUDA provider listing with AMD support. The log briefly showed CUDA/TensorRT providers after installing `onnxruntime-gpu`, then removed that package. The final state reverted to DirectML + CPU.
- Torch 2.15.0 installed as a Windows CPython 3.12 wheel in the log. Local CPU model training is a reasonable first baseline; use cloud T4 for heavier training unless the exact AMD training backend is tested and supported.

## Critical architecture findings

### 1. Conflicting router schema

One older Phase 4 section assigns 17 resolved-command options and suggests a threshold of fewer than 20. Later forensic audit says Laya Choice heads with 11 or more targets create inconsistent temperature-clamping dynamics and mandates <=10 choices. **Adopt <=10**. Represent the command vocabulary with a small fixed label set; split decision heads if a domain needs more labels. Never keep the 17-class head because it was in an earlier draft.

### 2. Acoustic target-count mismatch

The intended acoustic key model is described as 36 letters+digits. A later dataset audit transcript reports `Total Slices: 252 | Unique Classes: 72`. The 72 classes may contain special keys or split labels such as `Key.space`; do not assume they are valid 36-way training targets. Inventory the parquet and `.npz` files and derive a deliberate mapping. Preserve original labels in a raw field and build a versioned target mapping; never rewrite the raw metadata in place.

### 3. Dataset count snapshots are inconsistent

One transcript reports 46 clean strokes and 94 `.npz` slices. A later separate transcript reports 252 slices/rows. They are snapshots from different points, not additive batches. Use current filesystem manifests as the source of truth. Check duplicate IDs, missing files, label coverage, recording-session IDs, clipping flags and metadata-to-file referential integrity.

### 4. Audio acquisition and clipping

Observed Brick 1 capture is 48 kHz stereo with 300 ms windows (50 ms pre / 250 ms post), 100 Hz high-pass and clipping rejection at >=0.995. The desk-tap addendum discusses 250 ms stereo slices. Reconcile windowing via an explicit config version and performance comparison. The latest hardware test log includes several peaks of 1.0, so clipping remains a data-quality issue. Test microphone gain and raw waveform saturation with a measured calibration; do not infer success from one good peak. Preserve stereo channels for TDOA and channel-level features.

### 5. Desk-tap feature is unvalidated

The addendum proposes GCC-PHAT/TDOA, inter-channel level difference and a 3-class event gate (`KEYSTROKE`, `DESK_TAP`, `AMBIENT_THUD`). This is architecturally reasonable but is not validated by the uploaded logs. Collect controlled left/center/right taps, Spacebar/Enter/mouse-click hard negatives and continuous typing. Report macro-F1, false triggers per minute, latency and TDOA lag distributions. Use `ABSTAIN`/drop behaviour when localization is uncertain.

### 6. Brick 2 data scale and liveness

The later audit correctly reduces the command vocabulary to eight distinct visemes plus IDLE and makes the blendshape/landmark 1D temporal model primary; a 3D-CNN on limited clips is a baseline only. Camera auto-exposure and white-balance changes can swamp subtle rPPG colour variation. rPPG is exploratory and must not be described as robust anti-spoof verification without controlled testing. Use live-stream timestamps and drop old frames rather than building unbounded latency queues.

### 7. FlyGym render threading

Do not render MuJoCo/OpenGL from a FastAPI background thread. Separate process/thread ownership for rendering. Run the simulation on the required main thread and communicate through a bounded local IPC queue. Include timeouts, stale-command handling and safe stop/freeze state.

### 8. SNN scale

Do not attempt the full 127k–166k neuron connectome in the live loop. Use a 2k–5k live sub-connectome with measured update latency; run the full network offline for topology/ablation research.

### 9. Dataset leakage and evaluation

Split by recording session/date/operator as well as by raw file, avoid augmentation leakage across train/test, and interleave genuine/impostor recordings in the same physical setting. Maintain a silence-only negative control for typing/identity experiments. Report macro-F1, per-class metrics, confusion matrices, calibration, false-trigger rates, latency percentiles and abstention coverage—not just accuracy.

### 10. Mock-first integration

Build a small end-to-end path using mock sensors before training every brick. This exposes schema, routing, UI, process and failure-recovery defects early and makes a reliable interview demo possible.

## Upgrade policy and current checks

The version table in `PROJECT_BASELINE.md` records observed versions. This matrix distinguishes package freshness from project suitability:

| Package/area | Current fact checked 2026-12-05 | Action |
|---|---|---|
| Python 3.12 | Python 3.12.16 is a source-only security release; Python 3.12.10 was the last full bugfix Windows installer in the 3.12 series. | Do not expect `pip` to update Python itself. Keep current interpreter until a side-by-side runtime probe confirms all core libraries. |
| FlyGym | 2.1.1 released Oct 24, 2026; requires Python >=3.12,<3.16. | Current log already installed 2.1.1. Fix constructor/API usage, not the package version. |
| MediaPipe | Log shows 1.2.3. 1.3.0 appeared Dec 3, 2026 as an alpha/pre-release in the review. | Hold at 1.2.3 until 1.3.x stable and benchmarked. |
| ONNX Runtime | `onnxruntime` 1.32.0 published Nov 13, 2026; `onnxruntime-directml` 1.24.4 has Windows CPython 3.12 wheel. | Keep DirectML 1.24.4 as the verified Windows AMD candidate. Install exactly one runtime package per environment. |
| Laya | 0.5.12 published Dec 2, 2026 (PyPI); log shows 0.5.10. | Create a compatibility adapter/migration test before upgrading. API examples have evolved. |
| FastAPI | 0.165.1 published Dec 3, 2026; log shows 0.165.0. | Low-risk patch candidate for isolated test, not a mandatory immediate upgrade. |
| PyTorch | 2.15.0 published Oct 28, 2026; log shows 2.15.0, torchvision 0.29.2. | Already current in logs. Test CPU path and dependency consistency. |
| JDK | Oracle lists JDK 27.0.1.1 as latest feature release and JDK 25 as latest LTS; uploaded installer hash matches the Oracle x64 installer listing. | Optional only; not part of Python core. Keep archived, do not run automatically. |

## JDK installer integrity

Uploaded file: `jdk-27_windows-x64_bin.exe` (196,703,408 bytes). SHA-256: `fd7918a68ffdce07a974015afebb4d8381ac0b338913640c9301b342ebdb4868`. This matches the Oracle download checksum checked for the JDK 27 Windows x64 installer. JDK 27 is not LTS; Oracle lists JDK 25 as the latest LTS on the audit date. Do not install unless a Java-dependent tool is identified and required.

## Sources checked on 2026-12-05

- Python 3.12.16 release/lifecycle (security-only, no installers): https://www.python.org/downloads/release/python-31216/
- Python Windows releases: https://www.python.org/getit/windows/
- FlyGym 2.1.1 PyPI metadata and Python range: https://pypi.org/project/flygym/2.1.1/
- MediaPipe PyPI: https://pypi.org/project/mediapipe/
- ONNX Runtime 1.32.0: https://pypi.org/project/onnxruntime/1.32.0/
- ONNX Runtime DirectML: https://pypi.org/project/onnxruntime-directml/
- Laya 0.5.12: https://pypi.org/project/laya/0.5.12/
- FastAPI 0.165.1: https://pypi.org/project/fastapi/0.165.1/
- PyTorch 2.15.0: https://pypi.org/project/torch/2.15.0/
- Oracle JDK downloads: https://www.oracle.com/java/technologies/downloads/
- Oracle JDK 27 Windows x64 installer checksum: https://download.oracle.com/java/27/latest/jdk-27_windows-x64_bin.exe.sha256
