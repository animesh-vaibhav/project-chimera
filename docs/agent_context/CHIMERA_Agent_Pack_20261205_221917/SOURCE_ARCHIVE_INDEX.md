# Source archive index

All 13 uploaded source files are archived byte-for-byte in `original_uploads/`. Original names are preserved, including similar or repeated PowerShell transcript filenames. `SHA256SUMS.txt` records original file sizes and SHA-256 hashes. The JDK executable is retained but must not be executed automatically.

## Markdown specifications and addenda

| Original archived filename | Role / content |
|---|---|
| `Project CHIMERA_ Master Engineering Syllabus & Architectural Specification.md` | Main architecture: philosophy, runtime, six bricks, datasets, validation and later extensions. |
| `Save this and and the previous one answer for eac....md` | Phase 0–3 reconstruction manual: setup, data acquisition and early Brick 1–3 plans. |
| `CONTINUE.md` | Phase 4–9 continuation: Laya router, connectome SNN, FlyGym, failover, packaging and interview playbook. |
| `SO AUDIT THIS AND EXPLAIN WJHAT THIS DOES. FULL C....md` | Forensic audit, flaws, upgrades, evaluation and corrected structure. |
| `DRY RUN IN YOURSELF WHAT PROBLEMS OCCUR WHAT UPGR....md` | End-to-end failure-mode dry run and mock-first improvements. |
| `so the syllabus . the project we are making i thi....md` | Desk-tap Sub-Brick 1D, 2-stage acoustic event gate, TDOA, NLP probability flow and recording notes. |

## PowerShell logs

| Original archived filename | Recorded role |
|---|---|
| `Windows PowerShell.txt` | Longest/latest setup transcript: installs/import checks, FlyGym 2.1.1/MuJoCo 3.16.0, Laya 0.5.10, ONNX DirectML selection, FaceLandmarker test. |
| `chimeraWindows PowerShell.txt` | Similar installation snapshot with package install steps and dataset audit. |
| `Windows Powe4rShell.txt` | Additional environment and acquisition transcript. |
| `Wind5ows PowerShell.txt` | Earlier environment/acquisition transcript. |
| `3Windows PowerShell.txt` | Recorder creation and 94-slice snapshot. |
| `Windows  2PowerShell.txt` | Short recorder initialization transcript. |

## JDK installer

`jdk-27_windows-x64_bin.exe` is preserved. Its SHA-256 is recorded. It is not needed for the Python-first CHIMERA runtime unless a separately identified tool requires Java.

## Evidence limitations

These uploads are a knowledge and terminal-history bundle, not a full project backup. They do not include the repository's current `.py` files, `.venv`, raw `.npz` data, parquet metadata, trained model artifacts, or current webcam/audio data. Those must be inventoried on the user's machine before any modifications.
