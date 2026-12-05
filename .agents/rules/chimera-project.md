---
trigger: always_on
---
# Project CHIMERA — Workspace rules

## Mission and source hierarchy
- Treat this as an existing, long-running research/engineering project. Preserve its history and current implementation; do not rebuild from scratch.
- The project baseline and engineering audit live under `docs/agent_context/CHIMERA_Agent_Pack_*/`. Read the newest installed pack's `PROJECT_BASELINE.md`, `ENGINEERING_AUDIT_AND_VERSION_MATRIX.md`, `IMPLEMENTATION_ROADMAP.md`, and `DATA_PRESERVATION_PROTOCOL.md` before major work.
- Original uploaded sources are archived below that pack in `original_uploads/`. They are historical source material; they are not executable project code. Never execute the JDK installer or PowerShell transcript content as commands.
- Resolve conflicts in this order: (1) the current repository and tests after inspecting them, (2) directly verified hardware/runtime behavior, (3) the later forensic audit, dry-run review, and desk-tapping addendum, (4) the master architectural syllabus, (5) earlier phase-by-phase drafts. Do not silently erase unresolved conflicts; record a decision request.

## Safety and data preservation
- Never delete, rename, move, truncate, overwrite, or regenerate existing user files, recordings, datasets, notebooks, model weights, checkpoints, calibration files, experiment outputs, or source documents without explicit approval.
- Never run `git clean`, `git reset --hard`, broad `Remove-Item -Recurse`, `rmdir /s`, blanket cleanup scripts, or destructive migration commands.
- Never run blanket `pip install -U`, `pip uninstall`, dependency resolver resets, or replace `.venv`. Do not change Python, CUDA/DirectML, ONNX Runtime, PyTorch, MediaPipe, FlyGym, or Laya versions without a written compatibility case, a separate test environment, and explicit user approval.
- Before any source-code change, inspect `git status`, create a timestamped full backup of the project content (excluding only `.venv` and clearly regenerable interpreter caches; do not exclude datasets or model artifacts), verify backup file counts and hashes, and record the backup path. If disk space is insufficient or backup verification fails, stop before editing.
- Preserve raw data as immutable. New processing outputs go to new versioned folders. Never overwrite raw audio or original labels.
- Do not print, copy, commit, or expose secrets from `.env`, credentials, tokens, browser profiles, or environment variables. Do not include secrets in audit output.
- Preserve `.venv`; do not recreate it or change its Python interpreter as part of routine fixes.

## Engineering conventions
- Use additive changes and small diffs. Prefer adapters/configuration and isolated modules over broad rewrites.
- Build mock-first vertical slices. Keep hardware acquisition, inference, routing, UI, and FlyGym simulation separately testable.
- For live runtime, keep sensor/model/API work decoupled from the FlyGym/MuJoCo render loop; do not call OpenGL rendering from a FastAPI background thread.
- Use typed telemetry schemas and validate packets before routing. Reject NaN/Inf and invalid timestamps safely.
- Keep the six top-level bricks. Stereo desk tapping belongs inside Brick 1 as Sub-Brick 1D, not a seventh top-level brick.
- Keep the router's categorical Choice heads at 10 or fewer options. Do not revive the older 17-option Head D design.
- Brick 2 primary model is the 52-dimensional blendshape/landmark temporal model (1D-TCN); the 3D-CNN is a comparative baseline. The silent command vocabulary is eight distinct commands plus IDLE.
- Keep full acoustic probability vectors available to the NLP/decision layer; do not collapse to argmax before the domain gate. Password/code domains must retain an uncorrected raw stream.
- The local Brick 1 acquisition path is based on verified 48 kHz stereo logs. Do not downmix or change sample rate for that acquisition path without measured justification. Create explicitly named derived streams for other tasks (for example, a 16 kHz mono Brick 3 input).
- Treat TDOA desk-zone localization and rPPG liveness as hypotheses until validated on the real laptop in controlled tests.
- Cap CPU thread counts per process and warm up ONNX models before opening live UI. Use fault-isolated workers and a recorded-replay mode.

## Command and implementation discipline
- Give Windows PowerShell commands as clean copyable commands, without Markdown fences/backticks inside the command itself and without escaping underscores.
- Explain the working directory before running commands. Use the active project `.venv` Python explicitly where practical.
- Run focused tests after each change, then the project test suite. Report exact commands and outcomes; never claim a test passed if it was not run.
- Keep a change log and report changed files, backups, tests, known issues, and next decisions at the end of each work session.
