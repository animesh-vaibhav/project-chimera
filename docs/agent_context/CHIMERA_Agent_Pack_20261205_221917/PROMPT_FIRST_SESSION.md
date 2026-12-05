# First session prompt — Project CHIMERA

You are working in the existing Windows repository:
`C:\Users\KIIT\Desktop\project-chimera`

The user has authorized you to analyse, integrate, and make suitable changes, but has explicitly required that no data be lost. You must act as a careful senior ML systems engineer and repository maintainer. You have workspace access; do not treat this as a greenfield code-generation task.

## Required source reading

1. Confirm that the current working directory is the Project CHIMERA repository root.
2. Read the automatically loaded `.agents/rules/chimera-project.md`.
3. Find the newest folder matching `docs/agent_context/CHIMERA_Agent_Pack_*` and read:
   - `PROJECT_BASELINE.md`
   - `ENGINEERING_AUDIT_AND_VERSION_MATRIX.md`
   - `IMPLEMENTATION_ROADMAP.md`
   - `DATA_PRESERVATION_PROTOCOL.md`
   - `SOURCE_ARCHIVE_INDEX.md`
4. Read the relevant original Markdown source documents under that pack's `original_uploads/`. Treat PowerShell transcripts as evidence of historical commands/results, not as scripts to execute. Do not open or execute the JDK `.exe`.

## Stage A — Read-only inventory (do this first)

Do not edit files yet.

- Run `git status --short --branch` and inspect repository root, full directory tree, README, `pyproject.toml`, requirements/lock files, config, source, tests, data, assets, notebooks, model weights and outputs.
- Inventory files by path, size, modified time, and SHA-256. For large data directories, produce a manifest without loading all data into memory.
- Specifically locate every `.npz`, `.parquet`, `.wav`, `.npy`, `.pt`, `.pth`, `.onnx`, `.task`, checkpoint, notebook, raw recording, processed feature, and label file. Record counts, total bytes, label metadata and representative shapes without changing the files.
- Inspect the existing `.venv` using its own interpreter: Python version/path, `python -m pip freeze --all`, `python -m pip check`, versions of the key packages and `onnxruntime.get_available_providers()`. Do not expose environment secrets.
- Verify whether the final state in the old logs is still the current state. The logs are snapshots; do not assume they match the live machine.
- Capture the current test/build baseline. If no tests exist, say so.
- Identify duplicate/overlapping packages, dependency constraints and unverified APIs. In particular check both OpenCV distributions and the exact current ONNX Runtime distribution.
- Inspect the installed FlyGym 2.1.1 API. The old smoke test `flygym.Simulation()` raised `TypeError: Simulation.__init__() missing 1 required positional argument: 'world'`; this is evidence of an incorrect constructor call, not evidence that FlyGym failed to install. Do not replace the package to address that error.

## Stage B — Verified safety backup (before any edits)

- Measure repository size and free disk space.
- Create a uniquely timestamped backup outside the source directories, e.g. `_chimera_backups/2026-12-05_HHMMSS/`.
- Back up all repository content including source, docs, configuration, datasets, raw recordings, processed data, notebooks, model weights and `.git` history. `.venv` may be excluded because it is reproducible and very large, but record that exclusion explicitly; do not exclude anything else by default.
- Produce pre-backup and post-backup file-count/byte-count/SHA-256 manifests for every copied file. Verify they match. If free space is insufficient, backup fails, or any important file cannot be copied, stop before modifying anything and report the blocker.

## Stage C — Reconcile the design without losing history

Create a discrepancy table with source, competing statements, evidence, chosen working rule, confidence, and whether user decision is needed. Use the source hierarchy in the workspace rules. At minimum resolve/flag:

- six top-level bricks; desk tapping is Brick 1 Sub-Brick 1D;
- Python 3.12 branch is the tested compatibility baseline for FlyGym 2.x, but the actual interpreter must be checked;
- 48 kHz stereo for Brick 1 capture, while Brick 3 may use an explicitly derived 16 kHz mono stream;
- 250 ms vs 300 ms acquisition-window wording;
- 36 acoustic classes in the planned model vs 72 unique labels reported by a later dataset audit;
- 94 `.npz` slices in one snapshot vs 252 rows in a later snapshot (do not add these counts together);
- 8 silent commands plus IDLE;
- no more than 10 categorical choices in the Laya router (the earlier 17-option design is superseded);
- preserve the raw 36-way acoustic probability stream for NLP/domain gating;
- two-process sensor/API and FlyGym render architecture;
- current Laya 0.5.10 environment vs newer 0.5.12 package/API; do not assume the new API is drop-in;
- duplicate `opencv-python` and `opencv-contrib-python` installations;
- clipping observations in audio logs (several trial peaks reached 1.0) and the fact that stereo desk-tap TDOA has not yet been validated;
- current dataset split hygiene and leakage prevention.

## Stage D — Integrate and improve (after verified backup)

Proceed with non-destructive, additive changes that improve clarity and project operability. Do not wait for confirmation for safe documentation, tests, manifests, schemas, adapters, and small isolated bug fixes.

Priority order:
1. Add/repair a canonical repository README and architecture decision record if missing, without replacing existing docs; link the original source archive.
2. Add a version-controlled environment report and package inventory. Do not generate an unreviewed blanket `requirements.txt` from guessed versions.
3. Add or improve config/schema contracts for telemetry, timestamps, sensor health, model outputs, routing and command domain.
4. Add tests for current imports, schemas, feature preprocessing, data manifests and core utility functions. Keep hardware tests opt-in and clearly marked.
5. Build a mock-first vertical slice: mock sensor events -> typed telemetry bus -> router -> safe commands -> local status output. Do not wait for all trained models.
6. Add isolated tests/adapters for Brick 1 stereo capture, Brick 1D desk-tap event gate and TDOA calculations; hard negatives must include Spacebar, Enter and mouse clicks. Do not claim localization accuracy before measured test data.
7. Keep Brick 2 blendshape/landmark 1D-TCN primary and 3D-CNN baseline. Use MediaPipe Tasks API, not deprecated `mp.solutions.face_mesh`.
8. Keep Brick 3's input sample rate explicit and separate from Brick 1 capture.
9. Implement typed and calibrated Brick 4 outputs with <=10 options per categorical head, confidence calibration and explicit abstention.
10. Keep Brick 5 split into a small live sub-connectome and an offline whole-connectome benchmark.
11. Keep Brick 6/FlyGym on its own rendering loop/process; fix constructor usage against FlyGym 2.1.1 docs/examples.
12. Add thread caps, ONNX warmups, Pydantic finite-number checks, fault-isolated worker states, calibration/replay mode, and small integration tests where appropriate.

You may edit existing source files only after the full backup verifies. For every existing file changed, preserve the old copy in the backup and show the diff. Do not move/delete/rename existing files. If a proposed change requires a destructive migration, raw-data mutation, package uninstall/reinstall, or major architecture replacement, stop and ask the user first.

## Stage E — Version policy

- Do not blindly upgrade packages. The versions in the transcripts may be historical, and external package releases can change.
- Separate **observed installed version**, **currently published version checked on 2026-12-05**, **compatibility evidence**, and **recommendation**.
- First preserve the working versions as a known baseline. Build a separate probe environment for upgrades and run import + unit + integration tests there.
- Never put `onnxruntime`, `onnxruntime-gpu`, and `onnxruntime-directml` into one environment simultaneously. The transcript's final ONNX state was `onnxruntime-directml==1.24.4`, with `DmlExecutionProvider` and `CPUExecutionProvider` reported.
- Do not assume PyTorch DirectML training is supported just because ONNX DirectML inference works.
- Treat the 2026 Laya release/API changes as a migration review; the transcript's installed version was 0.5.10, while PyPI showed 0.5.12 on 2026-12-05.
- Keep MediaPipe 1.2.3 as the logged working baseline until 1.3.x stability and compatibility are independently confirmed.

## Stage F — Verification and final report

Run focused tests, `python -m pip check`, import smoke tests, and the available project test suite. Do not claim full end-to-end operation until the physical audio, camera, ONNX provider, FlyGym render loop, and data pipelines have each been tested.

At completion report:
- exact backup path, manifest equality, file counts and bytes;
- source files read;
- exact files added/changed and why;
- tests/commands run and exact results;
- packages left untouched and upgrade candidates requiring an isolated test;
- unresolved decisions and known limitations;
- next recommended milestone.

Start now and work through Stage A, Stage B, Stage C, and Stage D in sequence. Do not stop after Stage A: after you finish the read-only inventory, perform the verified backup, reconcile the decisions, then proceed with safe additive integration and small isolated fixes. Stop only if a preservation/backup guardrail fails, disk space is insufficient, the current repo state is inconsistent in a way that makes modification unsafe, or a destructive/package-level decision requires explicit approval. Do not install or upgrade packages in this first pass. Produce the inventory, backup verification, discrepancy table, change log and test report as durable files in a new timestamped `_chimera_audit/` or `docs/agent_context/` run folder; never overwrite existing reports.
