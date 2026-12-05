# Project CHIMERA — Data preservation protocol

The user explicitly requires that no project data be lost. This protocol is mandatory before edits, migrations, data cleaning, refactoring or package operations.

## Protected material

Treat these as immutable inputs unless the user explicitly approves otherwise:
- raw audio, video, microphone captures and keystroke recordings;
- `.npz`, `.npy`, `.wav`, `.flac`, `.parquet`, `.csv`, `.jsonl` and metadata/label tables;
- original datasets and downloaded source corpora;
- `.task`, `.onnx`, `.pt`, `.pth`, checkpoints, model exports and pretrained weights;
- notebooks, experiments, plots, calibration files and evaluation results;
- original specifications, old drafts, source citations, README/history, `.git` history and user-created scripts.

## Mandatory procedure before modifications

1. Confirm repository root and current git status. Do not stage/commit secrets.
2. Compute total file count and bytes; inspect free space.
3. Create timestamped backup outside the source subtree. Include all content except `.venv` and clearly regenerable interpreter caches; include `.git` and all data/model artefacts.
4. Write a SHA-256 manifest of source files and backup copies.
5. Verify identical relative paths, sizes and SHA-256 hashes. Report any access-denied, locked or skipped file.
6. Only then edit. Preserve previous versions of changed files in the backup. Produce a patch/diff for each edit.
7. New data processing must write to new versioned paths; never modify raw files in place.
8. Never delete/rename/move original files as part of routine cleanup. A future clean-up can be proposed in a separate table and executed only after explicit approval.

## Prohibited operations without explicit user approval

- `git clean`, `git reset --hard`, broad recursive deletion, mass file replacement or directory restructuring;
- deleting duplicate files merely because names look similar;
- uninstalling packages from the active `.venv`, replacing the environment, or changing interpreter/driver versions;
- overwriting a dataset, labels file, notebook, checkpoint or model weights;
- re-running acquisition/training in a way that writes into an existing output directory;
- removing an old spec because a newer spec appears to supersede it.

## Data manifest minimum fields

`relative_path`, `size_bytes`, `sha256`, `modified_utc`, `file_type`, `role`, `source_session` (when known), `protected` boolean, `backup_relative_path`, `backup_hash_verified`.

## Recovery requirements

A backup is valid only when every copied file matches its source hash. An incomplete backup is not a safety net. Do not start changes if the verification report contains missing files or mismatched hashes. For an item that is too large to duplicate, stop and ask the user for an explicit alternative backup strategy.
