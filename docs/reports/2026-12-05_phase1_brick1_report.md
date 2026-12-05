# Project CHIMERA — Phase 1 Milestone Report (Brick 1 + Sub-Brick 1D)

**Date:** 2026-12-05  
**Branch:** `feat/brick1-acoustic-key-id`

## 1. Changes Implemented
- **Collector Alignment Fix (`bricks/brick1_acoustic_key_id/collector.py`):** `_on_press()` now snapshots `press_write_idx` under lock, and `extract_250ms_slice()` anchors its search window to `[-15 ms, +45 ms]` around `press_write_idx` (`COLLECTOR_V2_SELF_TEST_PASS | peak_idx=1496 | lag=-3.00 samples`).
- **Clean Versioned Sharding (`bricks/brick1_acoustic_key_id/pack_shards.py` + `features.py`):** Refactored single-mode extraction (`extract_single_feature_3ch`) and added `--clean-v2-only`, building `data/shards/brick1_keystrokes_v2_clean/` (`3,994` clean v2.0 samples: `train=1657`, `val=1033`, `test=1304`; excluded `338` legacy `stroke_*` and `4` duplicates) without modifying original slices or legacy shards.
- **Brick 1A/1B Models & Privacy Shield (`models.py`, `privacy_shield.py`, `standalone_test.py`):** Implemented `KeystrokeResNet18`, `KeystrokeCoAtNetLite`, `ECAPATDNNEmbedder` (128-D L2-normalized), `batch_hard_triplet_loss(margin=0.20)`, `AcousticPrivacyShield`, and `notebooks/00..01`.

## 2. Measured Baseline & Verification Results
- `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> `Ran 21 tests in 3.909s`, `OK`
- `.\.venv\Scripts\python.exe -m bricks.brick1_acoustic_key_id.standalone_test --epochs 3` on `data/shards/brick1_keystrokes_v2_clean`:
  - `test_accuracy = 0.125`, `test_top3_accuracy = 0.2163`, `test_macro_f1 = 0.0087`, `test_ece_10bin = 0.3340`
  - **Silence-Only Negative Control (`100` pairs):** `accuracy = 0.47`, `roc_auc = 0.5134`, `within_chance_band = True`
  - **Privacy Shield (`vol=0.25`):** `snr_db = 11.67 dB`

## 3. Remaining Work & Next Phase
- Multi-epoch cloud training (`notebooks/01_brick1_acoustic_cnn_and_triplet.ipynb`) on `v2_clean` + newly anchored captures + KAD + interleaved multi-user data (`>= 3` impostors) and FP32/INT8 ONNX export.
- Controlled hard-negative evaluation for Sub-Brick 1D (`desk_tap.py`).
- Next branch: `feat/brick2-visual-lipreader` (Phase 2).
