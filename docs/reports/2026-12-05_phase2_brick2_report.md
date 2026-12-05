# Project CHIMERA — Phase 2 Milestone Report (Brick 2 Visual Lip-Reading & Vitals)

**Date:** 2026-12-05  
**Branch:** `feat/brick2-visual-lipreader`

## 1. Changes Implemented
- `bricks/brick2_visual_lips_rppg/gaze_tracker.py`: 2-zone coarse gaze tracker (`LOOKING_AT_KEYBOARD` vs `CENTER`) and `eyeBlinkLeft/Right` blink liveness variance detector.
- `bricks/brick2_visual_lips_rppg/vvad.py`: Kinematic `LipVVAD` aperture-velocity trigger + 30-frame window buffer + `crop_lip_roi_96x96` grayscale CLAHE ROI extractor.
- `bricks/brick2_visual_lips_rppg/live_runner.py`: Single-pass `Brick2LivePipeline` with `LIVE_STREAM` monotonic frame drop, auto-exposure/WB lock helper, 1D-TCN inference, and exploratory POS rPPG buffer.
- `bricks/brick2_visual_lips_rppg/standalone_test.py` & `notebooks/02_brick2_blendshape_and_lip_vision.ipynb`: 9-class synthetic benchmark + cloud training notebook.

## 2. Measured Verification Results
- `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> `Ran 23 tests in 3.881s`, `OK`
- `.\.venv\Scripts\python.exe -m bricks.brick2_visual_lips_rppg.standalone_test`:
  - `synthetic_test_macro_f1 = 0.8519`, `synthetic_test_accuracy = 0.8889`
  - `tcn_cpu_p50_ms = 0.60 ms`, `tcn_cpu_p95_ms = 0.67 ms` (`< 4 ms` target)

## 3. Remaining Work & Next Milestone
- Cloud GPU training on GRID/LRW + custom 8-cmd+IDLE webcam recordings and real camera rPPG vs spoof validation.
- Next branch: `feat/brick3-audio-restorer` (Phase 3).
