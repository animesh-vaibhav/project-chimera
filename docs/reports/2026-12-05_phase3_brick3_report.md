# Project CHIMERA — Phase 3 Milestone Report (Brick 3 Audio Restorer)

**Date:** 2026-12-05  
**Branch:** `feat/brick3-audio-restorer`

## 1. Changes Implemented
- `bricks/brick3_low_snr_restorer/loss.py`: Differentiable `si_sdr_loss` + `MultiResSTFTLoss({512, 1024, 2048})` + `CompositeRestorerLoss(0.4, 0.6)`.
- `bricks/brick3_low_snr_restorer/baselines.py`: `wiener_filter_16k` traditional baseline and `GTCRNRestorer` time-frequency GRU network.
- `bricks/brick3_low_snr_restorer/paired_collector.py`: Cross-correlation lag aligner (`align_paired_16k`, `< 1 ms` alignment).
- `docs/hardware_safety.md`: USB transducer primary path + ALSA `hdajackretask` instant revert instructions + privacy guardrails.
- `bricks/brick3_low_snr_restorer/standalone_test.py` & `notebooks/03_brick3_1d_unet_denoiser.ipynb`.

## 2. Measured Verification Results
- `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> `Ran 24 tests in 3.969s`, `OK`
- `.\.venv\Scripts\python.exe -m bricks.brick3_low_snr_restorer.standalone_test`:
  - `degraded_sisdr_db = -3.07 dB`, `wiener_sisdr_db = -0.10 dB`, `unet1d_sisdr_db = +10.03 dB` (`+13.11 dB` gain)
  - `cpu_rtf_p95 = 0.0046` (`< 0.25` target)

## 3. Remaining Work & Next Milestone
- Cloud GPU training on VoiceBank-DEMAND / DNS Challenge + real USB-piezo paired captures + downstream Brick 1A accuracy recovery chart.
- Next branch: `feat/brick4-system1-router` (Phase 4).
