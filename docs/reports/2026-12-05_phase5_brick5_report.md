# Project CHIMERA — Phase 5 Milestone Report (Brick 5 *Drosophila* Connectome SNN)

**Date:** 2026-12-05  
**Branch:** `feat/brick5-connectome-snn`

## 1. Changes Implemented
- `bricks/brick5_flybrain_snn/connectome_loader.py`: FlyWire parquet loader + structured bio-partitioned 2,400-neuron sub-connectome (`14,600` COO edges across `sensory`, `kenyon_cells`, `mbon`, `central_complex`, `descending`).
- `bricks/brick5_flybrain_snn/encoders.py`: 50 ms Poisson rate (`0–150 Hz`) and IPI temporal latency encoders.
- `bricks/brick5_flybrain_snn/dopamine_plasticity.py`: Backprop-free 3-factor `KC->MBON` eligibility trace modulated by PAM/PPL1 dopamine.
- `bricks/brick5_flybrain_snn/ablations.py`: Degree-preserving Maslov-Sneppen null rewiring + trained `MLPConnectomeBaseline` across `0.0–0.5` dropout over `10` seeds.

## 2. Measured Verification Results
- `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> `Ran 26 tests in 6.605s`, `OK`
- `.\.venv\Scripts\python.exe -m bricks.brick5_flybrain_snn.standalone_test`:
  - `live_step_p50_ms = 3.27 ms`, `live_step_p95_ms = 4.58 ms` (`< 15 ms`)
  - `dopamine_weight_delta = 0.0170`
  - `mean_diff_real_minus_null = +0.2865`, `wilcoxon_p = 1.58e-11` (`significant_p_lt_0_05 = True`)

## 3. Next Milestone
- Cut `feat/brick6-neuromechfly` (Phase 6) for Process B main-thread FlyGym 2.1.1 runner, localhost UDP IPC, custom arena, ascending feedback, and Bio-Freeze verification.
