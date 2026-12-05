# Project CHIMERA — Testing & Verification Strategy

**Runner:** Python stdlib `unittest` via `C:\Users\KIIT\Desktop\project-chimera\.venv\Scripts\python.exe` (`pytest` and `httpx` are not installed in `.venv`).

## Verification Tiers

1. **Tier 1 — Fast Contract & Unit Tests (CPU, No Mic/Camera/OpenGL):**
   - Command: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
   - Covers: Pydantic finite-number/monotonic-timestamp validation, config loading, thread caps, ONNX DirectML provider presence, Brick 1 3-ch features / Sub-Brick 1D GCC-PHAT / QWERTY beam & raw password bypass / collector alignment / clean v2 sharder, Brick 2–6 adapters, kill-switches, FSM, and mock vertical slice.
2. **Tier 2 — Opt-In FlyGym / MuJoCo Initialization & Stepping Smoke Test:**
   - Command: `$env:RUN_FLYGYM_SMOKE="1"; .\.venv\Scripts\python.exe -m unittest tests.test_bricks_2_to_6_and_vertical_slice.TestBricks2To6AndVerticalSlice.test_brick6_vnc_ipc_and_flygym_api_contract -v`
   - Isolates OpenGL/MuJoCo rendering to main thread so headless/CI-like runs stay deterministic.
3. **Tier 3 — Evaluation Suite & Reproducibility Self-Test:**
   - Command: `.\.venv\Scripts\python.exe -m core.eval_suite --self-test`
4. **Tier 4 — Hardware-in-the-Loop & Live Calibration Checks (Operator Present):**
   - Commands: `.\.venv\Scripts\python.exe scripts/check_hardware.py` and `.\.venv\Scripts\python.exe scripts/test_mic.py`
   - Validates 48 kHz stereo input gain (`0.30–0.85`, 0 clipped), webcam `640x480` capture, and `DmlExecutionProvider` warmup latencies.
5. **Tier 5 — End-to-End Dual-Process PnC & Failover Benchmarks:**
   - Tests Process A <-> Process B UDP/WS IPC, Mic/Cam kill failover (`<= 200 ms`), Bio-Freeze lockout (`<= 100 ms`), Abstention (`<= 150 ms`), and 15-min memory stability (`< 10 GB`).
