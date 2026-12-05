# ADR-013: Typed v2.0 Contracts, Laya 0.5.10 Adapter, FlyGym 2.1.1 World API & Shard Hygiene

- **Status:** Accepted (2026-12-05)
- **Context:** Auditing the live repository against the CHIMERA Agent Pack (`CHIMERA_Agent_Pack_20261205_221917`) and `.venv` revealed:
  1. `laya==0.5.10` exposes `Agent`, `LayaRouter`, `LayaTriage`, `decide`, and `answer_confidence` rather than the `LayaApp` decorator syntax sketched in earlier specs, while `0.5.12` exists on PyPI.
  2. `flygym==2.1.1` requires `Simulation(world=BaseWorld(...))` (e.g. `FlatGroundWorld`), not zero-arg `Simulation()`.
  3. `data/brick1_audio/slices/` contains 3,998 v2.0 250 ms `keystroke_*` slices and 338 legacy 300 ms `stroke_*` slices; `pack_shards.py` defaulted files without `session_id` to `session_1` (`train`), so existing `brick1_train_shard_*.npz` mix legacy 300 ms strokes with v2.0 captures.
  4. `core/schemas.py` lacked finite-number (`NaN`/`Inf`) and timestamp validation, and Brick 2–6 had placeholder `__init__.py` modules only.
- **Decision:**
  1. Enforce strict finite-number (`NaN`/`Inf` rejection), non-negative timestamp, and `<=10` choice-head limits in `core/schemas.py` and `core/config.py`.
  2. Keep `laya==0.5.10` pinned in `.venv` behind `bricks/brick4_laya_router/router.py` (`LayaRouterAdapter`) with deterministic calibrated fallback for mock/offline execution; evaluate `0.5.12` only in an isolated probe environment.
  3. Keep `flygym==2.1.1` pinned and construct worlds via `flygym.compose.world.FlatGroundWorld` inside `bricks/brick6_neuromechfly/sim_bridge.py`, isolated on Process B's main thread.
  4. Keep Brick 3 explicitly parameterized at `16000 Hz` mono as a named derived stream (`derive_16khz_mono`) separate from Brick 1's `48000 Hz` stereo capture.
  5. Preserve all existing `data/` files and shards untouched; add explicit provenance/session validation helpers (`audit_brick1_provenance`) without mutating historical artifacts.
