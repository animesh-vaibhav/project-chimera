# Project CHIMERA — Safe integration roadmap

This roadmap is a sequence of measurable gates, not a promise that every subsystem is already implemented.

## Gate 0 — Preserve and establish truth

**Deliverables:** full verified repository backup, checksums, git state, environment report, package consistency report, dataset inventory and current test baseline.

**Pass conditions:** all non-reproducible files backed up and hashes verified; exact `.venv` Python path and dependency state captured; no unresolved mystery about current `.npz`/metadata/model counts. If backup verification fails, stop here.

## Gate 1 — Repository map and contracts

**Deliverables:** canonical README, component map, architecture decision records, `config/` schema, Pydantic telemetry contract, event names, error states, version inventory.

**Pass conditions:** every existing module has an owner, entrypoint, inputs/outputs, test command and status. No duplicate or shadow module names. New docs point to original source archive rather than replacing it.

## Gate 2 — Mock-first end-to-end vertical slice

**Deliverables:** mock sensors, telemetry bus, rule-based/mock router, command output, basic local status dashboard/replay.

**Pass conditions:** no camera/mic required to run; deterministic test vectors; sensor failure can be simulated; stale/invalid telemetry produces abstention or safe stop; no busy-loop or unbounded queue.

## Gate 3 — Brick 1 acquisition and classifier baseline

**Deliverables:** 48 kHz stereo capture configuration, event alignment, immutable raw data, label map, versioned features, baseline classifier and per-class report.

**Pass conditions:** channel count and sample rate verified on live hardware; clipping rate measured; no train/test recording-session leakage; 36-vs-72 label decision documented; 250-vs-300 ms window decision documented.

## Gate 4 — Brick 1D surface tap sub-brick

**Deliverables:** transient event gate, hard-negative data collection, GCC-PHAT TDOA and ILD features, zone classification, command debounce/double/triple tap logic.

**Pass conditions:** per-zone evaluation and false trigger/min under continuous typing; Spacebar/Enter/mouse-click rejection validated; uncertainty -> abstain. Do not let desk taps enter keystroke typing or NLP streams.

## Gate 5 — Brick 2 visual geometry

**Deliverables:** MediaPipe Tasks wrapper, blendshape/landmark extractor, live-stream frame dropping, 8-class+IDLE data format, 1D-TCN and 3D-CNN baseline.

**Pass conditions:** timestamp monotonicity, bounded latency, frame drop metrics, per-command confusion matrix, environment/lighting robustness test. rPPG stays an exploratory secondary metric.

## Gate 6 — Brick 3 restoration

**Deliverables:** explicit degraded-input dataset contract, paired clean/degraded sample generator, controlled hum/noise/roll-off settings, waveform U-Net and evaluation.

**Pass conditions:** input sample rate/channels are explicit; no silent resampling; quantify SI-SDR/STOI or other chosen restoration metrics; compare physical transducer capture against controlled synthetic degradation.

## Gate 7 — Brick 4 calibrated decision router

**Deliverables:** typed input/output schema, choice heads <=10 categories, text-domain gating, confidence calibration, selective abstention and safe-command semantics.

**Pass conditions:** test clean agreement, one-sensor failure, contradictory sensor outputs, spoof/invalid liveness, low SNR, and total blackout; calibrate on held-out sessions; reject NaN/Inf.

## Gate 8 — Brick 5 SNN

**Deliverables:** live 2k–5k neuron sub-connectome path; separate offline larger connectome pipeline; reproducible graph metadata and experiment seeds.

**Pass conditions:** measured real-time update latency and memory; offline benchmark doesn't block control loop; clear data/model provenance.

## Gate 9 — Brick 6 embodied simulation and dual process

**Deliverables:** FlyGym 2.1.1 API-correct world/arena construction; render loop isolated from API server; bounded IPC; safe freeze/stop state.

**Pass conditions:** process restart/failure tests; stale command timeouts; stable render; no OpenGL context thread violation. Test headless mode separately.

## Gate 10 — Demo packaging and research reproducibility

**Deliverables:** repeatable launch script, environment lock(s), model manifest/checksums, logs, recorded replay, metrics export and concise demo guide.

**Pass conditions:** one-command start/stop; demo works without network if all required assets are local; no secret in repository; backup/restore tested; no claim beyond measured capability.
