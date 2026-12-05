from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Dict

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bricks.brick6_neuromechfly.process_b_runner import ProcessBRunner, UDPCommandClient
from bricks.brick6_neuromechfly.sim_bridge import BrainToVNCMapper
from core.schemas import FlyBrainPacket, RobotCommand, RouterPacket


def run_brick6_benchmark(
    use_mujoco: bool = False,
    out_dir: pathlib.Path = pathlib.Path("experiments/brick6_neuromechfly"),
) -> Dict[str, object]:
    runner = ProcessBRunner(cmd_port=0, use_mujoco=use_mujoco, stale_timeout_s=0.25)
    runner.init_simulation()
    client = UDPCommandClient(cmd_port=runner.actual_cmd_port)
    mapper = BrainToVNCMapper()

    try:
        # Walk for 20 steps, then send IMPOSTOR_LOCKOUT freeze
        walk_drive = mapper.map_command(
            RouterPacket(routed_cmd=RobotCommand.WALK.value, abstain=False),
            FlyBrainPacket(p9_firing=0.8),
        )
        step_times_ms = []
        for _ in range(20):
            client.send_drive(walk_drive)
            t0 = time.perf_counter()
            st = runner.step_once(dt_s=0.02)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        freeze_drive = mapper.map_command(
            RouterPacket(routed_cmd=RobotCommand.FREEZE.value, auth_status="IMPOSTOR_LOCKOUT", abstain=False),
            FlyBrainPacket(bio_freeze=True),
        )
        client.send_drive(freeze_drive)
        time.sleep(0.005)
        st_freeze = runner.step_once(dt_s=0.02)

        freeze_lat_ms = float(runner.freeze_latencies_ms[-1]) if runner.freeze_latencies_ms else 0.0
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "use_mujoco": use_mujoco,
            "steps_executed": st_freeze["step"],
            "final_x_mm": st_freeze["x_mm"],
            "bio_freeze_engaged": st_freeze["bio_freeze"],
            "freeze_leg_kp": st_freeze["leg_kp"],
            "udp_freeze_latency_ms": freeze_lat_ms,
            "freeze_under_100ms": bool(freeze_lat_ms <= 100.0),
            "step_p95_ms": float(np.percentile(step_times_ms, 95)),
        }
        (out_dir / "baseline_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        client.close()
        runner.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brick 6 Process B UDP IPC + Bio-Freeze benchmark.")
    parser.add_argument("--use-mujoco", action="store_true")
    args = parser.parse_args()
    use_mj = args.use_mujoco or (os.environ.get("RUN_FLYGYM_SMOKE") == "1")
    print(json.dumps(run_brick6_benchmark(use_mujoco=use_mj), indent=2))
