from __future__ import annotations

import os
import threading
import time
import unittest

from bricks.brick6_neuromechfly.arena import ArenaSpec, compute_odor_intensity, nearest_obstacle_distance_mm
from bricks.brick6_neuromechfly.ascending_feedback import extract_ascending_feedback
from bricks.brick6_neuromechfly.process_b_runner import ProcessBRunner, UDPCommandClient
from bricks.brick6_neuromechfly.sim_bridge import BrainToVNCMapper
from core.schemas import FlyBrainPacket, RobotCommand, RouterPacket


class TestBrick6ProcessB(unittest.TestCase):
    def test_arena_ascending_feedback_and_udp_ipc_bio_freeze(self) -> None:
        spec = ArenaSpec()
        self.assertGreater(compute_odor_intensity(spec.odor_beacon_xy_mm, spec), 0.99)
        self.assertLess(nearest_obstacle_distance_mm((15.0, 4.0), spec), 1.0)

        fb = extract_ascending_feedback(
            step_idx=10,
            fly_xy_mm=(14.5, 4.0),
            prev_xy_mm=(14.5, 4.0),
            heading_rad=0.0,
            commanded_speed_mm_s=10.0,
            dt_s=0.02,
            spec=spec,
        )
        self.assertTrue(fb.obstacle_warning)
        self.assertGreater(fb.tarsal_slip, 0.5)

        use_mj = os.environ.get("RUN_FLYGYM_SMOKE") == "1"
        runner = ProcessBRunner(cmd_port=0, use_mujoco=use_mj, stale_timeout_s=0.15)
        runner.init_simulation()
        client = UDPCommandClient(cmd_port=runner.actual_cmd_port)
        mapper = BrainToVNCMapper()
        try:
            walk = mapper.map_command(RouterPacket(routed_cmd=RobotCommand.WALK.value, abstain=False), FlyBrainPacket(p9_firing=0.7))
            client.send_drive(walk)
            time.sleep(0.01)
            s1 = runner.step_once(dt_s=0.02)
            self.assertEqual(s1["mode"], "WALK")

            freeze = mapper.map_command(
                RouterPacket(routed_cmd=RobotCommand.FREEZE.value, auth_status="IMPOSTOR_LOCKOUT", abstain=False),
                FlyBrainPacket(bio_freeze=True),
            )
            client.send_drive(freeze)
            time.sleep(0.01)
            s2 = runner.step_once(dt_s=0.02)
            self.assertTrue(s2["bio_freeze"])
            self.assertEqual(s2["leg_kp"], 400.0)
            self.assertLess(runner.freeze_latencies_ms[-1], 100.0)

            # Main-thread guard blocks stepping from background threads
            errs = []

            def bg() -> None:
                try:
                    runner.step_once()
                except RuntimeError as e:
                    errs.append(e)

            t = threading.Thread(target=bg)
            t.start()
            t.join()
            self.assertEqual(len(errs), 1)
        finally:
            client.close()
            runner.close()
