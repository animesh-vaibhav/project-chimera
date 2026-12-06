from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import socket
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bricks.brick6_neuromechfly.arena import ArenaSpec, build_chimera_world
from bricks.brick6_neuromechfly.ascending_feedback import AscendingFeedbackPacket, extract_ascending_feedback
from bricks.brick6_neuromechfly.sim_bridge import (
    BrainToVNCMapper,
    FlyGymWorldAdapter,
    IPCCommandReceiver,
    VNCDriveCommand,
)
from core.schemas import FlyBrainPacket, RobotCommand, RouterPacket


class UDPCommandClient:
    """Process A -> Process B non-blocking UDP command sender & pose receiver."""

    def __init__(self, host: str = "127.0.0.1", cmd_port: int = 9876, pose_port: int = 9877) -> None:
        self.host = host
        self.cmd_port = cmd_port
        self.pose_port = pose_port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(0.05)

    def send_drive(self, drive: VNCDriveCommand, sent_ns: Optional[int] = None) -> None:
        payload = dataclasses.asdict(drive)
        payload["sent_ns"] = time.perf_counter_ns() if sent_ns is None else int(sent_ns)
        self._sock.sendto(json.dumps(payload).encode("utf-8"), (self.host, self.cmd_port))

    def send_router_and_brain(self, router: RouterPacket, brain: FlyBrainPacket) -> None:
        drive = BrainToVNCMapper().map_command(router, brain)
        self.send_drive(drive)

    def close(self) -> None:
        self._sock.close()


class ProcessBRunner:
    """Process B main-thread physics & IPC runner (FlyGym 2.1.1 / MuJoCo 3.16.0)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        cmd_port: int = 9876,
        pose_port: int = 9877,
        use_mujoco: bool = False,
        stale_timeout_s: float = 0.5,
        require_main_thread: bool = True,
    ) -> None:
        self.host = host
        self.cmd_port = cmd_port
        self.pose_port = pose_port
        self.use_mujoco = use_mujoco
        self.adapter = FlyGymWorldAdapter(require_main_thread=require_main_thread)
        self.receiver = IPCCommandReceiver(maxlen=8, stale_timeout_s=stale_timeout_s)
        self.arena = ArenaSpec()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, cmd_port))
        self.sock.setblocking(False)
        self.actual_cmd_port = int(self.sock.getsockname()[1])

        self.fly_x = 0.0
        self.fly_y = 0.0
        self.heading = 0.0
        self.step_idx = 0
        self.last_feedback: Optional[AscendingFeedbackPacket] = None
        self.freeze_latencies_ms: list[float] = []

        self._sim: Any = None
        self._fly_name: str = "nmf"
        self._n_act: int = 0
        self._dof_keys: list[str] = []
        self._neutral_arr: np.ndarray = np.zeros(0, dtype=np.float64)

    def init_simulation(self) -> None:
        self.adapter.assert_thread_ownership()
        if self.use_mujoco:
            world, fly, meta = build_chimera_world(self.arena, rugged=False)
            self._fly_name = fly.name
            self._n_act = int(meta["n_act"])
            self._dof_keys = list(meta["dof_keys"])
            self._neutral_arr = np.asarray(meta["neutral_arr"], dtype=np.float64)
            self._sim = self.adapter.create_simulation(world)

    def poll_udp_commands(self) -> int:
        received = 0
        while True:
            try:
                raw, _ = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            data = json.loads(raw.decode("utf-8"))
            sent_ns = data.pop("sent_ns", None)
            cmd = VNCDriveCommand(**data)
            self.receiver.push(cmd)
            if cmd.bio_freeze and sent_ns is not None:
                self.freeze_latencies_ms.append((time.perf_counter_ns() - int(sent_ns)) / 1e6)
            received += 1
        return received

    def step_once(self, dt_s: float = 0.02) -> Dict[str, Any]:
        self.adapter.assert_thread_ownership()
        self.poll_udp_commands()
        drive = self.receiver.poll_latest()

        prev_xy = (self.fly_x, self.fly_y)
        cmd_speed = 0.0
        if not drive.bio_freeze and drive.mode not in ("IDLE", "IDLE_EMPTY", "STALE_TIMEOUT_FREEZE"):
            fwd = 0.5 * (drive.left_drive + drive.right_drive)
            turn = 0.6 * (drive.right_drive - drive.left_drive)
            self.heading += turn * dt_s
            cmd_speed = fwd * 12.0  # mm/s
            self.fly_x += cmd_speed * math.cos(self.heading) * dt_s
            self.fly_y += cmd_speed * math.sin(self.heading) * dt_s

        if self._sim is not None:
            from flygym.compose import ActuatorType

            act = self._neutral_arr.copy()
            adhesion = np.ones(6, dtype=np.float64)
            if drive.bio_freeze:
                # Lock all 6 legs onto ground at neutral crouch posture and boost position gain
                try:
                    self._sim.mj_model.actuator_gainprm[:, 0] = drive.leg_kp
                    self._sim.mj_model.actuator_biasprm[:, 1] = -drive.leg_kp
                except Exception:
                    pass
            elif abs(cmd_speed) > 0.1:
                try:
                    self._sim.mj_model.actuator_gainprm[:, 0] = 50.0
                    self._sim.mj_model.actuator_biasprm[:, 1] = -50.0
                except Exception:
                    pass
                sim_t = float(self.step_idx * self._sim.timestep)
                phase = 2.0 * math.pi * 10.0 * sim_t * (-1.0 if drive.reverse else 1.0)
                tripod_a_swing = math.sin(phase) > 0.0
                adhesion = np.array([
                    0.0 if tripod_a_swing else 1.0,
                    1.0 if tripod_a_swing else 0.0,
                    0.0 if tripod_a_swing else 1.0,
                    1.0 if tripod_a_swing else 0.0,
                    0.0 if tripod_a_swing else 1.0,
                    1.0 if tripod_a_swing else 0.0,
                ])
                for i, k in enumerate(self._dof_keys):
                    leg_prefix = k.split("-")[1][:2]
                    is_a = leg_prefix in ("lf", "rm", "lh")
                    is_left = leg_prefix.startswith("l")
                    amp_scale = drive.left_drive if is_left else drive.right_drive
                    ph = phase if is_a else (phase + math.pi)
                    if "coxa-pitch" in k:
                        act[i] += 0.35 * amp_scale * math.sin(ph)
                    elif "trochanterfemur-pitch" in k:
                        act[i] += 0.30 * abs(amp_scale) * max(0.0, math.sin(ph))
                    elif "tibia-pitch" in k:
                        act[i] -= 0.30 * abs(amp_scale) * max(0.0, math.sin(ph))

            self._sim.set_leg_adhesion_states(self._fly_name, adhesion)
            self._sim.set_actuator_inputs(self._fly_name, ActuatorType.POSITION, act)
            self._sim.step()
            pos = self._sim.get_body_positions(self._fly_name)
            self.fly_x = float(pos[0, 0])
            self.fly_y = float(pos[0, 1])

        self.step_idx += 1
        fb = extract_ascending_feedback(
            step_idx=self.step_idx,
            fly_xy_mm=(self.fly_x, self.fly_y),
            prev_xy_mm=prev_xy,
            heading_rad=self.heading,
            commanded_speed_mm_s=cmd_speed,
            dt_s=dt_s,
            spec=self.arena,
        )
        self.last_feedback = fb
        return {
            "step": self.step_idx,
            "mode": drive.mode,
            "bio_freeze": drive.bio_freeze,
            "leg_kp": drive.leg_kp,
            "x_mm": self.fly_x,
            "y_mm": self.fly_y,
            "obstacle_warning": fb.obstacle_warning,
            "odor_intensity": fb.odor_intensity,
        }

    def close(self) -> None:
        self.sock.close()
        if self._sim is not None:
            self._sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process B main-thread FlyGym/IPC runner.")
    parser.add_argument("--cmd-port", type=int, default=9876)
    parser.add_argument("--pose-port", type=int, default=9877)
    parser.add_argument("--ticks", type=int, default=20)
    parser.add_argument("--use-mujoco", action="store_true")
    args = parser.parse_args()

    runner = ProcessBRunner(cmd_port=args.cmd_port, pose_port=args.pose_port, use_mujoco=args.use_mujoco)
    runner.init_simulation()
    try:
        for _ in range(args.ticks):
            state = runner.step_once()
            time.sleep(0.02)
        print("PROCESS_B_RUN_OK", json.dumps(state))
    finally:
        runner.close()
