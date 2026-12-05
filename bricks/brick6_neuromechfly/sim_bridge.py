from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from core.schemas import FlyBrainPacket, RobotCommand, RouterPacket


@dataclass(frozen=True)
class VNCDriveCommand:
    left_drive: float
    right_drive: float
    reverse: bool
    leg_kp: float
    leg_kd: float
    bio_freeze: bool
    mode: str


class BrainToVNCMapper:
    """Translate Brick 4/5 outputs to FlyGym descending drives and Bio-Freeze gains."""

    def map_command(self, router: RouterPacket, brain: FlyBrainPacket) -> VNCDriveCommand:
        cmd = router.routed_cmd
        if brain.bio_freeze or cmd == RobotCommand.FREEZE.value or router.auth_status == "IMPOSTOR_LOCKOUT":
            return VNCDriveCommand(
                left_drive=0.0,
                right_drive=0.0,
                reverse=False,
                leg_kp=400.0,
                leg_kd=20.0,
                bio_freeze=True,
                mode="BIO_FREEZE",
            )
        if router.abstain or cmd in (RobotCommand.IDLE.value, RobotCommand.STOP.value):
            return VNCDriveCommand(0.0, 0.0, False, 100.0, 5.0, False, "IDLE")
        if cmd == RobotCommand.WALK.value:
            base = max(0.5, min(1.2, 0.8 + 0.4 * brain.p9_firing))
            return VNCDriveCommand(base, base, False, 100.0, 5.0, False, "WALK")
        if cmd == RobotCommand.LEFT.value:
            return VNCDriveCommand(0.35, 1.05, False, 100.0, 5.0, False, "LEFT")
        if cmd == RobotCommand.RIGHT.value:
            return VNCDriveCommand(1.05, 0.35, False, 100.0, 5.0, False, "RIGHT")
        if cmd == RobotCommand.BACK.value:
            return VNCDriveCommand(-0.7, -0.7, True, 100.0, 5.0, False, "BACK")
        if cmd in (RobotCommand.FORAGE.value, RobotCommand.GROOM.value):
            return VNCDriveCommand(0.4, 0.4, False, 120.0, 6.0, False, cmd)
        return VNCDriveCommand(0.0, 0.0, False, 100.0, 5.0, False, "IDLE")


class IPCCommandReceiver:
    """Bounded Process-B command buffer with stale-command timeout safety."""

    def __init__(self, maxlen: int = 8, stale_timeout_s: float = 0.5) -> None:
        self._queue: Deque[Tuple[float, VNCDriveCommand]] = deque(maxlen=maxlen)
        self.stale_timeout_s = stale_timeout_s

    def push(self, cmd: VNCDriveCommand, now_s: Optional[float] = None) -> None:
        ts = time.monotonic() if now_s is None else now_s
        self._queue.append((ts, cmd))

    def poll_latest(self, now_s: Optional[float] = None) -> VNCDriveCommand:
        ts = time.monotonic() if now_s is None else now_s
        if not self._queue:
            return VNCDriveCommand(0.0, 0.0, False, 100.0, 5.0, False, "IDLE_EMPTY")
        cmd_ts, cmd = self._queue[-1]
        if (ts - cmd_ts) > self.stale_timeout_s:
            return VNCDriveCommand(0.0, 0.0, False, 400.0, 20.0, True, "STALE_TIMEOUT_FREEZE")
        return cmd


class FlyGymWorldAdapter:
    """FlyGym 2.1.1 constructor wrapper isolated for Process B main-thread execution."""

    def __init__(self, require_main_thread: bool = True) -> None:
        self.require_main_thread = require_main_thread

    def assert_thread_ownership(self) -> None:
        if self.require_main_thread and threading.current_thread() is not threading.main_thread():
            raise RuntimeError("FlyGym/MuJoCo OpenGL rendering must run on Process B's main thread")

    def create_flat_world(self, half_size: float = 100.0, attach_fly: bool = True) -> object:
        self.assert_thread_ownership()
        from flygym.compose import FlatGroundWorld, NeuroMechFly
        from flygym.utils.math import Rotation3D

        world = FlatGroundWorld(half_size=half_size)
        if attach_fly:
            fly = NeuroMechFly()
            world.add_fly(
                fly,
                spawn_position=(0.0, 0.0, 0.7),
                spawn_rotation=Rotation3D("quat", (1.0, 0.0, 0.0, 0.0)),
            )
        return world

    def create_simulation(self, world: object, timestep: Optional[float] = None) -> object:
        self.assert_thread_ownership()
        import flygym

        if timestep is None:
            return flygym.Simulation(world=world)
        return flygym.Simulation(world=world, timestep=timestep)
