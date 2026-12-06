from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class CylindricalObstacle:
    x_mm: float
    y_mm: float
    radius_mm: float = 2.0


@dataclass
class ArenaSpec:
    half_size_mm: float = 100.0
    odor_beacon_xy_mm: Tuple[float, float] = (35.0, 20.0)
    security_perimeter_mm: float = 60.0
    obstacles: List[CylindricalObstacle] = field(
        default_factory=lambda: [
            CylindricalObstacle(15.0, 4.0, 2.0),
            CylindricalObstacle(25.0, -12.0, 2.5),
            CylindricalObstacle(-18.0, 14.0, 2.0),
        ]
    )


def nearest_obstacle_distance_mm(fly_xy_mm: Tuple[float, float], spec: ArenaSpec) -> float:
    if not spec.obstacles:
        return 999.0
    fx, fy = fly_xy_mm
    return min(max(0.0, math.hypot(fx - ob.x_mm, fy - ob.y_mm) - ob.radius_mm) for ob in spec.obstacles)


def compute_odor_intensity(fly_xy_mm: Tuple[float, float], spec: ArenaSpec, sigma_mm: float = 30.0) -> float:
    bx, by = spec.odor_beacon_xy_mm
    d2 = (fly_xy_mm[0] - bx) ** 2 + (fly_xy_mm[1] - by) ** 2
    return float(math.exp(-d2 / (2.0 * sigma_mm * sigma_mm)))


def build_chimera_world(spec: ArenaSpec, rugged: bool = False) -> Tuple[object, object, object]:
    """Construct FlyGym 2.1.1 world + actuated NeuroMechFly (neutral pose + leg adhesion)."""
    import numpy as np
    from flygym.anatomy import AxisOrder, JointPreset, Skeleton
    from flygym.compose import ActuatorType, FlatGroundWorld, KinematicPosePreset, MixedTerrainWorld, NeuroMechFly
    from flygym.utils.math import Rotation3D

    world = MixedTerrainWorld() if rugged else FlatGroundWorld(half_size=spec.half_size_mm)
    fly = NeuroMechFly()
    skel = Skeleton(axis_order=AxisOrder.YAW_PITCH_ROLL, joint_preset=JointPreset.ALL_BIOLOGICAL)
    fly.add_joints(skel, neutral_pose=KinematicPosePreset.NEUTRAL)
    all_dofs = list(fly.get_jointdofs_order())
    leg_dofs = [
        d
        for d in all_dofs
        if str(d.child.name)[:2] in ("lf", "lm", "lh", "rf", "rm", "rh")
        and any(k in str(d.child.name) for k in ("coxa", "trochanterfemur", "tibia", "tarsus"))
    ]
    fly.add_actuators(leg_dofs, ActuatorType.POSITION, neutral_input=KinematicPosePreset.NEUTRAL, kp=50.0)
    fly.add_leg_adhesion()
    world.add_fly(
        fly,
        spawn_position=(0.0, 0.0, 0.7),
        spawn_rotation=Rotation3D("quat", (1.0, 0.0, 0.0, 0.0)),
    )
    pose_lut = fly.get_pose_lookup(KinematicPosePreset.NEUTRAL)
    dof_keys = [f"{d.parent.name}-{d.child.name}-{d.axis.value}" for d in leg_dofs]
    neutral_arr = np.array([pose_lut.get(k, 0.0) for k in dof_keys], dtype=np.float64)
    meta = {"dof_keys": dof_keys, "neutral_arr": neutral_arr, "n_act": len(leg_dofs)}
    return world, fly, meta
