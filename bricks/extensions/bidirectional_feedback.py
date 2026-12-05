from __future__ import annotations

from dataclasses import dataclass

from bricks.brick6_neuromechfly.ascending_feedback import AscendingFeedbackPacket
from core.schemas import RobotCommand, RouterPacket


@dataclass(frozen=True)
class BidirectionalFeedbackAction:
    warning_active: bool
    reason: str
    adjusted_cmd: str
    speed_scale: float


def apply_bidirectional_feedback(
    router_pkt: RouterPacket,
    feedback: AscendingFeedbackPacket | None,
) -> BidirectionalFeedbackAction:
    """Throttle or steer away when FlyGym ascending sensors report looming obstacles or tarsal slip."""
    if feedback is None:
        return BidirectionalFeedbackAction(False, "no_feedback", router_pkt.routed_cmd, 1.0)
    if router_pkt.routed_cmd == RobotCommand.FREEZE.value:
        return BidirectionalFeedbackAction(True, "bio_freeze_priority", RobotCommand.FREEZE.value, 0.0)
    if feedback.obstacle_warning:
        return BidirectionalFeedbackAction(True, "looming_obstacle_lt_5mm", RobotCommand.STOP.value, 0.0)
    if feedback.tarsal_slip > 0.65:
        return BidirectionalFeedbackAction(True, "high_tarsal_slip", router_pkt.routed_cmd, 0.5)
    return BidirectionalFeedbackAction(False, "nominal", router_pkt.routed_cmd, 1.0)
