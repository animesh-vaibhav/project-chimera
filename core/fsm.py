from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from core.schemas import (
    AudioEventType,
    AudioPacket,
    HardwareStatus,
    RobotCommand,
    RouterPacket,
    TextDomain,
    VisionPacket,
    WinningChannel,
)


class SystemMode(str, Enum):
    NORMAL = "NORMAL"
    FAILOVER_LIP = "FAILOVER_LIP"
    FAILOVER_DESK_TAP = "FAILOVER_DESK_TAP"
    FAILOVER_RESTORED = "FAILOVER_RESTORED"
    PASSWORD_RAW = "PASSWORD_RAW"
    ABSTAIN_STATIONARY = "ABSTAIN_STATIONARY"
    BIO_FREEZE = "BIO_FREEZE"


@dataclass(frozen=True)
class FSMDecision:
    mode: SystemMode
    allow_nlp_stream: bool
    suppress_lip_commands: bool
    lockout_active: bool
    reason: str


class ChimeraFSM:
    """Enforces mutual-exclusion guardrails and operational mode transitions."""

    def __init__(self) -> None:
        self.current_mode: SystemMode = SystemMode.NORMAL

    def sanitize_inputs(
        self,
        audio: AudioPacket,
        vision: VisionPacket,
        requested_domain: TextDomain | None = None,
    ) -> tuple[AudioPacket, VisionPacket, bool, bool]:
        """Enforce anti-interference rules before Brick 4 routing.

        1. DESK_TAP events must never leak into keystroke text/NLP tokens.
        2. LOOKING_AT_KEYBOARD suppresses Brick 2 lip commands to avoid typing interference.
        """
        allow_nlp = True
        if audio.event_type == AudioEventType.DESK_TAP:
            audio = audio.model_copy(update={"key_token": None})
            allow_nlp = False
        elif requested_domain == TextDomain.PASSWORD_OR_CODE:
            allow_nlp = False

        suppress_lips = vision.gaze_zone == "LOOKING_AT_KEYBOARD"
        if suppress_lips and vision.lip_viseme_cmd is not None:
            vision = vision.model_copy(update={"lip_viseme_cmd": None, "lip_cmd_confidence": 0.0})

        return audio, vision, allow_nlp, suppress_lips

    def evaluate_router_state(
        self,
        router_pkt: RouterPacket,
        allow_nlp: bool,
        suppress_lips: bool,
    ) -> FSMDecision:
        if router_pkt.auth_status == "IMPOSTOR_LOCKOUT" or router_pkt.routed_cmd == RobotCommand.FREEZE.value:
            mode = SystemMode.BIO_FREEZE
            reason = "impostor_or_freeze_lockout"
        elif router_pkt.text_domain == TextDomain.PASSWORD_OR_CODE.value or router_pkt.nlp_bypassed:
            mode = SystemMode.PASSWORD_RAW
            reason = "raw_password_domain"
        elif router_pkt.abstain or router_pkt.winning_channel == WinningChannel.ABSTAIN_STATIONARY.value:
            mode = SystemMode.ABSTAIN_STATIONARY
            reason = "below_confidence_threshold"
        elif router_pkt.winning_channel == WinningChannel.LIP_KINEMATIC.value:
            mode = SystemMode.FAILOVER_LIP
            reason = "visual_channel_active"
        elif router_pkt.winning_channel == WinningChannel.DESK_SURFACE_TAP.value:
            mode = SystemMode.FAILOVER_DESK_TAP
            reason = "desk_tap_channel_active"
        elif router_pkt.winning_channel == WinningChannel.RESTORED_AUDIO.value:
            mode = SystemMode.FAILOVER_RESTORED
            reason = "restored_audio_channel_active"
        else:
            mode = SystemMode.NORMAL
            reason = "multimodal_or_keystroke_active"

        self.current_mode = mode
        return FSMDecision(
            mode=mode,
            allow_nlp_stream=allow_nlp and not router_pkt.nlp_bypassed,
            suppress_lip_commands=suppress_lips,
            lockout_active=(mode == SystemMode.BIO_FREEZE),
            reason=reason,
        )
