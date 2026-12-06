from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from bricks.brick1_acoustic_key_id.nlp_decoder import CANONICAL_37_VOCAB, decode_qwerty_streams
from core.schemas import (
    AudioEventType,
    AudioPacket,
    HardwareStatus,
    RobotCommand,
    RouterPacket,
    TextDomain,
    TypistBiometricPacket,
    VisionPacket,
    WinningChannel,
)

assert len(WinningChannel) <= 10
assert len(TextDomain) <= 10
assert len(RobotCommand) <= 10


def apply_temperature_scaling(probs: Sequence[float], temperature: float = 1.0) -> np.ndarray:
    """Apply post-hoc scalar temperature scaling in log-probability space."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    logits = np.log(p) / max(float(temperature), 1e-3)
    logits -= np.max(logits)
    scaled = np.exp(logits)
    return scaled / np.sum(scaled)


def calibrated_max_confidence(probs: Sequence[float], temperature: float = 1.0) -> float:
    """Compute calibrated answer_confidence = max(p) using Laya semantics."""
    scaled = apply_temperature_scaling(probs, temperature=temperature)
    return float(np.max(scaled))


@dataclass
class RouterConfig:
    abstain_threshold: float = 0.72
    impostor_lockout_threshold: float = 0.30
    eer_threshold: float = 0.34
    temperature: float = 1.0
    use_laya_model: bool = False
    laya_model_id: str = "typed-decisions"


class LayaRouterAdapter:
    """Brick 4 calibrated router wrapping laya==0.5.10 with deterministic offline fusion.

    Enforces <=10 options per Choice head, domain gating (PASSWORD_OR_CODE keeps raw
    acoustic output), scalar temperature scaling on max(p), selective abstention,
    and immediate impostor FREEZE lockout.
    """

    def __init__(self, config: Optional[RouterConfig] = None) -> None:
        self.config = config or RouterConfig()
        self._laya_router = None
        self.laya_load_error: Optional[str] = None
        if self.config.use_laya_model:
            import laya

            criteria = {ch.value: f"Route sensor state to {ch.value}" for ch in WinningChannel}
            model_key = "typed-decisions" if self.config.laya_model_id == "convaiinnovations/laya" else self.config.laya_model_id
            self._laya_router = laya.LayaRouter(criteria=criteria, model=model_key)

    def _try_laya_channel(
        self,
        audio: AudioPacket,
        vision: VisionPacket,
        biometric: TypistBiometricPacket,
        domain: TextDomain,
    ) -> Optional[tuple[WinningChannel, float]]:
        """Run calibrated laya.LayaRouter inference when enabled and cached locally."""
        if not self.config.use_laya_model or self._laya_router is None:
            return None
        prompt = (
            f"Domain={domain.value}; "
            f"Audio={audio.hardware_status.value}, event={audio.event_type.value}, "
            f"token={audio.key_token or 'NONE'}; "
            f"Vision={vision.hardware_status.value}, face={vision.face_present}, "
            f"gaze={vision.gaze_zone}, lip={vision.lip_viseme_cmd or 'NONE'} "
            f"(p={vision.lip_cmd_confidence:.2f}); "
            f"TypistGenuine={biometric.is_genuine_candidate}"
        )
        try:
            chosen = self._laya_router.invoke(prompt)
            ans = (self._laya_router.last_decision or {}).get("answers", {}).get("route", {})
            raw_conf = float(ans.get("answer_confidence", ans.get("confidence", 0.5)))
            ch = WinningChannel(chosen) if chosen in WinningChannel._value2member_map_ else WinningChannel.FUSED_MULTIMODAL
            self.laya_load_error = None
            return ch, raw_conf
        except Exception as exc:
            self.laya_load_error = repr(exc)
            return None

    def _infer_text_domain(self, audio: AudioPacket, requested_domain: Optional[TextDomain]) -> TextDomain:
        if requested_domain is not None:
            return requested_domain
        if audio.event_type == AudioEventType.KEYSTROKE:
            return TextDomain.ROBOT_COMMAND
        if audio.event_type == AudioEventType.DESK_TAP:
            return TextDomain.ROBOT_COMMAND
        return TextDomain.AMBIENT_NOISE

    def _acoustic_confidence(self, audio: AudioPacket) -> float:
        if audio.acoustic_probs and len(audio.acoustic_probs) >= 2:
            return calibrated_max_confidence(audio.acoustic_probs, temperature=self.config.temperature)
        if audio.top_k:
            probs = [float(item.get("probability", 0.0)) for item in audio.top_k]
            top_p = max(probs)
            if abs(self.config.temperature - 1.0) < 1e-6:
                return float(top_p)
            rem = max(0.0, 1.0 - sum(probs))
            other_classes = max(1, 37 - len(probs))
            dist = list(probs) + [rem / other_classes] * other_classes
            return calibrated_max_confidence(dist, temperature=self.config.temperature)
        return 0.85 if audio.event_type in (AudioEventType.KEYSTROKE, AudioEventType.DESK_TAP) else 0.0

    def route(
        self,
        audio: AudioPacket,
        vision: VisionPacket,
        biometric: TypistBiometricPacket,
        sequence_id: int = 0,
        requested_domain: Optional[TextDomain] = None,
        acoustic_prob_buffer: Optional[List[np.ndarray]] = None,
    ) -> RouterPacket:
        t0 = time.perf_counter()
        domain = self._infer_text_domain(audio, requested_domain)

        # 1. Impostor / biometric lockout takes highest priority
        if (
            biometric.hardware_status == HardwareStatus.ACTIVE
            and biometric.cosine_distance is not None
            and biometric.cosine_distance > self.config.eer_threshold
            and not biometric.is_genuine_candidate
        ):
            return RouterPacket(
                sequence_id=sequence_id,
                hardware_status=HardwareStatus.ACTIVE,
                inference_latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw_cmd=RobotCommand.FREEZE.value,
                routed_cmd=RobotCommand.FREEZE.value,
                text_domain=domain.value,
                winning_channel=WinningChannel.ABSTAIN_STATIONARY.value,
                answer_confidence=0.99,
                system_trust_score=1.0,
                abstain=False,
                auth_status="IMPOSTOR_LOCKOUT",
                nlp_bypassed=True,
            )

        # 2. Domain gate for passwords/code: preserve raw acoustic stream untouched
        nlp_bypassed = domain == TextDomain.PASSWORD_OR_CODE
        if domain == TextDomain.PASSWORD_OR_CODE and audio.hardware_status == HardwareStatus.ACTIVE:
            raw_text = audio.key_token or ""
            if acoustic_prob_buffer:
                dec = decode_qwerty_streams(acoustic_prob_buffer, domain=TextDomain.PASSWORD_OR_CODE, vocab=CANONICAL_37_VOCAB)
                raw_text = dec.selected_text
            conf = self._acoustic_confidence(audio)
            return RouterPacket(
                sequence_id=sequence_id,
                hardware_status=HardwareStatus.ACTIVE,
                inference_latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw_cmd=raw_text or RobotCommand.IDLE.value,
                routed_cmd=RobotCommand.IDLE.value,
                text_domain=TextDomain.PASSWORD_OR_CODE.value,
                winning_channel=WinningChannel.KEYSTROKE_ACOUSTIC.value,
                answer_confidence=conf,
                system_trust_score=round(conf * 10.0, 3),
                abstain=False,
                auth_status="GENUINE" if biometric.is_genuine_candidate else "UNVERIFIED",
                nlp_bypassed=True,
            )

        audio_ok = audio.hardware_status in (HardwareStatus.ACTIVE, HardwareStatus.DEGRADED)
        vision_ok = vision.hardware_status in (HardwareStatus.ACTIVE, HardwareStatus.DEGRADED)

        # 3. Sub-Brick 1D Desk Tap routing
        if audio_ok and audio.event_type == AudioEventType.DESK_TAP and audio.desk_tap_cmd:
            cmd = audio.desk_tap_cmd if audio.desk_tap_cmd in RobotCommand._value2member_map_ else RobotCommand.IDLE.value
            conf = self._acoustic_confidence(audio)
            abstain = conf < self.config.abstain_threshold
            return RouterPacket(
                sequence_id=sequence_id,
                hardware_status=HardwareStatus.ACTIVE,
                inference_latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw_cmd=cmd,
                routed_cmd=RobotCommand.IDLE.value if abstain else cmd,
                text_domain=TextDomain.ROBOT_COMMAND.value,
                winning_channel=(
                    WinningChannel.ABSTAIN_STATIONARY.value if abstain else WinningChannel.DESK_SURFACE_TAP.value
                ),
                answer_confidence=conf,
                system_trust_score=round(conf * 10.0, 3),
                abstain=abstain,
                auth_status="GENUINE" if biometric.is_genuine_candidate else "PASSIVE_TAP",
                nlp_bypassed=False,
            )

        # 4. Evaluate Brick 1/3 audio vs Brick 2 visual command candidates
        audio_cmd = (audio.key_token or "").upper()
        audio_cmd_valid = audio_ok and audio_cmd in RobotCommand._value2member_map_ and audio_cmd != RobotCommand.IDLE.value
        audio_conf = self._acoustic_confidence(audio) if audio_cmd_valid else 0.0

        lip_cmd = (vision.lip_viseme_cmd or "").upper()
        lip_cmd_valid = (
            vision_ok
            and vision.face_present
            and vision.gaze_zone != "LOOKING_AT_KEYBOARD"
            and lip_cmd in RobotCommand._value2member_map_
            and lip_cmd != RobotCommand.IDLE.value
        )
        if lip_cmd_valid:
            p_lip = float(vision.lip_cmd_confidence)
            if abs(self.config.temperature - 1.0) < 1e-6 or not (0.0 < p_lip < 1.0):
                lip_conf = p_lip
            else:
                lip_conf = calibrated_max_confidence(
                    [p_lip] + [(1.0 - p_lip) / 8.0] * 8,
                    temperature=self.config.temperature,
                )
        else:
            lip_conf = 0.0

        if audio_cmd_valid and lip_cmd_valid and audio_cmd == lip_cmd:
            conf = min(0.99, 0.5 * (audio_conf + lip_conf) + 0.12)
            channel = WinningChannel.FUSED_MULTIMODAL
            raw_cmd = audio_cmd
        elif lip_cmd_valid and (not audio_cmd_valid or lip_conf >= audio_conf):
            conf = lip_conf
            channel = WinningChannel.LIP_KINEMATIC
            raw_cmd = lip_cmd
        elif audio_cmd_valid:
            conf = audio_conf
            channel = WinningChannel.RESTORED_AUDIO if audio.degraded_transducer else WinningChannel.KEYSTROKE_ACOUSTIC
            raw_cmd = audio_cmd
        else:
            conf = 0.0
            channel = WinningChannel.ABSTAIN_STATIONARY
            raw_cmd = RobotCommand.IDLE.value

        # Optional live laya==0.5.10 semantic arbitration when cached weights are available
        laya_pick = self._try_laya_channel(audio, vision, biometric, domain)
        if laya_pick is not None:
            laya_ch, laya_conf = laya_pick
            if laya_ch == WinningChannel.ABSTAIN_STATIONARY:
                conf = min(conf, laya_conf) if conf > 0 else laya_conf
                channel = WinningChannel.ABSTAIN_STATIONARY
                raw_cmd = RobotCommand.IDLE.value
            elif raw_cmd != RobotCommand.IDLE.value:
                conf = 0.5 * (conf + laya_conf)
                channel = laya_ch

        abstain = (conf < self.config.abstain_threshold) or (raw_cmd == RobotCommand.IDLE.value)
        routed = RobotCommand.IDLE.value if abstain else raw_cmd
        win_ch = WinningChannel.ABSTAIN_STATIONARY.value if abstain else channel.value

        return RouterPacket(
            sequence_id=sequence_id,
            hardware_status=HardwareStatus.ACTIVE,
            inference_latency_ms=(time.perf_counter() - t0) * 1000.0,
            raw_cmd=raw_cmd,
            routed_cmd=routed,
            text_domain=domain.value,
            winning_channel=win_ch,
            answer_confidence=float(conf),
            system_trust_score=round(float(conf) * 10.0, 3),
            abstain=abstain,
            auth_status="GENUINE" if biometric.is_genuine_candidate else "UNVERIFIED",
            nlp_bypassed=nlp_bypassed,
        )
