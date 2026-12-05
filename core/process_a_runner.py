from __future__ import annotations

import pathlib
import time
from typing import Any, Dict, Optional

from bricks.brick4_laya_router.router import LayaRouterAdapter
from bricks.brick5_flybrain_snn.snn import LiveSubConnectomeSNN
from bricks.brick6_neuromechfly.ascending_feedback import AscendingFeedbackPacket
from bricks.brick6_neuromechfly.process_b_runner import UDPCommandClient
from bricks.brick6_neuromechfly.sim_bridge import BrainToVNCMapper, VNCDriveCommand
from bricks.extensions.active_harvester import ActiveEdgeCaseHarvester
from bricks.extensions.bidirectional_feedback import apply_bidirectional_feedback
from core.bus import TelemetryBus
from core.config import ChimeraConfig, load_chimera_config
from core.fsm import ChimeraFSM
from core.kill_switch import KillSwitchController
from core.runtime import FaultIsolatedWorker, SessionReplayer, apply_thread_caps
from core.schemas import (
    AudioPacket,
    FlyBrainPacket,
    HardwareStatus,
    RobotCommand,
    RouterPacket,
    TextDomain,
    TypistBiometricPacket,
    VisionPacket,
    WinningChannel,
)


class ProcessARunner:
    """Process A coordinator: Bus, Kill-Switches, Watchdogs, FSM, Router, SNN, UDP IPC."""

    def __init__(
        self,
        cfg: Optional[ChimeraConfig] = None,
        udp_cmd_port: Optional[int] = None,
        harvester_path: pathlib.Path = pathlib.Path("data/active_queue/harvested_edge_cases.jsonl"),
    ) -> None:
        self.cfg = cfg or load_chimera_config()
        apply_thread_caps(
            omp_threads=self.cfg.project.thread_caps.omp_num_threads,
            torch_threads=self.cfg.project.thread_caps.torch_num_threads,
        )
        self.bus = TelemetryBus(ring_maxlen=self.cfg.hardware.telemetry_bus.ring_buffer_maxlen)
        self.kill_switches = KillSwitchController(self.cfg.hardware_kill_switches)
        self.fsm = ChimeraFSM()
        self.router = LayaRouterAdapter()
        self.snn = LiveSubConnectomeSNN(n_neurons=2400)
        self.vnc = BrainToVNCMapper()
        self.harvester = ActiveEdgeCaseHarvester(queue_path=harvester_path)
        self.udp_client = (
            UDPCommandClient(host="127.0.0.1", cmd_port=udp_cmd_port)
            if udp_cmd_port is not None
            else None
        )
        self._seq_id = 0

        # Active PnC flags initialized from config
        self.enabled_bricks: Dict[str, bool] = {
            "brick1": self.cfg.bricks.brick1_acoustic_key_id.enabled,
            "brick2": self.cfg.bricks.brick2_visual_lips_rppg.enabled,
            "brick3": self.cfg.bricks.brick3_low_snr_restorer.enabled,
            "brick4": self.cfg.bricks.brick4_laya_router.enabled,
            "brick5": self.cfg.bricks.brick5_flybrain_snn.enabled,
            "brick6": self.cfg.bricks.brick6_neuromechfly.enabled,
        }

    def set_pnc_profile(self, **flags: bool) -> None:
        for k, v in flags.items():
            if k in self.enabled_bricks:
                self.enabled_bricks[k] = bool(v)

    def process_tick(
        self,
        audio: AudioPacket,
        vision: VisionPacket,
        biometric: TypistBiometricPacket,
        requested_domain: Optional[TextDomain] = None,
        ascending_fb: Optional[AscendingFeedbackPacket] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        seq = self._seq_id
        self._seq_id += 1

        a_in = audio.model_copy(update={"sequence_id": seq, "timestamp_ns": time.perf_counter_ns()})
        v_in = vision.model_copy(update={"sequence_id": seq, "timestamp_ns": time.perf_counter_ns()})
        b_in = biometric.model_copy(update={"sequence_id": seq, "timestamp_ns": time.perf_counter_ns()})

        if not self.enabled_bricks["brick1"] and not self.enabled_bricks["brick3"]:
            a_in = a_in.model_copy(update={"hardware_status": HardwareStatus.KILLED_BY_SWITCH, "key_token": None, "desk_tap_cmd": None, "top_k": []})
        if not self.enabled_bricks["brick2"]:
            v_in = v_in.model_copy(update={"hardware_status": HardwareStatus.KILLED_BY_SWITCH, "face_present": False, "lip_viseme_cmd": None, "lip_cmd_confidence": 0.0})

        if a_in.hardware_status != HardwareStatus.KILLED_BY_SWITCH:
            a_in = self.kill_switches.gate_audio(a_in)
        if v_in.hardware_status != HardwareStatus.KILLED_BY_SWITCH:
            v_in = self.kill_switches.gate_vision(v_in)
        if b_in.hardware_status != HardwareStatus.KILLED_BY_SWITCH:
            b_in = self.kill_switches.gate_biometric(b_in)

        a_clean, v_clean, allow_nlp, suppress_lips = self.fsm.sanitize_inputs(a_in, v_in, requested_domain=requested_domain)

        # Watchdog-wrapped sensor publications
        FaultIsolatedWorker("brick1_audio", self.bus, lambda: self.bus.publish_audio(a_clean)).step()
        FaultIsolatedWorker("brick2_vision", self.bus, lambda: self.bus.publish_vision(v_clean)).step()
        FaultIsolatedWorker("brick1_biometric", self.bus, lambda: self.bus.publish_biometric(b_in)).step()

        if self.enabled_bricks["brick4"]:
            r_pkt = self.router.route(a_clean, v_clean, b_in, sequence_id=seq, requested_domain=requested_domain)
        else:
            # Direct solo fallback when Brick 4 router is disabled in PnC Tier 1/2
            direct_cmd = (a_clean.key_token or v_clean.lip_viseme_cmd or RobotCommand.IDLE.value).upper()
            if direct_cmd not in RobotCommand._value2member_map_:
                direct_cmd = RobotCommand.IDLE.value
            r_pkt = RouterPacket(
                sequence_id=seq,
                raw_cmd=direct_cmd,
                routed_cmd=direct_cmd,
                winning_channel=WinningChannel.KEYSTROKE_ACOUSTIC.value if a_clean.key_token else WinningChannel.LIP_KINEMATIC.value,
                answer_confidence=0.85,
                system_trust_score=8.5,
                abstain=(direct_cmd == RobotCommand.IDLE.value),
            )

        fb_action = apply_bidirectional_feedback(r_pkt, ascending_fb)
        if fb_action.warning_active and fb_action.adjusted_cmd != r_pkt.routed_cmd:
            r_pkt = r_pkt.model_copy(update={"routed_cmd": fb_action.adjusted_cmd})

        r_pkt = r_pkt.model_copy(update={"timestamp_ns": time.perf_counter_ns()})
        fsm_dec = self.fsm.evaluate_router_state(r_pkt, allow_nlp=allow_nlp, suppress_lips=suppress_lips)
        self.bus.publish_router(r_pkt)
        self.harvester.maybe_harvest(r_pkt, {"fsm_mode": fsm_dec.mode.value})

        if self.enabled_bricks["brick5"]:
            f_pkt = self.snn.step_from_router(r_pkt)
        else:
            f_pkt = FlyBrainPacket(sequence_id=seq, bio_freeze=(r_pkt.routed_cmd == RobotCommand.FREEZE.value))
        f_pkt = f_pkt.model_copy(update={"timestamp_ns": time.perf_counter_ns()})
        self.bus.publish_flybrain(f_pkt)

        drive: VNCDriveCommand = self.vnc.map_command(r_pkt, f_pkt)
        if fb_action.speed_scale < 1.0 and not drive.bio_freeze:
            drive = VNCDriveCommand(
                left_drive=drive.left_drive * fb_action.speed_scale,
                right_drive=drive.right_drive * fb_action.speed_scale,
                reverse=drive.reverse,
                leg_kp=drive.leg_kp,
                leg_kd=drive.leg_kd,
                bio_freeze=drive.bio_freeze,
                mode=drive.mode,
            )

        if self.enabled_bricks["brick6"] and self.udp_client is not None:
            self.udp_client.send_drive(drive)

        tick_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sequence_id": seq,
            "tick_latency_ms": tick_ms,
            "fsm_mode": fsm_dec.mode.value,
            "winning_channel": r_pkt.winning_channel,
            "routed_cmd": r_pkt.routed_cmd,
            "abstain": r_pkt.abstain,
            "bio_freeze": drive.bio_freeze,
            "vnc_mode": drive.mode,
            "feedback_warning": fb_action.warning_active,
            "snapshot": self.bus.get_snapshot(),
        }

    def close(self) -> None:
        if self.udp_client is not None:
            self.udp_client.close()
