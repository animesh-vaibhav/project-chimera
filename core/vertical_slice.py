from __future__ import annotations

import argparse
import pathlib
import time
from typing import Dict, List

from bricks.brick4_laya_router.router import LayaRouterAdapter
from bricks.brick5_flybrain_snn.snn import LiveSubConnectomeSNN
from bricks.brick6_neuromechfly.sim_bridge import BrainToVNCMapper
from core.bus import TelemetryBus
from core.config import load_chimera_config
from core.fsm import ChimeraFSM
from core.kill_switch import KillSwitchController
from core.runtime import SessionReplayer, apply_thread_caps
from core.schemas import (
    AudioEventType,
    AudioPacket,
    HardwareStatus,
    TextDomain,
    TypistBiometricPacket,
    VisionPacket,
)


def run_mock_vertical_slice(
    ticks: int = 6,
    replay_out: pathlib.Path = pathlib.Path("experiments/system_pnc_integration/mock_vertical_slice.jsonl"),
) -> List[Dict[str, object]]:
    """Run mock-first end-to-end vertical slice without requiring mic, camera, or OpenGL."""
    cfg = load_chimera_config()
    apply_thread_caps(
        omp_threads=cfg.project.thread_caps.omp_num_threads,
        torch_threads=cfg.project.thread_caps.torch_num_threads,
    )

    bus = TelemetryBus(ring_maxlen=cfg.hardware.telemetry_bus.ring_buffer_maxlen)
    kill_switches = KillSwitchController(cfg.hardware_kill_switches)
    fsm = ChimeraFSM()
    router = LayaRouterAdapter()
    snn = LiveSubConnectomeSNN(n_neurons=2400)
    vnc = BrainToVNCMapper()

    scenarios = [
        (
            "clean_agreement",
            AudioPacket(sequence_id=0, event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.90}]),
            VisionPacket(sequence_id=0, face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.88, blink_liveness=True),
            TypistBiometricPacket(sequence_id=0, user_id="user_01", cosine_distance=0.18, is_genuine_candidate=True),
            None,
        ),
        (
            "mic_killed_lip_failover",
            AudioPacket(sequence_id=1, hardware_status=HardwareStatus.KILLED_BY_SWITCH, event_type=AudioEventType.SILENCE),
            VisionPacket(sequence_id=1, face_present=True, lip_viseme_cmd="LEFT", lip_cmd_confidence=0.86, blink_liveness=True),
            TypistBiometricPacket(sequence_id=1, user_id="user_01", cosine_distance=0.19, is_genuine_candidate=True),
            None,
        ),
        (
            "desk_tap_right",
            AudioPacket(sequence_id=2, event_type=AudioEventType.DESK_TAP, desk_tap_cmd="RIGHT", tdoa_lag_samples=3.1, top_k=[{"token": "RIGHT", "probability": 0.92}]),
            VisionPacket(sequence_id=2, hardware_status=HardwareStatus.KILLED_BY_SWITCH, face_present=False),
            TypistBiometricPacket(sequence_id=2, hardware_status=HardwareStatus.KILLED_BY_SWITCH),
            None,
        ),
        (
            "password_raw_retention",
            AudioPacket(sequence_id=3, event_type=AudioEventType.KEYSTROKE, key_token="x9_q2", top_k=[{"token": "x", "probability": 0.85}]),
            VisionPacket(sequence_id=3, face_present=True, gaze_zone="LOOKING_AT_KEYBOARD", lip_viseme_cmd="WALK", lip_cmd_confidence=0.90),
            TypistBiometricPacket(sequence_id=3, user_id="user_01", cosine_distance=0.21, is_genuine_candidate=True),
            TextDomain.PASSWORD_OR_CODE,
        ),
        (
            "low_confidence_abstain",
            AudioPacket(sequence_id=4, event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.42}]),
            VisionPacket(sequence_id=4, face_present=True, lip_viseme_cmd="STOP", lip_cmd_confidence=0.45),
            TypistBiometricPacket(sequence_id=4, user_id="user_01", cosine_distance=0.22, is_genuine_candidate=True),
            None,
        ),
        (
            "impostor_lockout",
            AudioPacket(sequence_id=5, event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.91}]),
            VisionPacket(sequence_id=5, face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.90),
            TypistBiometricPacket(sequence_id=5, user_id="impostor_01", cosine_distance=0.68, is_genuine_candidate=False),
            None,
        ),
    ]

    outputs: List[Dict[str, object]] = []
    snapshots: List[Dict[str, object]] = []
    for idx in range(ticks):
        name, a_pkt, v_pkt, b_pkt, dom = scenarios[idx % len(scenarios)]
        a_pkt = a_pkt.model_copy(update={"sequence_id": idx, "timestamp_ns": time.perf_counter_ns()})
        v_pkt = v_pkt.model_copy(update={"sequence_id": idx, "timestamp_ns": time.perf_counter_ns()})
        b_pkt = b_pkt.model_copy(update={"sequence_id": idx, "timestamp_ns": time.perf_counter_ns()})

        # Respect explicit scenario KILLED_BY_SWITCH while enforcing global kill switches & FSM
        if a_pkt.hardware_status != HardwareStatus.KILLED_BY_SWITCH:
            a_pkt = kill_switches.gate_audio(a_pkt)
        if v_pkt.hardware_status != HardwareStatus.KILLED_BY_SWITCH:
            v_pkt = kill_switches.gate_vision(v_pkt)
        if b_pkt.hardware_status != HardwareStatus.KILLED_BY_SWITCH:
            b_pkt = kill_switches.gate_biometric(b_pkt)

        a_clean, v_clean, allow_nlp, suppress_lips = fsm.sanitize_inputs(a_pkt, v_pkt, requested_domain=dom)

        bus.publish_audio(a_clean)
        bus.publish_vision(v_clean)
        bus.publish_biometric(b_pkt)

        r_pkt = router.route(a_clean, v_clean, b_pkt, sequence_id=idx, requested_domain=dom)
        r_pkt = r_pkt.model_copy(update={"timestamp_ns": time.perf_counter_ns()})
        fsm_dec = fsm.evaluate_router_state(r_pkt, allow_nlp=allow_nlp, suppress_lips=suppress_lips)
        bus.publish_router(r_pkt)

        f_pkt = snn.step_from_router(r_pkt)
        f_pkt = f_pkt.model_copy(update={"timestamp_ns": time.perf_counter_ns()})
        bus.publish_flybrain(f_pkt)

        drive = vnc.map_command(r_pkt, f_pkt)
        snapshots.append(bus.get_snapshot())
        outputs.append(
            {
                "tick": idx,
                "scenario": name,
                "winning_channel": r_pkt.winning_channel,
                "routed_cmd": r_pkt.routed_cmd,
                "answer_confidence": r_pkt.answer_confidence,
                "fsm_mode": fsm_dec.mode.value,
                "abstain": r_pkt.abstain,
                "nlp_bypassed": r_pkt.nlp_bypassed,
                "vnc_mode": drive.mode,
                "bio_freeze": drive.bio_freeze,
            }
        )

    SessionReplayer(replay_out).write_records(snapshots)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", type=int, default=6)
    args = parser.parse_args()
    rows = run_mock_vertical_slice(ticks=args.ticks)
    for row in rows:
        print(
            f"[tick={row['tick']}] {row['scenario']:24s} | ch={row['winning_channel']:18s} "
            f"| cmd={row['routed_cmd']:6s} | abstain={str(row['abstain']):5s} "
            f"| vnc={row['vnc_mode']:10s} | freeze={row['bio_freeze']}"
        )
