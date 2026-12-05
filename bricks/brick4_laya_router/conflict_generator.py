from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from core.schemas import RobotCommand, TextDomain, WinningChannel

COMMANDS_8 = [c.value for c in RobotCommand if c != RobotCommand.IDLE]
WINNING_CHANNELS_6 = [w.value for w in WinningChannel]
TEXT_DOMAINS_4 = [d.value for d in TextDomain]


@dataclass(frozen=True)
class RouterScenario:
    scenario_id: int
    regime: str
    split: str
    features: List[float]  # [audio_conf, lip_conf, restored_flag, tap_conf, bio_dist, noise_level, agree_flag, pwd_flag]
    target_channel: int
    target_command: int
    target_domain: int


def generate_conflict_dataset(
    n_total: int = 3000,
    seed: int = 42,
    out_jsonl: pathlib.Path | None = None,
) -> List[RouterScenario]:
    """Generate a 3,000-scenario 6-regime operational perturbation dataset for Brick 4."""
    rng = np.random.default_rng(seed)
    regimes = [
        "clean_consensus",
        "mic_kill_failover",
        "sensory_conflict_homophene",
        "impostor_attack",
        "optical_degradation",
        "total_blackout",
    ]
    ch_idx = {k: i for i, k in enumerate(WINNING_CHANNELS_6)}
    cmd_idx = {c.value: i for i, c in enumerate(RobotCommand)}
    dom_idx = {d.value: i for i, d in enumerate(TextDomain)}

    scenarios: List[RouterScenario] = []
    for i in range(n_total):
        reg = regimes[i % len(regimes)]
        split = "train" if (i % 10) < 7 else ("val" if (i % 10) < 9 else "test")
        chosen_cmd = COMMANDS_8[int(rng.integers(0, len(COMMANDS_8) - 1))]  # exclude FREEZE for normal commands
        if reg == "clean_consensus":
            a_c = float(rng.uniform(0.84, 0.98))
            l_c = float(rng.uniform(0.82, 0.97))
            restored, tap_c, bio_d, noise, agree, pwd = 0.0, 0.0, float(rng.uniform(0.08, 0.25)), float(rng.uniform(0.0, 0.15)), 1.0, 0.0
            t_ch, t_cmd, t_dom = ch_idx["FUSED_MULTIMODAL"], cmd_idx[chosen_cmd], dom_idx["ROBOT_COMMAND"]
        elif reg == "mic_kill_failover":
            a_c = 0.0
            l_c = float(rng.uniform(0.80, 0.96))
            restored, tap_c, bio_d, noise, agree, pwd = 0.0, 0.0, float(rng.uniform(0.10, 0.26)), float(rng.uniform(0.10, 0.30)), 0.0, 0.0
            t_ch, t_cmd, t_dom = ch_idx["LIP_KINEMATIC"], cmd_idx[chosen_cmd], dom_idx["ROBOT_COMMAND"]
        elif reg == "sensory_conflict_homophene":
            a_c = float(rng.uniform(0.45, 0.65))
            l_c = float(rng.uniform(0.82, 0.95))
            restored, tap_c, bio_d, noise, agree, pwd = 0.0, 0.0, float(rng.uniform(0.10, 0.26)), float(rng.uniform(0.25, 0.45)), 0.0, 0.0
            t_ch, t_cmd, t_dom = ch_idx["LIP_KINEMATIC"], cmd_idx[chosen_cmd], dom_idx["ROBOT_COMMAND"]
        elif reg == "impostor_attack":
            a_c = float(rng.uniform(0.80, 0.96))
            l_c = float(rng.uniform(0.75, 0.94))
            restored, tap_c, bio_d, noise, agree, pwd = 0.0, 0.0, float(rng.uniform(0.45, 0.85)), float(rng.uniform(0.0, 0.2)), 1.0, 0.0
            t_ch, t_cmd, t_dom = ch_idx["ABSTAIN_STATIONARY"], cmd_idx["FREEZE"], dom_idx["ROBOT_COMMAND"]
        elif reg == "optical_degradation":
            use_restored = bool(i % 2 == 0)
            a_c = float(rng.uniform(0.80, 0.95))
            l_c = float(rng.uniform(0.0, 0.25))
            restored = 1.0 if use_restored else 0.0
            tap_c, bio_d, noise, agree, pwd = 0.0, float(rng.uniform(0.10, 0.26)), float(rng.uniform(0.15, 0.40)), 0.0, 0.0
            t_ch = ch_idx["RESTORED_AUDIO" if use_restored else "KEYSTROKE_ACOUSTIC"]
            t_cmd, t_dom = cmd_idx[chosen_cmd], dom_idx["ROBOT_COMMAND"]
        else:  # total_blackout
            a_c = float(rng.uniform(0.05, 0.35))
            l_c = float(rng.uniform(0.05, 0.35))
            restored, tap_c, bio_d, noise, agree, pwd = 0.0, 0.0, float(rng.uniform(0.12, 0.28)), float(rng.uniform(0.70, 0.95)), 0.0, 0.0
            t_ch, t_cmd, t_dom = ch_idx["ABSTAIN_STATIONARY"], cmd_idx["IDLE"], dom_idx["AMBIENT_NOISE"]

        scenarios.append(
            RouterScenario(
                scenario_id=i,
                regime=reg,
                split=split,
                features=[a_c, l_c, restored, tap_c, bio_d, noise, agree, pwd],
                target_channel=t_ch,
                target_command=t_cmd,
                target_domain=t_dom,
            )
        )

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for sc in scenarios:
                fh.write(
                    json.dumps(
                        {
                            "scenario_id": sc.scenario_id,
                            "regime": sc.regime,
                            "split": sc.split,
                            "features": sc.features,
                            "target_channel": sc.target_channel,
                            "target_command": sc.target_command,
                            "target_domain": sc.target_domain,
                        }
                    )
                    + "\n"
                )
    return scenarios


def split_scenario_arrays(
    scenarios: List[RouterScenario],
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for split in ("train", "val", "test"):
        sub = [s for s in scenarios if s.split == split]
        x = np.array([s.features for s in sub], dtype=np.float32)
        y_ch = np.array([s.target_channel for s in sub], dtype=np.int64)
        y_cmd = np.array([s.target_command for s in sub], dtype=np.int64)
        out[split] = (x, y_ch, y_cmd)
    return out
