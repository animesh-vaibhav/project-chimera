from __future__ import annotations

import math
import time
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class HardwareStatus(str, Enum):
    ACTIVE = "ACTIVE"
    DEGRADED = "DEGRADED"
    KILLED_BY_SWITCH = "KILLED_BY_SWITCH"
    HARDWARE_MISSING = "HARDWARE_MISSING"


class AudioEventType(str, Enum):
    KEYSTROKE = "KEYSTROKE"
    DESK_TAP = "DESK_TAP"
    AMBIENT_THUD = "AMBIENT_THUD"
    SILENCE = "SILENCE"


class WinningChannel(str, Enum):
    KEYSTROKE_ACOUSTIC = "KEYSTROKE_ACOUSTIC"
    LIP_KINEMATIC = "LIP_KINEMATIC"
    RESTORED_AUDIO = "RESTORED_AUDIO"
    DESK_SURFACE_TAP = "DESK_SURFACE_TAP"
    FUSED_MULTIMODAL = "FUSED_MULTIMODAL"
    ABSTAIN_STATIONARY = "ABSTAIN_STATIONARY"


class TextDomain(str, Enum):
    ENGLISH_PROSE = "ENGLISH_PROSE"
    ROBOT_COMMAND = "ROBOT_COMMAND"
    PASSWORD_OR_CODE = "PASSWORD_OR_CODE"
    AMBIENT_NOISE = "AMBIENT_NOISE"


class RobotCommand(str, Enum):
    IDLE = "IDLE"
    WALK = "WALK"
    STOP = "STOP"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    BACK = "BACK"
    FORAGE = "FORAGE"
    GROOM = "GROOM"
    FREEZE = "FREEZE"


def _require_finite(value: Optional[float], field_name: str) -> Optional[float]:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite (got {value!r})")
    return value


class PredictionCandidate(BaseModel):
    token: str
    probability: float

    @field_validator("probability")
    @classmethod
    def _validate_prob(cls, v: float) -> float:
        _require_finite(v, "probability")
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"probability must be in [0, 1], got {v}")
        return float(v)


class BaseTelemetry(BaseModel):
    timestamp_ns: int = Field(default_factory=time.perf_counter_ns)
    sequence_id: int = 0
    hardware_status: HardwareStatus = HardwareStatus.ACTIVE
    inference_latency_ms: float = 0.0

    @field_validator("timestamp_ns", "sequence_id")
    @classmethod
    def _non_negative_int(cls, v: int, info: Any) -> int:
        if v < 0:
            raise ValueError(f"{info.field_name} must be non-negative, got {v}")
        return int(v)

    @field_validator("inference_latency_ms")
    @classmethod
    def _finite_latency(cls, v: float) -> float:
        _require_finite(v, "inference_latency_ms")
        if v < 0.0:
            raise ValueError(f"inference_latency_ms must be >= 0, got {v}")
        return float(v)


class AudioPacket(BaseTelemetry):
    sample_rate: int = 48000
    channels: int = 2
    peak_amplitude: float = 0.0
    rms_energy: float = 0.0
    clipped_samples: int = 0
    event_type: AudioEventType = AudioEventType.SILENCE
    key_token: Optional[str] = None
    desk_tap_cmd: Optional[str] = None
    tdoa_lag_samples: Optional[float] = None
    degraded_transducer: bool = False
    restored_snr_db: Optional[float] = None
    top_k: List[Dict[str, Any]] = Field(default_factory=list)
    acoustic_probs: Optional[List[float]] = None

    @field_validator("peak_amplitude", "rms_energy", "tdoa_lag_samples", "restored_snr_db")
    @classmethod
    def _finite_audio_floats(cls, v: Optional[float], info: Any) -> Optional[float]:
        return _require_finite(v, info.field_name)

    @field_validator("acoustic_probs")
    @classmethod
    def _validate_acoustic_probs(cls, v: Optional[List[float]]) -> Optional[List[float]]:
        if v is None:
            return None
        for idx, p in enumerate(v):
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                raise ValueError(f"acoustic_probs[{idx}] invalid: {p!r}")
        return [float(p) for p in v]


class VisionPacket(BaseTelemetry):
    face_present: bool = False
    lip_viseme_cmd: Optional[str] = None
    lip_cmd_confidence: float = 0.0
    rppg_bpm: Optional[float] = None
    rppg_snr_db: Optional[float] = None
    blink_liveness: bool = False
    gaze_zone: str = "CENTER"

    @field_validator("lip_cmd_confidence", "rppg_bpm", "rppg_snr_db")
    @classmethod
    def _finite_vision_floats(cls, v: Optional[float], info: Any) -> Optional[float]:
        return _require_finite(v, info.field_name)


class TypistBiometricPacket(BaseTelemetry):
    user_id: str = "UNKNOWN"
    cosine_distance: Optional[float] = None
    eer_threshold: float = 0.34
    is_genuine_candidate: bool = False
    timing_source: str = "hybrid_ipi_dwell"

    @field_validator("cosine_distance", "eer_threshold")
    @classmethod
    def _finite_bio_floats(cls, v: Optional[float], info: Any) -> Optional[float]:
        return _require_finite(v, info.field_name)


class RouterPacket(BaseTelemetry):
    raw_cmd: str = "IDLE"
    routed_cmd: str = "IDLE"
    text_domain: str = "AMBIENT_NOISE"
    winning_channel: str = "ABSTAIN_STATIONARY"
    answer_confidence: float = 0.0
    system_trust_score: float = 0.0
    abstain: bool = True
    auth_status: str = "UNKNOWN"
    nlp_bypassed: bool = False

    @field_validator("answer_confidence", "system_trust_score")
    @classmethod
    def _finite_router_floats(cls, v: float, info: Any) -> float:
        _require_finite(v, info.field_name)
        return float(v)


class FlyBrainPacket(BaseTelemetry):
    runtime_profile: str = "live_subconnectome"
    dna02_firing: float = 0.0
    p9_firing: float = 0.0
    mdn_firing: float = 0.0
    bio_freeze: bool = False
    sim_time_sec: float = 0.0
    real_time_factor: float = 0.0

    @field_validator("dna02_firing", "p9_firing", "mdn_firing", "sim_time_sec", "real_time_factor")
    @classmethod
    def _finite_fly_floats(cls, v: float, info: Any) -> float:
        _require_finite(v, info.field_name)
        return float(v)
