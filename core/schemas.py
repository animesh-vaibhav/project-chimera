from __future__ import annotations

import time
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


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


class BaseTelemetry(BaseModel):
    timestamp_ns: int = Field(default_factory=time.perf_counter_ns)
    sequence_id: int = 0
    hardware_status: HardwareStatus = HardwareStatus.ACTIVE
    inference_latency_ms: float = 0.0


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


class VisionPacket(BaseTelemetry):
    face_present: bool = False
    lip_viseme_cmd: Optional[str] = None
    lip_cmd_confidence: float = 0.0
    rppg_bpm: Optional[float] = None
    rppg_snr_db: Optional[float] = None
    blink_liveness: bool = False
    gaze_zone: str = "CENTER"


class TypistBiometricPacket(BaseTelemetry):
    user_id: str = "UNKNOWN"
    cosine_distance: Optional[float] = None
    eer_threshold: float = 0.34
    is_genuine_candidate: bool = False
    timing_source: str = "hybrid_ipi_dwell"


class RouterPacket(BaseTelemetry):
    raw_cmd: str = "IDLE"
    routed_cmd: str = "IDLE"
    text_domain: str = "AMBIENT_NOISE"
    winning_channel: str = "ABSTAIN_STATIONARY"
    answer_confidence: float = 0.0
    system_trust_score: float = 0.0
    abstain: bool = True
    auth_status: str = "UNKNOWN"


class FlyBrainPacket(BaseTelemetry):
    runtime_profile: str = "live_subconnectome"
    dna02_firing: float = 0.0
    p9_firing: float = 0.0
    mdn_firing: float = 0.0
    bio_freeze: bool = False
    sim_time_sec: float = 0.0
    real_time_factor: float = 0.0