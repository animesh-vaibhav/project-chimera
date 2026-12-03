from pydantic import BaseModel, Field
import time
from typing import Optional

class BaseTelemetry(BaseModel):
    timestamp_ns: int = Field(default_factory=time.perf_counter_ns)
    sequence_id: int = 0

class AudioPacket(BaseTelemetry):
    sample_rate: int = 48000
    channels: int = 2
    peak_amplitude: float = 0.0
    rms_energy: float = 0.0
    degraded_transducer: bool = False
    restored_snr_db: Optional[float] = None

class VisionPacket(BaseTelemetry):
    face_present: bool = False
    lip_viseme_cmd: Optional[str] = None
    rppg_bpm: Optional[float] = None
    rppg_snr_db: Optional[float] = None
    blink_liveness: bool = False
    gaze_zone: str = "CENTER"

class RouterPacket(BaseTelemetry):
    raw_cmd: str = "IDLE"
    routed_cmd: str = "IDLE"
    answer_confidence: float = 0.0
    abstain: bool = False
    auth_status: str = "UNKNOWN"

class FlyBrainPacket(BaseTelemetry):
    dna02_firing: float = 0.0
    p9_firing: float = 0.0
    mdn_firing: float = 0.0
    bio_freeze: bool = False
    sim_time_sec: float = 0.0
    real_time_factor: float = 0.0
