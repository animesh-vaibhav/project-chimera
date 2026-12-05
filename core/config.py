from __future__ import annotations

import pathlib
from typing import Dict, List, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class ThreadCapsConfig(BaseModel):
    omp_num_threads: int = Field(default=2, ge=1, le=8)
    torch_num_threads: int = Field(default=2, ge=1, le=8)
    onnx_intra_op_threads: int = Field(default=2, ge=1, le=8)
    warmup_passes: int = Field(default=3, ge=1, le=10)


class ProjectConfig(BaseModel):
    name: str = "Project CHIMERA"
    version: str = "2.0.0"
    mode: Literal["live", "replay"] = "live"
    replay_session_path: str = "experiments/system_pnc_integration/demo_backup.jsonl"
    onnx_provider: str = "DmlExecutionProvider"
    thread_caps: ThreadCapsConfig = Field(default_factory=ThreadCapsConfig)


class NetworkConfig(BaseModel):
    ui_host: str = "127.0.0.1"
    ui_port: int = Field(default=8765, ge=1024, le=65535)
    sim_cmd_port: int = Field(default=9876, ge=1024, le=65535)
    sim_pose_port: int = Field(default=9877, ge=1024, le=65535)


class AudioHardwareConfig(BaseModel):
    sample_rate: int = 48000
    channels: int = 2
    bit_depth: int = 24
    slice_ms: int = 250
    pre_peak_ms: int = 30
    post_peak_ms: int = 220
    highpass_cutoff_hz: int = 100
    target_peak_range: List[float] = Field(default_factory=lambda: [0.30, 0.85])
    max_clipped_samples: int = 0

    @field_validator("sample_rate")
    @classmethod
    def _require_48khz(cls, v: int) -> int:
        if v != 48000:
            raise ValueError(f"Brick 1 capture sample_rate must remain 48000 Hz, got {v}")
        return v

    @field_validator("channels")
    @classmethod
    def _require_stereo(cls, v: int) -> int:
        if v != 2:
            raise ValueError(f"Brick 1 capture must remain stereo (channels=2), got {v}")
        return v


class VisionHardwareConfig(BaseModel):
    fps: int = 30
    resolution: List[int] = Field(default_factory=lambda: [640, 480])
    lip_roi_size: List[int] = Field(default_factory=lambda: [96, 96])
    landmarker_bundle: str = "assets/face_landmarker.task"
    live_mode: Literal["LIVE_STREAM", "VIDEO"] = "LIVE_STREAM"
    offline_mode: Literal["LIVE_STREAM", "VIDEO"] = "VIDEO"


class TelemetryBusConfig(BaseModel):
    tick_rate_hz: int = 5
    ring_buffer_maxlen: int = Field(default=3, ge=1, le=256)


class HardwareConfig(BaseModel):
    audio: AudioHardwareConfig = Field(default_factory=AudioHardwareConfig)
    vision: VisionHardwareConfig = Field(default_factory=VisionHardwareConfig)
    telemetry_bus: TelemetryBusConfig = Field(default_factory=TelemetryBusConfig)


class KillSwitchesConfig(BaseModel):
    internal_mic_on: bool = True
    webcam_on: bool = True
    degraded_transducer_on: bool = False
    keyboard_input_on: bool = True
    synthetic_noise_level: float = Field(default=0.0, ge=0.0, le=1.0)


class Brick1Config(BaseModel):
    enabled: bool = True
    canonical_classes: int = 37
    backbone: str = "coatnet_0"
    feature_ablation_modes: List[str] = Field(default_factory=list)
    active_feature_mode: str = "linear_stft_ipd"
    input_channels: int = 3
    nlp_decoder: str = "qwerty_beam"
    nlp_temperatures: List[float] = Field(default_factory=lambda: [0.0, 0.2, 0.7, 1.2])
    typist_backbone: str = "ecapa_tdnn_bigru"
    triplet_margin: float = 0.20
    eer_threshold: float = 0.34
    silence_control_verified: bool = False
    stage0_event_classes: List[str] = Field(default_factory=lambda: ["KEYSTROKE", "DESK_TAP", "AMBIENT_THUD"])
    desk_tap_subbrick: Dict[str, object] = Field(default_factory=dict)


class Brick2Config(BaseModel):
    enabled: bool = True
    backend: str = "blendshape_tcn"
    kinematic_feature_dim: int = 156
    commands: List[str] = Field(
        default_factory=lambda: ["WALK", "STOP", "LEFT", "RIGHT", "BACK", "FORAGE", "GROOM", "FREEZE"]
    )
    include_idle_class: bool = True
    rppg_min_snr_db: float = 3.5
    fuse_blink_liveness: bool = True

    @field_validator("commands")
    @classmethod
    def _validate_8_commands(cls, v: List[str]) -> List[str]:
        if len(v) != 8:
            raise ValueError(f"Brick 2 must define exactly 8 silent commands (+ IDLE), got {len(v)}")
        return v


class Brick3Config(BaseModel):
    enabled: bool = False
    capture_mode: str = "degraded_sim"
    derived_sample_rate: int = 16000
    derived_channels: int = 1
    backbones: List[str] = Field(default_factory=lambda: ["wiener", "unet_1d", "gtcrn"])
    active_backbone: str = "gtcrn"
    loss_weights: Dict[str, float] = Field(default_factory=lambda: {"si_sdr": 0.4, "multi_res_stft": 0.6})


class Brick4Config(BaseModel):
    enabled: bool = True
    model_id: str = "convaiinnovations/laya"
    confidence_metric: Literal["answer_confidence"] = "answer_confidence"
    abstain_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    impostor_lockout_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    max_choices_per_head: int = Field(default=10, ge=2, le=10)
    winning_channels: List[str] = Field(default_factory=list)
    text_domains: List[str] = Field(default_factory=list)

    @field_validator("winning_channels", "text_domains")
    @classmethod
    def _enforce_max_10(cls, v: List[str], info: object) -> List[str]:
        if len(v) > 10:
            raise ValueError(f"Brick 4 head '{getattr(info, 'field_name', 'head')}' exceeds <=10 cap: {len(v)}")
        return v


class Brick5Config(BaseModel):
    enabled: bool = True
    runtime_profile: Literal["live_subconnectome", "full_offline_benchmark"] = "live_subconnectome"
    sparse_format: Literal["coo", "csr"] = "coo"
    ablation_mode: str = "real_connectome"
    dopamine_plasticity: bool = True


class Brick6Config(BaseModel):
    enabled: bool = True
    viewer: Literal["mujoco_native", "headless_stream"] = "mujoco_native"
    bio_freeze_on_lockout: bool = True


class BricksConfig(BaseModel):
    brick1_acoustic_key_id: Brick1Config = Field(default_factory=Brick1Config)
    brick2_visual_lips_rppg: Brick2Config = Field(default_factory=Brick2Config)
    brick3_low_snr_restorer: Brick3Config = Field(default_factory=Brick3Config)
    brick4_laya_router: Brick4Config = Field(default_factory=Brick4Config)
    brick5_flybrain_snn: Brick5Config = Field(default_factory=Brick5Config)
    brick6_neuromechfly: Brick6Config = Field(default_factory=Brick6Config)


class ChimeraConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    hardware_kill_switches: KillSwitchesConfig = Field(default_factory=KillSwitchesConfig)
    bricks: BricksConfig = Field(default_factory=BricksConfig)


def load_chimera_config(path: pathlib.Path | str = "chimera_config.yaml") -> ChimeraConfig:
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    return ChimeraConfig.model_validate(raw or {})
