from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict

import numpy as np

from core.config import KillSwitchesConfig
from core.schemas import (
    AudioEventType,
    AudioPacket,
    HardwareStatus,
    TypistBiometricPacket,
    VisionPacket,
)


@dataclass
class KillSwitchSnapshot:
    internal_mic_on: bool
    webcam_on: bool
    degraded_transducer_on: bool
    keyboard_input_on: bool
    synthetic_noise_level: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "internal_mic_on": self.internal_mic_on,
            "webcam_on": self.webcam_on,
            "degraded_transducer_on": self.degraded_transducer_on,
            "keyboard_input_on": self.keyboard_input_on,
            "synthetic_noise_level": self.synthetic_noise_level,
        }


class KillSwitchController:
    """Thread-safe hardware kill-switch & synthetic noise controller."""

    def __init__(self, initial: KillSwitchesConfig | None = None) -> None:
        cfg = initial or KillSwitchesConfig()
        self._lock = threading.RLock()
        self._internal_mic_on = bool(cfg.internal_mic_on)
        self._webcam_on = bool(cfg.webcam_on)
        self._degraded_transducer_on = bool(cfg.degraded_transducer_on)
        self._keyboard_input_on = bool(cfg.keyboard_input_on)
        self._synthetic_noise_level = float(max(0.0, min(0.8, cfg.synthetic_noise_level)))

    def snapshot(self) -> KillSwitchSnapshot:
        with self._lock:
            return KillSwitchSnapshot(
                internal_mic_on=self._internal_mic_on,
                webcam_on=self._webcam_on,
                degraded_transducer_on=self._degraded_transducer_on,
                keyboard_input_on=self._keyboard_input_on,
                synthetic_noise_level=self._synthetic_noise_level,
            )

    def update(
        self,
        *,
        internal_mic_on: bool | None = None,
        webcam_on: bool | None = None,
        degraded_transducer_on: bool | None = None,
        keyboard_input_on: bool | None = None,
        synthetic_noise_level: float | None = None,
    ) -> KillSwitchSnapshot:
        with self._lock:
            if internal_mic_on is not None:
                self._internal_mic_on = bool(internal_mic_on)
            if webcam_on is not None:
                self._webcam_on = bool(webcam_on)
            if degraded_transducer_on is not None:
                self._degraded_transducer_on = bool(degraded_transducer_on)
            if keyboard_input_on is not None:
                self._keyboard_input_on = bool(keyboard_input_on)
            if synthetic_noise_level is not None:
                val = float(synthetic_noise_level)
                if not np.isfinite(val):
                    raise ValueError(f"synthetic_noise_level must be finite, got {synthetic_noise_level!r}")
                self._synthetic_noise_level = float(max(0.0, min(0.8, val)))
            return self.snapshot()

    def gate_audio(self, pkt: AudioPacket) -> AudioPacket:
        snap = self.snapshot()
        if not snap.internal_mic_on and not snap.degraded_transducer_on:
            return pkt.model_copy(
                update={
                    "hardware_status": HardwareStatus.KILLED_BY_SWITCH,
                    "event_type": AudioEventType.SILENCE,
                    "key_token": None,
                    "desk_tap_cmd": None,
                    "top_k": [],
                    "acoustic_probs": None,
                    "peak_amplitude": 0.0,
                    "rms_energy": 0.0,
                }
            )

        updates: Dict[str, object] = {}
        if not snap.internal_mic_on and snap.degraded_transducer_on:
            updates["degraded_transducer"] = True
            updates["hardware_status"] = HardwareStatus.DEGRADED

        if snap.synthetic_noise_level > 0.0:
            attenuation = max(0.05, 1.0 - snap.synthetic_noise_level)
            if pkt.top_k:
                scaled_top = [
                    {**item, "probability": round(float(item.get("probability", 0.0)) * attenuation, 6)}
                    for item in pkt.top_k
                ]
                updates["top_k"] = scaled_top
            if pkt.acoustic_probs:
                n = len(pkt.acoustic_probs)
                uniform = 1.0 / max(1, n)
                w = snap.synthetic_noise_level
                mixed = [(1.0 - w) * float(p) + w * uniform for p in pkt.acoustic_probs]
                s = sum(mixed) or 1.0
                updates["acoustic_probs"] = [m / s for m in mixed]
            if snap.synthetic_noise_level >= 0.65 and pkt.hardware_status == HardwareStatus.ACTIVE:
                updates["hardware_status"] = HardwareStatus.DEGRADED

        return pkt.model_copy(update=updates) if updates else pkt

    def gate_vision(self, pkt: VisionPacket) -> VisionPacket:
        snap = self.snapshot()
        if not snap.webcam_on:
            return pkt.model_copy(
                update={
                    "hardware_status": HardwareStatus.KILLED_BY_SWITCH,
                    "face_present": False,
                    "lip_viseme_cmd": None,
                    "lip_cmd_confidence": 0.0,
                    "rppg_bpm": None,
                    "rppg_snr_db": None,
                    "blink_liveness": False,
                }
            )
        if snap.synthetic_noise_level > 0.0 and pkt.lip_cmd_confidence > 0.0:
            attenuation = max(0.05, 1.0 - 0.85 * snap.synthetic_noise_level)
            return pkt.model_copy(
                update={"lip_cmd_confidence": round(float(pkt.lip_cmd_confidence) * attenuation, 6)}
            )
        return pkt

    def gate_biometric(self, pkt: TypistBiometricPacket) -> TypistBiometricPacket:
        snap = self.snapshot()
        if not snap.keyboard_input_on and not snap.internal_mic_on:
            return pkt.model_copy(
                update={
                    "hardware_status": HardwareStatus.KILLED_BY_SWITCH,
                    "user_id": "UNKNOWN",
                    "cosine_distance": None,
                    "is_genuine_candidate": False,
                }
            )
        if not snap.keyboard_input_on and pkt.timing_source == "hybrid_ipi_dwell":
            return pkt.model_copy(update={"timing_source": "acoustic_ipi_only"})
        return pkt
