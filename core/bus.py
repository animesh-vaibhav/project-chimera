from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List

from core.schemas import (
    AudioPacket,
    BaseTelemetry,
    FlyBrainPacket,
    HardwareStatus,
    RouterPacket,
    TypistBiometricPacket,
    VisionPacket,
)


class TelemetryBus:
    def __init__(self, ring_maxlen: int = 32) -> None:
        self._lock = threading.RLock()
        self.latest_audio = AudioPacket()
        self.latest_vision = VisionPacket()
        self.latest_biometric = TypistBiometricPacket()
        self.latest_router = RouterPacket()
        self.latest_flybrain = FlyBrainPacket()
        self.brick_status: Dict[str, HardwareStatus] = {}
        self._last_timestamp_ns: Dict[str, int] = {}
        self.rejected_packet_count: int = 0
        self.history: Deque[Dict[str, Any]] = deque(maxlen=ring_maxlen)
        self._subscribers: List[Callable[[str, Any], None]] = []

    def set_brick_status(self, brick_id: str, status: HardwareStatus) -> None:
        with self._lock:
            self.brick_status[brick_id] = status

    def _validate_and_track(self, channel: str, pkt: BaseTelemetry, model_cls: type[BaseTelemetry]) -> BaseTelemetry:
        validated = model_cls.model_validate(pkt.model_dump())
        last_ts = self._last_timestamp_ns.get(channel, -1)
        if validated.timestamp_ns < last_ts:
            self.rejected_packet_count += 1
            raise ValueError(
                f"Non-monotonic timestamp for channel '{channel}': "
                f"{validated.timestamp_ns} < {last_ts}"
            )
        self._last_timestamp_ns[channel] = validated.timestamp_ns
        return validated

    def publish_audio(self, pkt: AudioPacket) -> None:
        with self._lock:
            validated = self._validate_and_track("audio", pkt, AudioPacket)
            assert isinstance(validated, AudioPacket)
            self.latest_audio = validated
            self.brick_status["brick1_audio"] = validated.hardware_status
            self._append_and_notify("audio", validated)

    def publish_vision(self, pkt: VisionPacket) -> None:
        with self._lock:
            validated = self._validate_and_track("vision", pkt, VisionPacket)
            assert isinstance(validated, VisionPacket)
            self.latest_vision = validated
            self.brick_status["brick2_vision"] = validated.hardware_status
            self._append_and_notify("vision", validated)

    def publish_biometric(self, pkt: TypistBiometricPacket) -> None:
        with self._lock:
            validated = self._validate_and_track("biometric", pkt, TypistBiometricPacket)
            assert isinstance(validated, TypistBiometricPacket)
            self.latest_biometric = validated
            self.brick_status["brick1_biometric"] = validated.hardware_status
            self._append_and_notify("biometric", validated)

    def publish_router(self, pkt: RouterPacket) -> None:
        with self._lock:
            validated = self._validate_and_track("router", pkt, RouterPacket)
            assert isinstance(validated, RouterPacket)
            self.latest_router = validated
            self.brick_status["brick4_router"] = validated.hardware_status
            self._append_and_notify("router", validated)

    def publish_flybrain(self, pkt: FlyBrainPacket) -> None:
        with self._lock:
            validated = self._validate_and_track("flybrain", pkt, FlyBrainPacket)
            assert isinstance(validated, FlyBrainPacket)
            self.latest_flybrain = validated
            self.brick_status["brick5_6_fly"] = validated.hardware_status
            self._append_and_notify("flybrain", validated)

    def _append_and_notify(self, channel: str, data: Any) -> None:
        snap = {
            "timestamp_ns": time.perf_counter_ns(),
            "channel": channel,
            "audio": self.latest_audio.model_dump(),
            "vision": self.latest_vision.model_dump(),
            "biometric": self.latest_biometric.model_dump(),
            "router": self.latest_router.model_dump(),
            "flybrain": self.latest_flybrain.model_dump(),
            "brick_status": {k: v.value for k, v in self.brick_status.items()},
        }
        self.history.append(snap)
        subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(channel, data)
            except Exception:
                pass

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "timestamp_ns": time.perf_counter_ns(),
                "audio": self.latest_audio.model_dump(),
                "vision": self.latest_vision.model_dump(),
                "biometric": self.latest_biometric.model_dump(),
                "router": self.latest_router.model_dump(),
                "flybrain": self.latest_flybrain.model_dump(),
                "brick_status": {k: v.value for k, v in self.brick_status.items()},
                "history_len": len(self.history),
                "rejected_packet_count": self.rejected_packet_count,
            }

    def subscribe(self, callback: Callable[[str, Any], None]) -> None:
        with self._lock:
            self._subscribers.append(callback)


bus = TelemetryBus()
