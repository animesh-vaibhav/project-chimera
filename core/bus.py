from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List

from core.schemas import (
    AudioPacket,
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
        self.history: Deque[Dict[str, Any]] = deque(maxlen=ring_maxlen)
        self._subscribers: List[Callable[[str, Any], None]] = []

    def set_brick_status(self, brick_id: str, status: HardwareStatus) -> None:
        with self._lock:
            self.brick_status[brick_id] = status

    def publish_audio(self, pkt: AudioPacket) -> None:
        with self._lock:
            self.latest_audio = pkt
            self.brick_status["brick1_audio"] = pkt.hardware_status
            self._append_and_notify("audio", pkt)

    def publish_vision(self, pkt: VisionPacket) -> None:
        with self._lock:
            self.latest_vision = pkt
            self.brick_status["brick2_vision"] = pkt.hardware_status
            self._append_and_notify("vision", pkt)

    def publish_biometric(self, pkt: TypistBiometricPacket) -> None:
        with self._lock:
            self.latest_biometric = pkt
            self.brick_status["brick1_biometric"] = pkt.hardware_status
            self._append_and_notify("biometric", pkt)

    def publish_router(self, pkt: RouterPacket) -> None:
        with self._lock:
            self.latest_router = pkt
            self.brick_status["brick4_router"] = pkt.hardware_status
            self._append_and_notify("router", pkt)

    def publish_flybrain(self, pkt: FlyBrainPacket) -> None:
        with self._lock:
            self.latest_flybrain = pkt
            self.brick_status["brick5_6_fly"] = pkt.hardware_status
            self._append_and_notify("flybrain", pkt)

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
            }

    def subscribe(self, callback: Callable[[str, Any], None]) -> None:
        with self._lock:
            self._subscribers.append(callback)


bus = TelemetryBus()