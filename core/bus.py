import asyncio
import time
from typing import Dict, Any, Callable, List
from core.schemas import AudioPacket, VisionPacket, RouterPacket, FlyBrainPacket

class TelemetryBus:
    def __init__(self):
        self.latest_audio = AudioPacket()
        self.latest_vision = VisionPacket()
        self.latest_router = RouterPacket()
        self.latest_flybrain = FlyBrainPacket()
        self._subscribers: List[Callable[[Dict[str, Any]], None]] = []
        self._running = False

    def publish_audio(self, pkt: AudioPacket):
        self.latest_audio = pkt
        self._notify('audio', pkt)

    def publish_vision(self, pkt: VisionPacket):
        self.latest_vision = pkt
        self._notify('vision', pkt)

    def publish_router(self, pkt: RouterPacket):
        self.latest_router = pkt
        self._notify('router', pkt)

    def publish_flybrain(self, pkt: FlyBrainPacket):
        self.latest_flybrain = pkt
        self._notify('flybrain', pkt)

    def get_snapshot(self) -> Dict[str, Any]:
        return {
            'timestamp_ns': time.perf_counter_ns(),
            'audio': self.latest_audio.model_dump(),
            'vision': self.latest_vision.model_dump(),
            'router': self.latest_router.model_dump(),
            'flybrain': self.latest_flybrain.model_dump(),
        }

    def subscribe(self, callback: Callable[[str, Any], None]):
        self._subscribers.append(callback)

    def _notify(self, channel: str, data: Any):
        for cb in self._subscribers:
            try:
                cb(channel, data)
            except Exception:
                pass

bus = TelemetryBus()
