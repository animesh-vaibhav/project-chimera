from __future__ import annotations

import json
import pathlib
from typing import Dict, List

from core.schemas import RouterPacket


class ActiveEdgeCaseHarvester:
    """Serializes uncertain ABSTAIN boundary cases (0.65 <= conf <= 0.72) for local adaptation."""

    def __init__(
        self,
        queue_path: pathlib.Path = pathlib.Path("data/active_queue/harvested_edge_cases.jsonl"),
        low_conf: float = 0.65,
        high_conf: float = 0.72,
    ) -> None:
        self.queue_path = pathlib.Path(queue_path)
        self.low_conf = low_conf
        self.high_conf = high_conf
        self.harvested_count = 0

    def maybe_harvest(self, pkt: RouterPacket, extra_context: Dict[str, object] | None = None) -> bool:
        if not pkt.abstain:
            return False
        if not (self.low_conf <= pkt.answer_confidence <= self.high_conf):
            return False
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "sequence_id": pkt.sequence_id,
            "raw_cmd": pkt.raw_cmd,
            "answer_confidence": pkt.answer_confidence,
            "text_domain": pkt.text_domain,
            "context": extra_context or {},
        }
        with self.queue_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.harvested_count += 1
        return True

    def load_all(self) -> List[Dict[str, object]]:
        if not self.queue_path.exists():
            return []
        return [json.loads(line) for line in self.queue_path.read_text(encoding="utf-8").splitlines() if line.strip()]
