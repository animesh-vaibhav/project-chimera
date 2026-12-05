from __future__ import annotations

import json
import os
import pathlib
import time
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np

from core.bus import TelemetryBus
from core.schemas import HardwareStatus


def apply_thread_caps(omp_threads: int = 2, torch_threads: int = 2, cv2_threads: int = 2) -> Dict[str, int]:
    """Enforce bounded per-process CPU thread counts before live execution."""
    for env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_key] = str(omp_threads)

    applied = {"omp": omp_threads, "torch": torch_threads, "cv2": cv2_threads}
    try:
        import torch

        torch.set_num_threads(torch_threads)
        applied["torch"] = int(torch.get_num_threads())
    except Exception:
        pass

    try:
        import cv2

        cv2.setNumThreads(cv2_threads)
        applied["cv2"] = int(cv2.getNumThreads())
    except Exception:
        pass

    return applied


def create_onnx_session_options(intra_op_threads: int = 2) -> Any:
    """Create thread-capped ONNX Runtime SessionOptions."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_threads
    opts.inter_op_num_threads = 1
    return opts


def warmup_onnx_session(
    session: Any,
    sample_inputs: Dict[str, np.ndarray],
    passes: int = 3,
) -> List[float]:
    """Execute dummy warmup passes on an ONNX session and return latencies in ms."""
    latencies_ms: List[float] = []
    for _ in range(max(1, passes)):
        t0 = time.perf_counter()
        session.run(None, sample_inputs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return latencies_ms


class FaultIsolatedWorker:
    """Run a brick step with exception isolation so sensor failures mark HARDWARE_MISSING."""

    def __init__(self, brick_id: str, bus: TelemetryBus, fn: Callable[[], Any]) -> None:
        self.brick_id = brick_id
        self.bus = bus
        self.fn = fn
        self.error_count = 0
        self.last_error: Optional[str] = None

    def step(self) -> Optional[Any]:
        try:
            result = self.fn()
            return result
        except Exception as exc:
            self.error_count += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.bus.set_brick_status(self.brick_id, HardwareStatus.HARDWARE_MISSING)
            return None


class SessionReplayer:
    """Deterministic JSONL session recorder and replay reader."""

    def __init__(self, path: pathlib.Path | str) -> None:
        self.path = pathlib.Path(path)

    def write_records(self, snapshots: Iterable[Dict[str, Any]]) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with self.path.open("w", encoding="utf-8") as fh:
            for snap in snapshots:
                fh.write(json.dumps(snap) + "\n")
                count += 1
        return count

    def read_records(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        out: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out


if __name__ == "__main__":
    import onnxruntime as ort
    from core.config import load_chimera_config

    cfg = load_chimera_config()
    caps = apply_thread_caps(
        omp_threads=cfg.project.thread_caps.omp_num_threads,
        torch_threads=cfg.project.thread_caps.torch_num_threads,
    )
    print(f"CHIMERA runtime caps={caps} | ORT={ort.__version__} | providers={ort.get_available_providers()}")
