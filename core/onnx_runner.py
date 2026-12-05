from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from core.runtime import apply_thread_caps, create_onnx_session_options, warmup_onnx_session


@dataclass(frozen=True)
class ParityResult:
    max_abs_diff: float
    mean_abs_diff: float
    passed: bool
    providers: List[str]
    warmup_latencies_ms: List[float]


class OnnxRunner:
    """Thread-capped ONNX Runtime wrapper prioritizing DmlExecutionProvider with CPU fallback."""

    def __init__(
        self,
        model_path: pathlib.Path | str,
        preferred_providers: Sequence[str] = ("DmlExecutionProvider", "CPUExecutionProvider"),
        intra_op_threads: int = 2,
        warmup_passes: int = 3,
        sample_inputs: Dict[str, np.ndarray] | None = None,
    ) -> None:
        import onnxruntime as ort

        apply_thread_caps(omp_threads=intra_op_threads, torch_threads=intra_op_threads, cv2_threads=intra_op_threads)
        self.model_path = pathlib.Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        available = set(ort.get_available_providers())
        providers = [p for p in preferred_providers if p in available]
        if "CPUExecutionProvider" not in providers:
            providers.append("CPUExecutionProvider")

        opts = create_onnx_session_options(intra_op_threads=intra_op_threads)
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
        self.active_providers: List[str] = list(self.session.get_providers())
        self.warmup_latencies_ms: List[float] = []
        if sample_inputs is not None:
            self.warmup_latencies_ms = warmup_onnx_session(self.session, sample_inputs, passes=warmup_passes)

    def run(self, inputs: Dict[str, np.ndarray]) -> List[np.ndarray]:
        return [np.asarray(out) for out in self.session.run(None, inputs)]


def verify_onnx_pytorch_parity(
    torch_model: object,
    onnx_path: pathlib.Path | str,
    torch_inputs: Sequence[object],
    atol: float = 1e-4,
    preferred_providers: Sequence[str] = ("CPUExecutionProvider",),
) -> ParityResult:
    """Compare PyTorch forward output against ONNX Runtime output within strict tolerance."""
    import torch

    if isinstance(torch_model, torch.nn.Module):
        torch_model.eval()
    with torch.no_grad():
        pt_out = torch_model(*torch_inputs) if len(torch_inputs) > 1 else torch_model(torch_inputs[0])
    pt_np = pt_out.detach().cpu().numpy() if hasattr(pt_out, "detach") else np.asarray(pt_out)

    runner = OnnxRunner(onnx_path, preferred_providers=preferred_providers, warmup_passes=1)
    input_names = [inp.name for inp in runner.session.get_inputs()]
    ort_feed = {
        name: (t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t))
        for name, t in zip(input_names, torch_inputs)
    }
    warmup = warmup_onnx_session(runner.session, ort_feed, passes=3)
    ort_out = runner.run(ort_feed)[0]

    diff = np.abs(pt_np - ort_out)
    max_diff = float(np.max(diff))
    mean_diff = float(np.mean(diff))
    return ParityResult(
        max_abs_diff=max_diff,
        mean_abs_diff=mean_diff,
        passed=(max_diff < atol),
        providers=runner.active_providers,
        warmup_latencies_ms=warmup,
    )
