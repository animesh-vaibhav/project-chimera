from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import snntorch as snn

from core.schemas import FlyBrainPacket, HardwareStatus, RobotCommand, RouterPacket

LIVE_MIN_NEURONS = 2000
LIVE_MAX_NEURONS = 5000


@dataclass(frozen=True)
class OfflineConnectomeBenchmarkConfig:
    """Configuration metadata for the offline full-brain benchmark (not for live loop)."""

    dataset_source: str = "FlyWire_v783"
    n_neurons: int = 139255
    ablation_modes: Tuple[str, ...] = ("real_connectome", "shuffled_null", "mlp_baseline")
    dropout_levels: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    n_seeds: int = 10


class LiveSubConnectomeSNN(nn.Module):
    """Brick 5 live sub-connectome (2k-5k LIF neurons, sparse COO matrix)."""

    def __init__(self, n_neurons: int = 2400, beta: float = 0.85, seed: int = 42) -> None:
        super().__init__()
        if not (LIVE_MIN_NEURONS <= n_neurons <= LIVE_MAX_NEURONS):
            raise ValueError(
                f"Live sub-connectome must stay in [{LIVE_MIN_NEURONS}, {LIVE_MAX_NEURONS}] neurons, got {n_neurons}"
            )
        self.n_neurons = n_neurons
        self.lif = snn.Leaky(beta=beta)

        gen = torch.Generator().manual_seed(seed)
        n_edges = n_neurons * 6
        rows = torch.randint(0, n_neurons, (n_edges,), generator=gen)
        cols = torch.randint(0, n_neurons, (n_edges,), generator=gen)
        signs = torch.where(torch.rand(n_edges, generator=gen) > 0.2, 1.0, -1.0)
        vals = signs * (0.05 + 0.05 * torch.rand(n_edges, generator=gen))
        idx = torch.stack([rows, cols], dim=0)
        self.weight_coo = torch.sparse_coo_tensor(idx, vals, (n_neurons, n_neurons)).coalesce()
        self.mem = self.lif.init_leaky()

    def step_from_router(self, router_pkt: RouterPacket, n_steps: int = 5) -> FlyBrainPacket:
        t0 = time.perf_counter()
        cmd = router_pkt.routed_cmd
        bio_freeze = cmd == RobotCommand.FREEZE.value

        inp = torch.zeros(self.n_neurons, dtype=torch.float32)
        if bio_freeze:
            inp[300:400] = 1.0
        elif cmd == RobotCommand.WALK.value:
            inp[0:100] = 1.0
        elif cmd == RobotCommand.LEFT.value:
            inp[100:150] = 1.0
        elif cmd == RobotCommand.RIGHT.value:
            inp[150:200] = 1.0
        elif cmd == RobotCommand.BACK.value:
            inp[200:300] = 1.0

        spk_acc = torch.zeros(self.n_neurons, dtype=torch.float32)
        if self.mem is None or not isinstance(self.mem, torch.Tensor) or self.mem.shape != inp.shape:
            self.mem = torch.zeros_like(inp)

        with torch.no_grad():
            for _ in range(n_steps):
                syn = torch.sparse.mm(self.weight_coo, inp.unsqueeze(1)).squeeze(1)
                spk, self.mem = self.lif(inp + 0.25 * syn, self.mem)
                spk_acc += spk

        rates = spk_acc / float(n_steps)
        p9_rate = float(rates[0:100].mean().item())
        dna02_bias = float(rates[100:150].mean().item() - rates[150:200].mean().item())
        mdn_rate = float(rates[200:300].mean().item())
        dt_ms = (time.perf_counter() - t0) * 1000.0

        return FlyBrainPacket(
            sequence_id=router_pkt.sequence_id,
            hardware_status=HardwareStatus.ACTIVE,
            inference_latency_ms=dt_ms,
            runtime_profile="live_subconnectome",
            dna02_firing=dna02_bias,
            p9_firing=p9_rate,
            mdn_firing=mdn_rate,
            bio_freeze=bio_freeze,
            sim_time_sec=router_pkt.sequence_id * 0.2,
            real_time_factor=min(10.0, 200.0 / max(dt_ms, 0.1)),
        )
