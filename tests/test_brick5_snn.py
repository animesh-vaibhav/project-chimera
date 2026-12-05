from __future__ import annotations

import unittest

import numpy as np
import torch

from bricks.brick5_flybrain_snn.ablations import MLPConnectomeBaseline, maslov_sneppen_rewire, run_dropout_ablation
from bricks.brick5_flybrain_snn.connectome_loader import load_subconnectome_graph
from bricks.brick5_flybrain_snn.dopamine_plasticity import DopamineThreeFactorPlasticity
from bricks.brick5_flybrain_snn.encoders import poisson_rate_encode, temporal_ipi_latency_encode


class TestBrick5SNN(unittest.TestCase):
    def test_connectome_encoders_plasticity_and_ablations(self) -> None:
        graph = load_subconnectome_graph(n_neurons=2400)
        coo = graph.to_sparse_coo()
        self.assertEqual(tuple(coo.shape), (2400, 2400))

        null_g = maslov_sneppen_rewire(graph, n_swaps=500, seed=1)
        self.assertEqual(len(null_g.edge_src), len(graph.edge_src))

        spk_rate = poisson_rate_encode(np.full(10, 80.0), steps=50)
        spk_ipi = temporal_ipi_latency_encode(np.array([5.0, 12.0, 25.0]), n_neurons=10, steps=50)
        self.assertEqual(tuple(spk_rate.shape), (50, 10))
        self.assertEqual(tuple(spk_ipi.shape), (50, 10))

        plast = DopamineThreeFactorPlasticity(n_kc=10, n_mbon=4)
        w0 = plast.weights.clone()
        w1 = plast.step(torch.ones(10), torch.ones(4), dopamine_signal=0.8)
        self.assertGreater(float(torch.norm(w1 - w0).item()), 0.0)

        mlp = MLPConnectomeBaseline()
        self.assertEqual(tuple(mlp(torch.zeros(2, 16)).shape), (2, 4))

        abl = run_dropout_ablation(graph, dropout_levels=(0.0, 0.3), n_seeds=5)
        self.assertEqual(len(abl["per_level"]), 2)
        self.assertGreaterEqual(abl["per_level"][0]["real_mean"], abl["per_level"][0]["null_mean"])
