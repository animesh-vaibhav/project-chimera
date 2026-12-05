from __future__ import annotations

import unittest

import numpy as np
import torch

from bricks.brick3_low_snr_restorer.baselines import GTCRNRestorer, wiener_filter_16k
from bricks.brick3_low_snr_restorer.loss import CompositeRestorerLoss, MultiResSTFTLoss, si_sdr_loss
from bricks.brick3_low_snr_restorer.paired_collector import align_paired_16k
from bricks.brick3_low_snr_restorer.restorer import BRICK3_SAMPLE_RATE, UNet1DRestorer


class TestBrick3Restorer(unittest.TestCase):
    def test_composite_loss_gtcrn_wiener_and_paired_alignment(self) -> None:
        x = torch.randn(2, 1, BRICK3_SAMPLE_RATE)
        y = torch.randn(2, 1, BRICK3_SAMPLE_RATE)
        loss_fn = CompositeRestorerLoss(0.4, 0.6)
        l_val = loss_fn(x, y)
        self.assertTrue(torch.isfinite(l_val))
        self.assertTrue(torch.isfinite(si_sdr_loss(x, y)))
        self.assertTrue(torch.isfinite(MultiResSTFTLoss()(x, y)))

        gtcrn = GTCRNRestorer()
        self.assertEqual(tuple(gtcrn(x).shape), (2, 1, BRICK3_SAMPLE_RATE))

        t = np.arange(BRICK3_SAMPLE_RATE, dtype=np.float32) / float(BRICK3_SAMPLE_RATE)
        clean = np.exp(-((t - 0.5) ** 2) / (2 * 0.01 ** 2)).astype(np.float32)
        shifted = np.roll(clean, 45)
        aligned = align_paired_16k(clean, shifted)
        self.assertLessEqual(abs(aligned.lag_samples - (-45)), 1)
        self.assertLess(abs(aligned.lag_ms), 5.0)

        w_out = wiener_filter_16k(shifted)
        self.assertEqual(w_out.shape, shifted.shape)
        self.assertTrue(np.all(np.isfinite(w_out)))
