from __future__ import annotations

import pathlib
import unittest

from scripts.generate_all_plots import generate_all_verified_plots


class TestGeneratePlots(unittest.TestCase):
    def test_generate_all_verified_plots(self) -> None:
        files = generate_all_verified_plots()
        self.assertGreaterEqual(len(files), 10)
        for f in files:
            p = pathlib.Path(f)
            self.assertTrue(p.exists(), f"Missing generated plot: {p}")
            self.assertGreater(p.stat().st_size, 100)
