"""Offline tests of the bounded family and released matched panel."""

from pathlib import Path
import unittest

import numpy as np
import bounded_cases as b
from noise_score import BUNDLES, load_records, match, matched_delta
from scenarios import digest

ROOT = Path("results/noise")


class BoundedTest(unittest.TestCase):
    def test_kinematics(self):
        sig = set()
        for m in range(16):
            for s in range(16):
                truth = b.trajectory(m, s)
                sig.add(tuple(truth[0]))
                self.assertLess(
                    np.max(np.linalg.norm(np.diff(truth[:, 2:], axis=0) * 10, axis=1)), 12
                )
                t = np.linspace(0, 5, 101)
                _, _, _, g = b.initial(m, s)
                self.assertLess(np.max(np.linalg.norm(g * b.command(m, t), axis=-1)), 12)
                h = 1.0e-5
                fd = (b.state(m, s, b.T + h) - b.state(m, s, b.T - h)) / (2 * h)
                np.testing.assert_allclose(fd[:, :2], truth[:, 2:], atol=1.0e-5)
                self.assertEqual(b.make(m, 0, s).truth, b.make(m, 17, s).truth)
        self.assertEqual(len(sig), 256)

    def test_archive_alignment(self):
        for name, (src, path) in BUNDLES.items():
            with np.load(ROOT / path, allow_pickle=False) as z:
                self.assertEqual(len(set(z["input_hashes"].ravel())), 4608)
                self.assertTrue(np.isfinite(z["estimates"]).all())
                for m, p, s in src.panel():
                    c = src.make(m, p, s)
                    self.assertEqual(digest(c.blind()), z["input_hashes"][m, p, s])
                    np.testing.assert_allclose(c.truth[-1], z["truth"][m, p, s])

    def test_panel(self):
        for name, (src, path) in BUNDLES.items():
            logs = load_records(ROOT / (name + ".jsonl"))
            data, grid, methods = match(src, ROOT / path, logs)
            self.assertEqual(len(data), 96 if name == "shape" else 32)
            self.assertEqual(grid.shape, (16, 18, 16, 2))
            self.assertEqual(len(methods), 18)
            for x in matched_delta(name, data, methods):
                if x["p"] == 0:
                    self.assertEqual(x["change_m"], 0.0)
                self.assertEqual(x["n"], 16 if x["p"] in (0, 17) else 4)
            with self.assertRaises(ValueError):
                match(src, ROOT / path, logs[1:])
            with self.assertRaises(ValueError):
                match(src, ROOT / path, [dict(logs[0], input_sha256="invalid")] + logs[1:])
