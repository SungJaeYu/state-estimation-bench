import json
import math
import unittest
from pathlib import Path
import numpy as np

from astra import parse, prompt
from scenarios import cases, digest
from filters import run_filters, gated_ct
from evaluate import pair, read_log, stats


class ProtocolTest(unittest.TestCase):
    def test_input_projection(self):
        batch = cases()
        self.assertEqual(len({digest(c.blind()) for c in batch}), 32)
        for c in batch:
            self.assertEqual(
                set(c.blind()), {"sigma_range_m", "sigma_azimuth_rad", "observations"}
            )
            for mode in ("direct", "weight"):
                text = prompt(c.blind(), mode)
                self.assertNotIn(c.label, text)
                self.assertNotIn("truth", text)
                self.assertEqual(json.loads(text.splitlines()[-1]), c.blind())
            self.assertEqual(len(c.rows), 51)
            self.assertEqual(c.rows[-1][0], 5)
            self.assertTrue(all(len(r) == 3 for r in c.rows))

    def test_stress_controls(self):
        batch = cases()
        for north in (0, 1):
            ref = batch[10 + north]
            for index, diffs in [(20, 10), (22, 1), (24, 5)]:
                c = batch[index + north]
                self.assertEqual(c.truth, ref.truth)
                self.assertEqual(sum(a != b for a, b in zip(c.rows, ref.rows)), diffs)
            self.assertTrue(all(r[1:] == [None, None] for r in batch[20 + north].rows[-10:]))
            self.assertGreater(abs(np.diff(np.array(batch[30 + north].rows)[:, 2])).max(), 6.0)
        self.assertEqual(cases(1)[0].truth, batch[0].truth)
        self.assertNotEqual(cases(1)[0].rows, batch[0].rows)

    def test_reject_invalid(self):
        for obj, task in [
            ({"cv": 1, "ca": -1, "ct": 1}, "weight"),
            ({"cv": 0.9, "ct": 0.3, "ca": 0.05}, "weight"),
            ({"x": 0, "y": 0, "vx": True, "vy": 0}, "direct"),
            ({"x": float("nan"), "y": 0, "vx": 1, "vy": 0}, "direct"),
        ]:
            with self.assertRaises(ValueError):
                parse(obj, task)
        with self.assertRaises(ValueError):
            pair([], cases())

    def test_rmse_is_per_case_vector_norm(self):
        data = [
            dict(truth=[[0] * 4], estimates={"test": v}) for v in ((3, 4, 1, 0), (0, 0, 0, 1))
        ]
        row = next(stats(data))
        self.assertAlmostEqual(row["pos_rmse_m"], 5 / math.sqrt(2))
        self.assertAlmostEqual(row["vel_rmse_mps"], 1.0)

    def test_gate_rejects_large_outlier(self):
        rows = [[i / 10, 3000 + i * 10, 0.0] for i in range(51)]
        v = run_filters(rows, 10, 0.01)["CT-EKF"][-1]
        np.testing.assert_allclose(gated_ct(rows, 10, 0.01), v)
        rows[-1][1] += 500
        self.assertLess(abs(gated_ct(rows, 10, 0.01)[1] - 3500), 0.5)

    def test_paired_receipts(self):
        log = read_log(Path("results/astra.jsonl"))
        self.assertEqual(len(pair(log, cases())), 32)
        with self.assertRaises(ValueError):
            pair(log + [log[0]], cases())
        with self.assertRaises(ValueError):
            pair([dict(log[0], prompt_sha256="tampered")] + log[1:], cases())
        with self.assertRaises(ValueError):
            pair([dict(log[0], kinds=["command_execution"])] + log[1:], cases())
