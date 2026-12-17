"""Offline regression tests for follow-up baselines. Run python -m unittest test_pc."""

import csv
import unittest

import numpy as np

import bounded_cases as b
import filters
import learned
import pc
import variants


class BaselineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = learned.load_models(pc.ROOT / "models.npz")

    def test_frozen_model_parity(self):
        for key in b.panel():
            c = b.make(*key)
            ref = learned.predict(self.models, c.rows)
            ref["Robust-LS"] = learned.robust(c.rows)
            for name, state in pc.residuals(c.rows, self.models).items():
                np.testing.assert_allclose(state, ref[name], rtol=0, atol=1.0e-9)

    def test_leading_nulls_preserve_final_time(self):
        c = variants.history(0, 17, 3)
        self.assertIsNone(c.rows[0][1])
        start = next(i for i, r in enumerate(c.rows) if r[1] is not None)
        end, _ = pc.estimates(c.rows, c.sr, c.sa, c.seed, self.models)
        ref = filters.run_filters(c.rows[start:], c.sr, c.sa, seed=c.seed)
        for name, series in ref.items():
            np.testing.assert_array_equal(end[name], series[-1])

    def test_no_lookahead_and_native_ekf_rollouts(self):
        for p in (0, 17):
            c = b.make(4, p, 0)
            args = (c.rows, c.sr, c.sa, c.seed, self.models)
            stop, _ = pc.estimates(*args)
            end, preds = pc.estimates(*args, forecast=True)
            for name in end:
                np.testing.assert_array_equal(end[name], stop[name])
            for h, forecasts in preds.items():
                direct = filters.run_filters(
                    c.rows + [[5 + h, None, None]], c.sr, c.sa, c.seed
                )
                for mode in ("CA", "CT"):
                    key = f"{mode}-EKF"
                    np.testing.assert_allclose(
                        forecasts[key + " + " + mode],
                        direct[key][-1, :2],
                        rtol=0,
                        atol=1.0e-8,
                    )

    def test_all_exported_cv_predictions(self):
        with (pc.ROOT / "results/pc.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 5056)
        bmap = {(r["id"], r["method"]): r for r in rows if r["id"].startswith("B")}
        count = 0
        for r in rows:
            if not r["id"].startswith("F"):
                continue
            self.assertEqual((r["vx"], r["vy"], r["vel_error_mps"]), ("", "", ""))
            if r["method"].endswith(" + CV"):
                key = ("B" + r["id"][1:] + "-00", r["method"].removesuffix(" + CV"))
                original = bmap[key]
                for axis in ("x", "y"):
                    expected = float(original[axis]) + int(r["horizon"]) * float(
                        original["v" + axis]
                    )
                    self.assertAlmostEqual(float(r[axis]), expected, places=8)
                count += 1
        self.assertEqual(count, 32 * 3 * 16)


if __name__ == "__main__":
    unittest.main()
