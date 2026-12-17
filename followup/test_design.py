"""Offline contract checks for five follow-ups."""

import csv, json, unittest
import numpy as np
import astra, run, score, variants as v, bounded_cases as b
from scenarios import digest
from pathlib import Path
from collections import Counter, defaultdict


class Design(unittest.TestCase):
    def test_design(self):
        cases, rec, counts = score.inventory()
        self.assertEqual(len(cases), 464)
        self.assertEqual(len(rec), 32 + counts["complete"])
        self.assertEqual(counts["planned"], 432)
        self.assertEqual(len(run.planned("effort")), 128)
        self.assertEqual(len(run.planned("repeat")), 96)
        for k, c in cases.items():
            self.assertEqual(
                set(c.blind()), {"sigma_range_m", "sigma_azimuth_rad", "observations"}
            )
            self.assertTrue(all(len(r) == 3 for r in c.rows))
            self.assertEqual(c.rows[-1][0], 5)
            if k.startswith("B"):
                self.assertEqual(c.blind(), cases[k[:9]].blind())
                if k in rec:
                    self.assertEqual(
                        rec[k]["prompt_sha256"], rec[k[:9]]["prompt_sha256"]
                    )

    def test_scenarios(self):
        v._check()
        for m in range(16):
            base = b.make(m, 17, 0)
            for name in v.COMPONENTS:
                a = v.ablate(m, name)
                self.assertTrue(all(r[1] is not None for r in a.rows[40:43]))
                if name != "tail":
                    self.assertTrue(all(r[1] is None for r in a.rows[46:]))
                if name != "scatter":
                    self.assertEqual(
                        [r[1] is None for r in base.rows[:40]],
                        [r[1] is None for r in a.rows[:40]],
                    )

    def test_forecast(self):
        for c, mode, effort in v.extra("forecast"):
            self.assertEqual(mode, "forecast")
            self.assertEqual(effort, "medium")
            past = b.make(int(c.id[1:3]), int(c.id[4:]), 0)
            self.assertEqual(c.blind(), past.blind())
            self.assertNotEqual(
                astra.prompt(c.blind(), mode), astra.prompt(c.blind(), "direct")
            )
            self.assertEqual(
                json.loads(astra.prompt(c.blind(), mode).splitlines()[-1]), past.blind()
            )
        self.assertRaises(ValueError, astra.parse, dict(x1=1), "forecast")
        fields = {k: 0 for k in astra.KEYS["forecast"]}
        self.assertEqual(len(astra.parse(fields, "forecast")), 6)
        self.assertRaises(
            ValueError, astra.parse, dict(fields, x5=float("nan")), "forecast"
        )
        c = b.make(0, 0, 0)
        np.testing.assert_allclose(
            v.future(0),
            np.asarray(c.truth[-1][:2])[None, :]
            + np.array(v.HORIZONS)[:, None] * c.truth[-1][2:],
            atol=1.0e-8,
        )

    def test_summary(self):
        data = json.loads(Path("results/data.json").read_text())
        rows = data["rows"]
        ids = set()
        for r in rows:
            key = tuple(r[k] for k in ["study", "condition", "profile", "method"])
            self.assertNotIn(key, ids)
            ids.add(key)
            self.assertEqual(r["n"], 32 if r["profile"] == "all" else 16)
            self.assertEqual((r["velocity"] is None), r["study"] == "forecast")
            if r["study"] == "effort":
                self.assertEqual(r["method"], "Astra Direct")
            if r["study"] == "ablation":
                self.assertEqual(r["profile"], "mixed")
        if data["counts"]["complete"] == 432:
            self.assertEqual(len(data["dispersion"]), 32)
            self.assertEqual(
                Counter(r["study"] for r in rows),
                dict(repeat=270, effort=12, history=204, ablation=102, forecast=180),
            )
        else:
            self.assertEqual(
                len(data["dispersion"]),
                sum(
                    all(
                        Path("raw", f"{c.id}-r{i}-direct.json").exists()
                        for i in range(2, 6)
                    )
                    for c in (b.make(*key) for key in b.panel())
                ),
            )
        with open("results/noise/summary.csv") as f:
            orig = {
                (r["group"], r["method"]): r
                for r in csv.DictReader(f)
                if r["pool"] == "bounded"
            }
        for r in rows:
            if r["study"] == "repeat" and r["condition"] == "1":
                ref = orig[r["profile"], r["method"]]
                self.assertAlmostEqual(
                    r["position"], float(ref["pos_rmse_m"]), delta=2e-6
                )
                self.assertAlmostEqual(
                    r["velocity"], float(ref["vel_rmse_mps"]), delta=2e-6
                )

    def test_unique_orders(self):
        with open("results/manifest.csv") as f:
            entries = list(csv.DictReader(f))
        self.assertEqual(len({r["id"] for r in entries}), 432)
        self.assertEqual(
            Counter(r["effort"] for r in entries),
            {"medium": 336, "low": 32, "high": 32, "xhigh": 32},
        )
        self.assertEqual(sum(r["mode"] == "forecast" for r in entries), 32)


if __name__ == "__main__":
    unittest.main()
