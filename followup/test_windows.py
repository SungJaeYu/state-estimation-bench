"""Check distribution diagnostics and the position of endpoint markers."""

import csv
from collections import defaultdict
import json
from math import hypot
from pathlib import Path
import unittest
import numpy as np


class Endpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path("results/data.json").read_text())
        with open("results/observations.csv") as f:
            cls.obs = list(csv.DictReader(f))

    def test_distributions(self):
        def ident(r):
            return (
                r["study"],
                int(r.get("condition", r.get("seconds"))),
                r["profile"],
                r["method"],
            )

        ref = {
            ident(r): r
            for r in self.data["rows"]
            if r["study"] in ("history", "forecast")
        }
        diag = {ident(r): r for r in self.data["windows"]}
        self.assertEqual(set(ref), set(diag))
        for k, r in diag.items():
            self.assertEqual(ref[k]["n"], r["n"])
            self.assertAlmostEqual(ref[k]["position"], r["rmse_m"], places=8)
            self.assertAlmostEqual(ref[k]["p95"], r["p95_m"], places=8)
            self.assertTrue(r["median_m"] <= r["p95_m"] <= r["max_m"])
            self.assertTrue(0 <= r["max_share_of_squared_error_pct"] <= 100.000001)
            self.assertIn(int(r["worst_path"]), range(16))
        if self.data["counts"]["complete"] == 432:
            self.assertEqual(len(diag), 384)
            self.assertTrue(all(r["n"] == 16 for r in self.data["matched"]))

    def test_plot_coordinates(self):
        q = self.data["pathData"]
        for r in self.obs:
            key = r["id"]
            h = int(r["horizon"])
            if h:
                target = q["future"][int(key[1:3])][10 * h - 1]
                display = key + "/" + str(h)
            else:
                target = q["paths"][key[:9] if key.startswith("B") else key]["truth"][
                    -1
                ]
                display = key
            pt = q["values"][display][str(q["method"][r["method"]])]
            self.assertAlmostEqual(pt[0], float(r["x"]), delta=0.000051)
            self.assertAlmostEqual(pt[1], float(r["y"]), delta=0.000051)
            self.assertAlmostEqual(pt[2], float(r["pos_error_m"]), delta=0.000006)
            self.assertAlmostEqual(
                hypot(pt[0] - target[0], pt[1] - target[1]), pt[2], delta=0.00015
            )

    def test_forecast_receipts(self):
        calls = defaultdict(list)
        for r in self.obs:
            if r["method"] == "Astra Forecast":
                calls[r["id"]].append(r)
        if self.data["counts"]["complete"] == 432:
            self.assertEqual(len(calls), 32)
        for k, rows in calls.items():
            receipt = json.loads(Path("raw", k + "-forecast.json").read_text())
            answer = json.loads(receipt["answer"])
            self.assertEqual(sorted(int(r["horizon"]) for r in rows), [1, 3, 5])
            for row in rows:
                for axis in ("x", "y"):
                    self.assertEqual(
                        float(row[axis]), float(answer[axis + row["horizon"]])
                    )
                self.assertEqual(float(row["wall_s"]), receipt["wall_s"])
                self.assertEqual(row["vel_error_mps"], "")
