"""Causality, barrier, replay integrity and metric checks. Never call Astra."""

from dataclasses import replace
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch
import numpy as np
import lockstep as ls
from lockstep_report import metrics, load_archive


class Guarded:
    """Raise if a producer reads the next scan before the previous tick closes."""

    def __init__(self, values):
        self.values = values
        self.allowed = 0

    def __iter__(self):
        for i, value in enumerate(self.values):
            if i > self.allowed:
                raise AssertionError("read ahead")
            yield value


class Lockstep(unittest.TestCase):
    def test_order_and_memory(self):
        c = ls.panel()[0]
        g = Guarded(c.rows[:5])
        seen = []

        def ask(cid, rows, prev):
            i = len(rows) - 1
            self.assertEqual(i, g.allowed)
            self.assertEqual(rows, c.rows[: i + 1])
            if seen:
                self.assertEqual(prev, seen[-1])
            payload = json.loads(ls.request(rows, prev).splitlines()[-1])
            self.assertEqual(payload, {"previous": prev, "scans": rows})
            self.assertNotIn(cid, ls.request(rows, prev))
            seen.append([i, 2 * i, 3 * i, 4 * i])
            return seen[-1], i

        for i, values, errors, receipt in ls.track(replace(c, rows=g), ask):
            self.assertEqual(len(values), 17)
            self.assertEqual(i, g.allowed)
            np.testing.assert_allclose(
                errors["Astra"][0], np.linalg.norm(values["Astra"][:2] - c.truth[i][:2])
            )
            if not i:
                self.assertIsNone(receipt)
                for v in values.values():
                    np.testing.assert_array_equal(v, values["Raw"])
            else:
                self.assertEqual(receipt, i)
                np.testing.assert_array_equal(values["Astra"], seen[-1])
            g.allowed += 1
        self.assertEqual(len(seen), 4)

    def test_failed_reply_stops_track(self):
        c = ls.panel()[0]
        reached = []

        def fail(cid, rows, prev):
            reached.append(len(rows))
            raise RuntimeError("no answer")

        it = ls.track(c, fail)
        next(it)
        with self.assertRaises(RuntimeError):
            next(it)
        self.assertEqual(reached, [2])

    def test_no_truth_or_future_inputs(self):
        c = ls.panel()[1]
        a = replace(c, rows=c.rows[:5])
        b = replace(c, rows=c.rows[:4] + [[0.4, 500, 1.1]], truth=np.zeros((5, 4)))

        def extract(case):
            def query(cid, rows, prev):
                return prev, ls.request(rows, prev)

            return list(ls.track(case, query))

        aa, bb = map(extract, [a, b])
        for x, y in zip(aa[:-1], bb[:-1]):
            self.assertEqual(x[3], y[3])
            for name in x[1]:
                np.testing.assert_array_equal(x[1][name], y[1][name])
        self.assertNotEqual(aa[-1][3], bb[-1][3])

    def test_missing_scan_is_scored(self):
        c = ls.panel()[1]
        g = replace(c, rows=c.rows[:2] + [[0.2, None, None]])

        def query(cid, rows, prev):
            return prev, rows[-1]

        i, values, errors, r = list(ls.track(g, query))[-1]
        self.assertEqual(r, [0.2, None, None])
        self.assertEqual(i, 2)
        self.assertTrue(np.isfinite(list(errors.values())).all())

    def test_tampered_cache_and_offline(self):
        c = ls.panel()[0]
        with tempfile.TemporaryDirectory() as d, patch.object(
            ls.astra, "invoke"
        ) as inv:
            inv.return_value = {"answer": '{"x":1,"y":2,"vx":3,"vy":4}'}
            prev = [0, 0, 0, 0]

            def run(rows=c.rows[:2], before=prev, live=False):
                return ls.step(c.id, rows, before, Path(d), live)

            with self.assertRaises(FileNotFoundError):
                run()
            a = run(live=True)
            self.assertEqual(run(), a)
            with self.assertRaises(ValueError):
                run(before=[0, 0, 0, 1], live=True)
            with self.assertRaises(ValueError):
                run(rows=[c.rows[0], [0.1, None, None]])
            self.assertEqual(inv.call_count, 1)

    def test_metrics_and_limits(self):
        self.assertEqual(metrics([[3, 4], [4, 3]])[1:3], [3.535534, 3.535534])
        for s in ("{}", '{"x":0,"y":1,"vx":2,"vy":NaN}'):
            with self.assertRaises(ValueError):
                ls.response(s)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.jsonl"
            for text in (
                "",
                '{"case":"../bad","step":1}',
                '{"case":"B00-00-00","step":1}\n' * 2,
            ):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_archive(path, Path(d))

    def test_frozen_baseline_endpoints(self):
        import csv

        c = ls.panel()[1]
        out = ls.cpu(c.rows, c.sr, c.sa, c.seed)
        with (ls.ROOT / "results/noise/endpoints.csv").open() as f:
            for row in csv.DictReader(f):
                if row["case"] == c.id and row["method"] in out:
                    np.testing.assert_allclose(
                        out.pop(row["method"]),
                        [float(row[k]) for k in ("x", "y", "vx", "vy")],
                        rtol=0,
                        atol=5.1e-7,
                    )
        self.assertFalse(out)
