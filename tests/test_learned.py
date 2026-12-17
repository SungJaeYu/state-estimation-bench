"""Unit and finite-difference tests. Never access the benchmark trajectories."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import learned as l


class LearnedTest(unittest.TestCase):
    def test_gradients(self):
        rng = np.random.default_rng(402)
        x = rng.normal(size=(4, 10, 7))
        target = rng.normal(size=(4, 2))
        for name in l.NAMES:
            p = l._init(rng, name)
            _, grads = l._forward(p, x, target)
            self.assertEqual(grads.keys(), p.keys())
            for key, value in p.items():
                with self.subTest(name=name, key=key):
                    delta = rng.normal(size=value.shape)
                    delta /= np.linalg.norm(delta)
                    eps = 1.0e-5

                    def loss(sign):
                        varied = dict(p)
                        varied[key] = value + sign * eps * delta
                        return l._forward(varied, x, target)[0]

                    finite = (loss(1) - loss(-1)) / (2 * eps)
                    self.assertAlmostEqual(finite, (grads[key] * delta).sum(), places=7)

    def test_coordinate_order_drops_irregular(self):
        t = np.linspace(0.0, 5.0, 51)
        t[1:-1] += 0.02 * np.sin(t[1:-1])
        rows = []
        for s in t:
            x, y = 430.0 - 120.0 * s, -3000.0 + 35.0 * s
            rows.append([s, np.hypot(x, y), np.arctan2(x, y)] if s < 4 else [s, None, None])
        np.testing.assert_allclose(l.robust(rows), [-170.0, -2825.0, -120.0, 35.0], atol=1.0e-7)
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "model.npz"
            l.train(f, steps=3)
            models = l.load_models(f)
            pred = l.predict(models, rows)
            self.assertEqual(set(pred), set(l.NAMES))
            for values in pred.values():
                self.assertEqual(values.shape, (4,))
                self.assertTrue(np.isfinite(values).all())
            rotated = [[s, r, None if a is None else a + np.pi / 2] for s, r, a in rows]
            for k, z in l.predict(models, rotated).items():
                np.testing.assert_allclose(
                    z, pred[k][[1, 0, 3, 2]] * [1, -1, 1, -1], atol=1.0e-6
                )
        with self.assertRaises(ValueError):
            l.robust(rows[:-1])
        with self.assertRaises(ValueError):
            l.robust([[s, None, None] for s in t])


if __name__ == "__main__":
    unittest.main()
