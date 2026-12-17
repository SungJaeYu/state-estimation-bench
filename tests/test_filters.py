"""Tests on analytic trajectories independent of the benchmark generator."""

import math
import unittest

import numpy as np

from filters import _turn_mean_jac, run_filters


def straight(count=51, seed=3, noisy=False):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        t = float(i) * 0.1
        x, y = 100 * t - 250, -3000 - 20 * t  # crosses ±π
        r, a = math.hypot(x, y), math.atan2(x, y)
        if noisy:
            r += rng.normal(0, 10)
            a += rng.normal(0, 0.01)
        rows.append([t, r, a])
    return rows


class FilterTests(unittest.TestCase):
    def test_crossing_bearing_wrap_and_estimated_velocity(self):
        out = run_filters(straight(), 0, 0)
        self.assertEqual(
            set(out),
            {
                "Raw",
                "MA",
                "AlphaBeta",
                "Polar-KF",
                "CV-EKF",
                "CA-EKF",
                "CT-EKF",
                "UKF",
                "IMM-EKF",
                "IMM-UKF",
                "PF",
            },
        )
        for key, arr in out.items():
            with self.subTest(key=key):
                self.assertEqual(arr.shape, (51, 4))
                np.testing.assert_allclose(arr[0], [-250, -3000, 0, 0], atol=1e-8)
                self.assertLess(np.max(np.abs(np.diff(arr[:, 0]))), 25)
                expected = [230, -3096] if key == "MA" else [250, -3100]
                np.testing.assert_allclose(arr[-1, :2], expected, atol=0.2)
                np.testing.assert_allclose(arr[-1, 2:], [100, -20], atol=1.0)

    def test_dropout_irregular_interval_and_reacquisition(self):
        rows = straight()[:41]
        rows += [[4.19, None, None], [5.25, None, None]]
        rows += [[6.0, math.hypot(350, -3120), math.atan2(350, -3120)]]
        out = run_filters(rows, 0, 0)
        for key, arr in out.items():
            self.assertTrue(np.isfinite(arr).all(), key)
        for key in ("Raw", "MA"):
            np.testing.assert_equal(out[key][40], out[key][42])
        for key in ("CV-EKF", "CA-EKF", "CT-EKF", "UKF", "IMM-EKF", "IMM-UKF"):
            np.testing.assert_allclose(out[key][42], [275, -3105, 100, -20], atol=0.5)
            np.testing.assert_allclose(out[key][43], [350, -3120, 100, -20], atol=0.2)

    def test_no_future_dependency_and_reproducible_particles(self):
        rows = straight(noisy=True)
        full = run_filters(rows, 10.0, 0.01, seed=24)
        limited = run_filters(rows[:21], 10.0, 0.01, seed=24)
        other_seed = run_filters(rows[:21], 10.0, 0.01, seed=26)
        for key in full:
            np.testing.assert_equal(full[key][:21], limited[key])
            if key != "PF":
                np.testing.assert_equal(limited[key], other_seed[key])
        self.assertFalse(np.array_equal(limited["PF"], other_seed["PF"]))

    def test_clockwise_constant_turn(self):
        omega = math.radians(12.0)
        radius = 150 / omega
        ts = np.linspace(0, 6, 61)
        ex = 1000 + radius * (1 - np.cos(omega * ts))
        ny = 2500 + radius * np.sin(omega * ts)
        rows = list(zip(ts, np.hypot(ex, ny), np.arctan2(ex, ny)))
        out = run_filters(rows, 0.1, 1.0e-5)
        truth = [ex[-1], ny[-1], 150 * np.sin(omega * ts[-1]), 150 * np.cos(omega * ts[-1])]
        for key in ("CT-EKF", "UKF", "IMM-EKF", "IMM-UKF"):
            np.testing.assert_allclose(out[key][-1], truth, atol=0.15)

    def test_ct_jacobian(self):
        dt = 0.27
        for w in (0.0, -1.0e-9, -0.12, 0.36):
            state = np.array([42, 387, 110, 15, w])
            _, J = _turn_mean_jac(state, dt)
            eps = 1.0e-5
            for col, dx in enumerate(eps * np.eye(5)):
                diff = (
                    _turn_mean_jac(state + dx, dt)[0] - _turn_mean_jac(state - dx, dt)[0]
                ) / (2 * eps)
                np.testing.assert_allclose(J[:, col], diff, atol=1.0e-7)

    def test_invalid_inputs(self):
        for rows in (
            [],
            [[0, None, None]],
            [[0, -1, 0]],
            [[0, 10, float("nan")]],
            [[0, 10, 0], [0, 20, 0]],
            [[0, 10, 0], [1, None, 0]],
        ):
            with self.assertRaises(ValueError):
                run_filters(rows, 1, 0.01)
        with self.assertRaises(ValueError):
            run_filters(straight(), -1, 0.01)


if __name__ == "__main__":
    unittest.main()
