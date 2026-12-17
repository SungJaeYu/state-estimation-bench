"""Validate the new windows independently of the estimators. No live model requests."""

from collections import Counter
import math
import unittest

import numpy as np

from astra import prompt
from noise_cases import PATHS, PROFILES, make, panel, position, trajectory
from scenarios import digest


def polar_errors(case):
    """Range and shortest signed bearing residuals. Keep dropouts as NaN."""
    x, y = np.asarray(case.truth)[:, :2].T
    _, r, a = np.asarray(case.rows, dtype=float).T
    angle = (a - np.arctan2(x, y) + np.pi) % (2 * np.pi) - np.pi
    return np.column_stack((r - np.hypot(x, y), angle))


class NoiseCasesTest(unittest.TestCase):
    def test_velocity_by_real_finite_difference(self):
        # The two stop/start joints are C1, not C2. Use a separate bound there.
        t = np.arange(51) / 10
        h = 1e-5
        for m in range(16):
            with self.subTest(path=m):
                track = trajectory(m)
                self.assertEqual(track.shape, (51, 4))
                np.testing.assert_array_equal(track[:, :2], position(m, t))
                diff = (position(m, t + h) - position(m, t - h)) / (2 * h)
                smooth = np.ones(len(t), dtype=bool)
                if m in (2, 3):
                    smooth[40 if m == 2 else 20] = False
                np.testing.assert_allclose(track[smooth, 2:], diff[smooth], rtol=0, atol=2e-6)
                np.testing.assert_allclose(track[~smooth, 2:], diff[~smooth], rtol=0, atol=1e-4)

    def test_trajectory_landmarks(self):
        np.testing.assert_allclose(trajectory(0)[-1, 2:], [135, -76])
        np.testing.assert_allclose(trajectory(2)[40:, 2:], 0)
        np.testing.assert_allclose(trajectory(3)[:21, 2:], 0)
        self.assertGreater(np.linalg.norm(trajectory(3)[-1, 2:]), 50)
        np.testing.assert_allclose(trajectory(5)[0, 2:], -trajectory(5)[-1, 2:], atol=1e-9)
        np.testing.assert_allclose(trajectory(6)[0], trajectory(6)[-1], atol=1e-9)
        eight = trajectory(10)
        np.testing.assert_allclose(eight[0, :2], eight[25, :2], atol=1e-9)
        self.assertLess(eight[0, 2] * eight[25, 2], 0)
        a = np.arctan2(*trajectory(13)[:, :2].T)
        self.assertEqual(int((abs(np.diff(a)) > 6).sum()), 1)
        np.testing.assert_allclose(trajectory(15)[30, 2:], 0, atol=1e-9)

    def test_panel_strata_and_blinding(self):
        selection = list(panel())
        self.assertEqual(len(selection), len(set(selection)))
        self.assertEqual(len(selection), 96)
        self.assertEqual({s for _, _, s in selection}, {0})
        self.assertEqual(Counter(m for m, _, _ in selection), dict.fromkeys(range(16), 6))
        for p in range(18):
            families = Counter(m // 4 for m, n, _ in selection if n == p)
            self.assertEqual(families, dict.fromkeys(range(4), 4 if p in (0, 17) else 1))
        for m, p, s in selection:
            case = make(m, p, s)
            self.assertEqual(
                case.blind(),
                dict(sigma_range_m=10, sigma_azimuth_rad=0.01, observations=case.rows),
            )
            for mode in ("direct", "weight"):
                text = prompt(case.blind(), mode)
                for field in (case.id, PATHS[m], PROFILES[p], "truth", "seed"):
                    self.assertNotIn(field, text)

    def test_full_grid_inputs(self):
        # Every profile on a path is a perturbation of exactly the same trajectory.
        ids, inputs, seeds = set(), set(), set()
        times = [i / 10 for i in range(51)]
        for m in range(16):
            truth = trajectory(m).tolist()
            for s in range(16):
                seed = make(m, 0, s).seed
                seeds.add(seed)
                for p in range(18):
                    case = make(m, p, s)
                    self.assertEqual(case.seed, seed)
                    self.assertEqual(case.truth, truth)
                    self.assertEqual([row[0] for row in case.rows], times)
                    self.assertTrue(all(r is not None for _, r, _ in case.rows[:2]))
                    self.assertTrue(all(
                        (r is None and a is None) or
                        (r is not None and a is not None and math.isfinite(r)
                         and r > 0 and abs(a) <= math.pi + 5e-8)
                        for _, r, a in case.rows
                    ))
                    ids.add(case.id)
                    inputs.add(digest(case.blind()))
        self.assertEqual(len(ids), 4608)
        self.assertEqual(len(inputs), 4608)
        self.assertEqual(len(seeds), 256)

    def test_paired_gaussian_noise_and_correlations(self):
        # Normalize by nominal standard deviations, accounting for input rounding.
        for m in (0, 10, 13):
            ref = polar_errors(make(m, 0, 4)) / [10, 0.01]
            for p, scale in enumerate(((0.3, 0.3), (2.5, 2.5), (5, 5), (5, 1), (1, 5)), 1):
                noise = polar_errors(make(m, p, 4)) / [10, 0.01]
                np.testing.assert_allclose(noise, ref * scale, rtol=0, atol=0.00031)
            ar = polar_errors(make(m, 6, 4)) / [10, 0.01]
            np.testing.assert_allclose(ar[0], ref[0], atol=1e-9)
            np.testing.assert_allclose(
                ar[1:] - 0.9 * ar[:-1], np.sqrt(0.19) * ref[1:], atol=0.00013
            )
            corr = polar_errors(make(m, 16, 4)) / [10, 0.01]
            np.testing.assert_allclose(corr[:, 0], ref[:, 0], atol=1e-9)
            np.testing.assert_allclose(
                corr[:, 1], ref @ [0.85, np.sqrt(1 - 0.85**2)], atol=0.00006
            )

    def test_tail_bias_quantization_and_spikes(self):
        # Unit-variance Student t(3) increases tails, with the same Gaussian draw's sign.
        tails = np.concatenate([polar_errors(make(m, 7, s)) for m in range(16) for s in range(4)])
        self.assertGreater((abs(tails / [10, 0.01]) > 5).mean(), 0.0005)
        for m in (1, 13):
            ref = polar_errors(make(m, 0, 3))
            drift = polar_errors(make(m, 8, 3)) - ref
            np.testing.assert_allclose(abs(drift[:, 0]), np.arange(51) * 1.6, atol=1e-8)
            np.testing.assert_allclose(drift[:, 1], 0, atol=1e-8)
            bias = polar_errors(make(m, 9, 3)) - ref
            np.testing.assert_allclose(bias[:, 0], 0, atol=1e-8)
            np.testing.assert_allclose(abs(bias[:, 1]), 0.035, atol=1.1e-7)
            q = np.array(make(m, 10, 3).rows)[:, 1:]
            np.testing.assert_allclose(q[:, 0] % 40, 0)
            # Crossing the ±pi boundary may add or subtract a full turn after rounding.
            shift = q[:, 1, None] + 2 * np.pi * np.array([-1, 0, 1])
            deviation = np.min(abs(shift - np.rint(shift / 0.025) * 0.025), axis=1)
            np.testing.assert_allclose(deviation, 0, atol=5.1e-8)
            for p, affected, dr, da in (
                (11, [49], 180, 0.045),
                (12, list(range(45, 50)), 180, 0.045),
                (15, list(range(0, 51, 5)), 110, -0.035),
            ):
                delta = polar_errors(make(m, p, 3)) - ref
                self.assertEqual(np.flatnonzero(abs(delta[:, 0]) > 1).tolist(), affected)
                expected = np.zeros_like(delta)
                expected[affected] = np.sign(delta[affected[0], 0]) * np.array([dr, da])
                np.testing.assert_allclose(delta, expected, atol=1.1e-7)

    def test_missing_measurements_and_compound(self):
        for m in range(16):
            ref = make(m, 0, 0)
            for p in (13, 14):
                rows = make(m, p, 0).rows
                missing = [i for i, row in enumerate(rows) if row[1] is None]
                self.assertTrue(missing)
                if p == 14:
                    self.assertEqual(missing, list(range(41, 51)))
                for i, row in enumerate(rows):
                    if i not in missing:
                        self.assertEqual(row, ref.rows[i])
            case = make(m, 17, 0)
            valid = np.isfinite(np.asarray(case.rows, dtype=float)[:, 1])
            self.assertTrue(valid[40:43].all())
            self.assertFalse(valid[46:].any())
            # The compound condition combines scaled noise, a ramp and a three-scan burst.
            delta = polar_errors(case) - 1.6 * polar_errors(ref)
            expected = np.column_stack((7 * np.arange(51) / 10, np.zeros(51)))
            expected[40:43] += [145, -0.05]
            expected *= np.sign(delta[40, 0])
            np.testing.assert_allclose(delta[valid, 0], expected[valid, 0], atol=0.00131)
            np.testing.assert_allclose(delta[valid, 1], expected[valid, 1], atol=1.31e-7)


if __name__ == "__main__":
    unittest.main()
