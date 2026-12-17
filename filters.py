"""Causal reference estimators for synthetic planar range/bearing measurements.

The first return sets position. Each velocity component starts at zero with
250 m/s prior SD. CA acceleration and clockwise CT turn-rate prior SDs are
12 m/s² and 6 deg/s. Continuous white acceleration intensity is 3² for CV,
2² for CT. CA uses white jerk intensity 4² and CT adds a 1 deg/s per sqrt(s)
turn-rate walk. Polar-KF uses independent white acceleration intensities
12² radial and (12/r)² angular. R uses supplied SDs with numerical floors
of 0.05 m and 1e-5 rad. All constants are fixed for every run.

UKF is CT with alpha=1, beta=2, kappa=1. Each IMM mixes CV, CA and CT.
Transfers retain shared position/velocity statistics and reset unshared
states to their priors. PF is a Rao-Blackwellized filter with 192 continuous
turn-rate particles and conditional Cartesian KFs. Only PF approximates the
polar observation as Gaussian in Cartesian space for the Bayesian update.

Raw and MA (last five detections) hold during gaps and use successive output
differences between detections for velocity. AlphaBeta uses gains 0.30, 0.05.
These are host-side implementations, independent of firmware tuning and gates.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

_SPEED_SD = 250.0
_EXTRA_SD = {"CV": (), "CA": (12.0, 12.0), "CT": (math.radians(6),)}
_TURN_WALK = math.radians(1)
_EYE = {n: np.eye(n) for n in range(2, 8)}
_H = _EYE[4][:2]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _xy(z, R):
    radius, bearing = z
    s, c = math.sin(bearing), math.cos(bearing)
    jac = np.array([[s, radius * c], [c, -radius * s]])
    return radius * jac[:, 0], jac @ R @ jac.T


def _sym(P):
    return (P + P.T) * 0.5


def _chol(P):
    try:
        return np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        # Repair small round-off errors in a nearly singular covariance.
        val, vec = np.linalg.eigh(_sym(P))
        return vec * np.sqrt(np.maximum(val, 1.0e-12))


def _q_cv(dt, intensity):
    q = np.array([[dt**3 / 3, dt * dt / 2], [dt * dt / 2, dt]])
    return np.kron(q, np.diag(np.broadcast_to(intensity, (2,))))


def _dynamics(dt):
    # One shared discretization for all Gaussian estimators at this step.
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    A = np.array([[1, dt, 0.5 * dt**2], [0, 1, dt], [0, 0, 1]])
    q = np.array(
        [
            [dt**5 / 20, dt**4 / 8, dt**3 / 6],
            [dt**4 / 8, dt**3 / 3, dt**2 / 2],
            [dt**3 / 6, dt**2 / 2, dt],
        ]
    )
    turn_q = np.zeros((5, 5))
    turn_q[:4, :4] = _q_cv(dt, 2.0**2)
    turn_q[4, 4] = _TURN_WALK**2 * dt
    return {
        "CV": (F, _q_cv(dt, 3.0**2)),
        "CA": (np.kron(A, _EYE[2]), np.kron(q, 4.0**2 * _EYE[2])),
        "CT": (None, turn_q),
    }


def _turn_terms(angle, dt):
    # Midpoint form of the exact circular arc, continuous at zero turn rate.
    half = angle * 0.5
    scale = dt * np.sinc(half / np.pi)
    return scale * np.cos(half), scale * np.sin(half), np.cos(angle), np.sin(angle)


def _turn_mean_jac(x, dt):
    vx, vy, omega = x[2:]
    angle = omega * dt
    A, B, c, s = _turn_terms(angle, dt)
    if abs(angle) < 1.0e-4:
        dA = dt * dt * (-angle / 3 + angle**3 / 30)
        dB = dt * dt * (0.5 - angle**2 / 8)
    else:
        dA, dB = (dt * c - A) / omega, (dt * s - B) / omega
    out = np.array(
        [
            x[0] + A * vx + B * vy,
            x[1] - B * vx + A * vy,
            c * vx + s * vy,
            -s * vx + c * vy,
            omega,
        ]
    )
    J = np.array(
        [
            [1, 0, A, B, dA * vx + dB * vy],
            [0, 1, -B, A, -dB * vx + dA * vy],
            [0, 0, c, s, dt * out[3]],
            [0, 0, -s, c, -dt * out[2]],
            [0, 0, 0, 0, 1],
        ]
    )
    return out, J


def _sigma(x, P):
    n = len(x)
    offsets = math.sqrt(n + 1) * _chol(P).T
    pts = np.concatenate((x[None, :], x + offsets, x - offsets))
    wm = np.full(2 * n + 1, 0.5 / (n + 1))
    wm[0] *= 2
    wc = wm.copy()
    wc[0] += 2
    return pts, wm, wc


def _predict(state, mode, dt, dynamics, unscented):
    x, P = state
    F, Q = dynamics[mode]
    if mode != "CT":
        return F @ x, _sym(F @ P @ F.T + Q)
    if not unscented:
        y, J = _turn_mean_jac(x, dt)
        return y, _sym(J @ P @ J.T + Q)
    pts, wm, wc = _sigma(x, P)
    vx, vy, w = pts[:, 2:].T.copy()
    A, B, c, s = _turn_terms(w * dt, dt)
    pts[:, 0] += A * vx + B * vy
    pts[:, 1] += -B * vx + A * vy
    pts[:, 2] = c * vx + s * vy
    pts[:, 3] = -s * vx + c * vy
    y = wm @ pts
    delta = pts - y
    return y, _sym((delta.T * wc) @ delta + Q)


def _correct(state, z, R, unscented, nis_limit=None):
    if z is None:
        return state, 0.0
    x, P = state
    if unscented:
        pts, wm, wc = _sigma(x, P)
        obs = np.column_stack(
            (np.hypot(pts[:, 0], pts[:, 1]), np.arctan2(pts[:, 0], pts[:, 1]))
        )
        pred = wm @ obs
        pred[1] = math.atan2(wm @ np.sin(obs[:, 1]), wm @ np.cos(obs[:, 1]))
        dz = obs - pred
        dz[:, 1] = _wrap(dz[:, 1])
        cross = ((pts - x).T * wc) @ dz
        S = _sym((dz.T * wc) @ dz + R)
    else:
        e, n = x[:2]
        r = max(math.hypot(e, n), 1.0e-8)
        pred = np.array([r, math.atan2(e, n)])
        H = np.zeros((2, len(x)))
        H[:, :2] = [[e / r, n / r], [n / r**2, -e / r**2]]
        cross = P @ H.T
        S = _sym(H @ cross + R)
    residual = z - pred
    residual[1] = _wrap(residual[1])
    if nis_limit is not None and residual @ np.linalg.solve(S, residual) > nis_limit:
        return state, 0.0
    gain = np.linalg.solve(S, cross.T).T
    if unscented:
        post = P - gain @ S @ gain.T
    else:
        A = _EYE[len(x)] - gain @ H
        post = A @ P @ A.T + gain @ R @ gain.T
    # Drop the identical normalization constant for all IMM hypotheses.
    ll = -0.5 * (np.linalg.slogdet(S)[1] + residual @ np.linalg.solve(S, residual))
    return (x + gain @ residual, _sym(post)), ll


def _extend(state, mode):
    x, P = state
    sd = _EXTRA_SD[mode]
    if not sd:
        return x[:4], P[:4, :4]
    cov = np.zeros((4 + len(sd), 4 + len(sd)))
    cov[:4, :4] = P[:4, :4]
    cov[4:, 4:] = np.diag(np.square(sd))
    return np.pad(x[:4], (0, len(sd))), cov


class _IMM:
    def __init__(self, state, unscented):
        self.unscented = unscented
        self.states = {mode: _extend(state, mode) for mode in _EXTRA_SD}
        self.prob = np.full(3, 1 / 3)

    def step(self, dt, z, R, dynamics):
        # Continuous-time symmetric mode switching, stationary prior 1/3 each.
        stay = math.exp(-0.35 * dt)
        transitions = stay * _EYE[3] + (1 - stay) / 3
        joint = self.prob[:, None] * transitions
        prior = joint.sum(axis=0)
        mixing = joint / prior
        updated = {}
        logp = np.log(prior)
        for j, mode in enumerate(self.states):
            mapped = [
                st if src == mode else _extend(st, mode) for src, st in self.states.items()
            ]
            xs = np.stack([st[0] for st in mapped])
            mean = mixing[:, j] @ xs
            delta = xs - mean
            cov = sum(w * st[1] for w, st in zip(mixing[:, j], mapped))
            cov += (delta.T * mixing[:, j]) @ delta
            pred = _predict((mean, cov), mode, dt, dynamics, self.unscented)
            updated[mode], ll = _correct(pred, z, R, self.unscented)
            logp[j] += ll
        self.states = updated
        self.prob = np.exp(logp - logp.max())
        self.prob /= self.prob.sum()
        return self.prob @ np.stack([st[0][:4] for st in updated.values()])


class _ParticleFilter:
    """Conditionally linear motion given each particle's angular velocity."""

    def __init__(self, state, seed, size=192):
        self.rng = np.random.default_rng(seed)
        self.w = self.rng.normal(0, _EXTRA_SD["CT"][0], size)
        self.prob = np.full(size, 1 / size)
        self.x = np.repeat(state[0][None, :], size, axis=0)
        self.P = np.repeat(state[1][None, :, :], size, axis=0)

    def step(self, dt, xy, cart_R, Q):
        size = len(self.w)
        self.w += self.rng.normal(0, _TURN_WALK * math.sqrt(dt), size)
        A, B, c, s = _turn_terms(self.w * dt, dt)
        F = np.zeros_like(self.P)
        F[:, 0, 0] = F[:, 1, 1] = 1
        F[:, 0, 2] = F[:, 1, 3] = A
        F[:, 0, 3], F[:, 1, 2] = B, -B
        F[:, 2, 2] = F[:, 3, 3] = c
        F[:, 2, 3], F[:, 3, 2] = s, -s
        self.x = np.einsum("nij,nj->ni", F, self.x)
        self.P = F @ self.P @ F.transpose(0, 2, 1) + Q
        if xy is not None:
            residual = xy - self.x[:, :2]
            S = self.P[:, :2, :2] + cart_R
            inv = np.linalg.inv(S)
            K = self.P[:, :, :2] @ inv
            self.x += np.einsum("nij,nj->ni", K, residual)
            A = _EYE[4] - K @ _H
            self.P = A @ self.P @ A.transpose(0, 2, 1) + K @ cart_R @ K.transpose(0, 2, 1)
            nis = np.einsum("ni,nij,nj->n", residual, inv, residual)
            ll = np.log(np.maximum(self.prob, 1.0e-300)) - 0.5 * (nis + np.linalg.slogdet(S)[1])
            self.prob = np.exp(ll - ll.max())
            self.prob /= self.prob.sum()
        estimate = self.prob @ self.x
        if self.prob @ self.prob > 2.0 / size:
            cdf = self.prob.cumsum()
            cdf[-1] = 1.0
            indices = np.searchsorted(cdf, (self.rng.random() + np.arange(size)) / size)
            self.x, self.P, self.w = self.x[indices], self.P[indices], self.w[indices]
            self.prob.fill(1 / size)
        return estimate


def _polar_step(state, dt, z, R, F):
    x, P = state
    x = F @ x
    Q = _q_cv(dt, [12**2, (12 / max(abs(x[0]), 1.0)) ** 2])
    P = F @ P @ F.T + Q
    if z is not None:
        residual = z - x[:2]
        residual[1] = _wrap(residual[1])
        K = np.linalg.solve(P[:2, :2] + R, P[:2, :]).T
        x += K @ residual
        A = _EYE[4] - K @ _H
        P = A @ P @ A.T + K @ R @ K.T
    x[1] = _wrap(x[1])
    r, a, vr, va = x
    s, c = math.sin(a), math.cos(a)
    cart = [r * s, r * c, vr * s + r * va * c, vr * c - r * va * s]
    return (x, _sym(P)), cart


def run_filters(rows, sigma_r, sigma_a, seed=0):
    """Return {name: (N,4) ndarray} with [east, north, v_east, v_north].

    Each row is [time_s, range_m, azimuth_rad], clockwise from north.
    Use [time_s, None, None] for a dropout. The first scan must be valid.
    Rows must have strictly increasing timestamps. Never reads future states.
    """
    if len(rows) == 0 or rows[0][1] is None:
        raise ValueError("a first measurement is required")
    if not all(math.isfinite(s) and s >= 0 for s in (sigma_r, sigma_a)):
        raise ValueError("invalid observation standard deviations")
    R = np.diag([max(sigma_r, 0.05) ** 2, max(sigma_a, 1.0e-5) ** 2])
    names = (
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
    )
    results = {key: np.empty((len(rows), 4)) for key in names}
    for i, (t, r, a) in enumerate(rows):
        if not math.isfinite(t) or (i and t <= prev):
            raise ValueError("timestamps must be finite and strictly increasing")
        if (r is None) != (a is None):
            raise ValueError("missing range and azimuth must be paired")
        if r is not None and (not math.isfinite(r) or r < 0 or not math.isfinite(a)):
            raise ValueError("invalid measurement")
        z = None if r is None else np.array([r, a], dtype=float)
        xy, cart_R = (None, None) if z is None else _xy(z, R)
        if i == 0:
            prev = last_detection = t
            window = deque([xy], maxlen=5)
            base = np.diag([0.0, 0.0, _SPEED_SD**2, _SPEED_SD**2])
            base[:2, :2] = cart_R
            start = (np.r_[xy, 0.0, 0.0], base)
            for output in results.values():
                output[0] = start[0]
            polar = (
                np.r_[z, 0.0, 0.0],
                np.diag([R[0, 0], R[1, 1], _SPEED_SD**2, (_SPEED_SD / max(r, 1.0)) ** 2]),
            )
            standalone = {mode + "-EKF": _extend(start, mode) for mode in _EXTRA_SD}
            standalone["UKF"] = _extend(start, "CT")
            imm = {"IMM-EKF": _IMM(start, False), "IMM-UKF": _IMM(start, True)}
            pf = _ParticleFilter(start, seed)
            continue
        dt = t - prev
        prev = t
        dyn = _dynamics(dt)
        F = dyn["CV"][0]
        ab = F @ results["AlphaBeta"][i - 1]
        if xy is not None:
            elapsed = t - last_detection
            last_detection = t
            window.append(xy)
            for key, pos in (("Raw", xy), ("MA", np.mean(window, axis=0))):
                results[key][i, :2] = pos
                results[key][i, 2:] = (pos - results[key][i - 1, :2]) / elapsed
            residual = xy - ab[:2]
            ab[:2] += 0.30 * residual
            ab[2:] += 0.05 * residual / elapsed
        else:
            for key in ("Raw", "MA"):
                results[key][i] = results[key][i - 1]
        results["AlphaBeta"][i] = ab
        polar, results["Polar-KF"][i] = _polar_step(polar, dt, z, R, F)
        for key, state in standalone.items():
            ukf = key == "UKF"
            mode = "CT" if ukf else key[:2]
            pred = _predict(state, mode, dt, dyn, ukf)
            standalone[key], _ = _correct(pred, z, R, ukf)
            results[key][i] = standalone[key][0][:4]
        for key, bank in imm.items():
            results[key][i] = bank.step(dt, z, R, dyn)
        results["PF"][i] = pf.step(dt, xy, cart_R, dyn["CT"][1][:4, :4])
    return results


def gated_ct(rows, sigma_r, sigma_a):
    """Sensitivity check added after inspecting classical baseline errors.

    Same CT-EKF as run_filters. Reject the whole detection above a fixed
    2-D normalized innovation threshold, -2 log(0.001). No truth is used.
    """
    prior = np.diag([0.0, 0.0, _SPEED_SD**2, _SPEED_SD**2])
    R = np.diag([max(sigma_r, 0.05) ** 2, max(sigma_a, 1.0e-5) ** 2])
    prev, r, a = rows[0]
    pos, prior[:2, :2] = _xy([r, a], R)
    state = _extend((np.r_[pos, 0.0, 0.0], prior), "CT")
    for t, r, a in rows[1:]:
        dt = t - prev
        prev = t
        pred = _predict(state, "CT", dt, _dynamics(dt), False)
        z = None if r is None else np.array([r, a])
        state, _ = _correct(pred, z, R, False, nis_limit=-2 * math.log(0.001))
    return state[0][:4]
