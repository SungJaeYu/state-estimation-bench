"""Paired, deterministic follow-ups for the 16 seed-zero bounded paths.

Only Case.blind() is exposed to an estimator. Forecast truth stays separate.
Run this module directly to check all panel identities without model calls.
"""

from dataclasses import replace

import numpy as np

import bounded_cases as b

COMPONENTS = ("scale", "drift", "burst", "scatter", "tail")
WINDOWS = (1, 3, 5, 10)
HORIZONS = (1, 3, 5)


def _draws(c):
    """Replay the exact random draws before the dropout mask in noise_cases.observe."""
    rng = np.random.default_rng(c.seed)
    z = rng.normal(size=(51, 2))
    sign = 1 if rng.random() < 0.5 else -1
    return z, sign


def _rows(t, state, errors, miss):
    x, y = state[:, :2].T
    r = np.hypot(x, y) + errors[:, 0]
    a = (np.arctan2(x, y) + errors[:, 1] + np.pi) % (2 * np.pi) - np.pi
    if np.min(r) <= 0:
        raise ValueError("range")
    return [
        (
            [float(time), None, None]
            if miss[i]
            else [float(time), round(float(r[i]), 3), round(float(a[i]), 7)]
        )
        for i, time in enumerate(t)
    ]


def ablate(m, component):
    """Remove one effect from p17. None reconstructs the original for a parity check."""
    if component is not None and component not in COMPONENTS:
        raise ValueError(f"unknown component {component}")
    c = b.make(m, 17, 0)
    z, sign = _draws(c)
    errors = z * [c.sr, c.sa]
    if component != "scale":
        errors *= 1.6
    if component != "drift":
        errors[:, 0] += sign * 7 * b.T
    if component != "burst":
        errors[40:43] += sign * np.array([145.0, -0.05])
    # The two masks have disjoint support. The burst interval remains observed.
    miss = np.array([r is None for _, r, _ in c.rows])
    if component == "scatter":
        miss[:46] = False
    elif component == "tail":
        miss[46:] = False
    rows = _rows(b.T, np.asarray(c.truth), errors, miss)
    if component is None:
        if rows != c.rows:
            raise ValueError("mixed reconstruction no longer matches the source")
        return c
    return replace(c, id=f"A{m:02}-{component}", rows=rows)


def history(m, p, seconds):
    """Use a nested observation history, always estimating the same state at t=5 s.

    Shorter windows retain missing readings even at the start. For the additional
    5 s of prehistory, velocity equals the initial velocity, with shared independent
    Gaussian draws across p0/p17. Drift extends linearly through t=0. No earlier burst.
    """
    if p not in (0, 17) or seconds not in WINDOWS:
        raise ValueError("unsupported profile or duration")
    c = b.make(m, p, 0)
    if seconds <= 5:
        n = int(10 * seconds) + 1
        rows, truth = c.rows[-n:], c.truth[-n:]
    else:
        t = np.arange(-50, 0, dtype=float) / 10
        x0 = np.array(c.truth[0])
        pre = np.tile(x0, (len(t), 1))
        pre[:, :2] += t[:, None] * x0[2:]
        rng = np.random.default_rng([c.seed, 301])
        errors = rng.normal(size=(len(t), 2)) * [c.sr, c.sa]
        miss = np.zeros(len(t), dtype=bool)
        if p == 17:
            _, sign = _draws(c)
            errors *= 1.6
            errors[:, 0] += sign * 7 * t
            miss[2:] = rng.random(len(t) - 2) < 0.15
        rows = _rows(t, pre, errors, miss) + c.rows
        truth = pre.tolist() + c.truth
    return replace(c, id=f"H{m:02}-{p:02}-{int(seconds):02}", rows=rows, truth=truth)


def future(m):
    """Score-only XY at t=6,8,10 s. Continue each original acceleration law.

    The original acceleration bound describes the observed 0..5 s period. The
    ramp commands can exceed that bound after the observation window.
    """
    return b.state(m, 0, 5.0 + np.asarray(HORIZONS))[:, :2]


def extra(group):
    """New requests only. The five-second history uses the existing p0/p17 records."""
    if group == "ablation":
        for m in range(16):
            ablate(m, None)
            for component in COMPONENTS:
                yield ablate(m, component), "direct", "medium"
    elif group == "history":
        for m, p, _ in b.panel():
            for seconds in WINDOWS:
                if seconds != 5:
                    yield history(m, p, seconds), "direct", "medium"
    elif group == "forecast":
        for m, p, s in b.panel():
            yield replace(b.make(m, p, s), id=f"F{m:02}-{p:02}"), "forecast", "medium"
    else:
        raise ValueError(f"unknown group {group}")


def _check():
    for m in range(16):
        ref = ablate(m, None)
        for key in COMPONENTS:
            c = ablate(m, key)
            assert c.truth == ref.truth
            changed = {j for j, (a, z) in enumerate(zip(c.rows, ref.rows)) if a != z}
            if key == "burst":
                assert changed == {40, 41, 42}
            elif key == "tail":
                assert changed == set(range(46, 51))
            elif key == "scatter":
                assert changed == {
                    j for j, row in enumerate(ref.rows[:46]) if row[1] is None
                }
            else:
                assert [r[1] is None for r in ref.rows] == [
                    r[1] is None for r in c.rows
                ]
        for p in (0, 17):
            src = b.make(m, p, 0)
            prev = None
            for seconds in WINDOWS:
                c = history(m, p, seconds)
                assert len(c.truth) == len(c.rows) == 10 * seconds + 1
                assert c.rows[-1][0] == 5 and c.rows[0][0] == 5 - seconds
                assert c.truth[-1] == src.truth[-1]
                if seconds == 5:
                    assert src.blind() == c.blind()
                if prev:
                    assert c.rows[-len(prev.rows) :] == prev.rows
                    assert c.truth[-len(prev.truth) :] == prev.truth
                prev = c
            assert all(r[1] is not None for r in prev.rows[:2])
        f = future(m)
        assert f.shape == (3, 2) and np.isfinite(f).all()
    ids = set()
    for group, count in (("ablation", 80), ("history", 96), ("forecast", 32)):
        batch = list(extra(group))
        assert len(batch) == count
        for c, mode, _ in batch:
            assert c.id not in ids
            ids.add(c.id)
            if mode == "forecast":
                assert c.blind() == b.make(int(c.id[1:3]), int(c.id[4:]), 0).blind()
    print("Passed 16 mixed reconstructions, 32 nested histories, 208 new inputs.")


if __name__ == "__main__":
    _check()
