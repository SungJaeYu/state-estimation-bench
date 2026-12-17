"""Wave 2: paired 5-second planar trajectories in SI units. No dependence on model responses."""

from functools import lru_cache
import math
import numpy as np
from scenarios import Case

PATHS = [
    "Diagonal cruise",
    "Straight acceleration",
    "Brake to rest",
    "Stop and restart",
    "Gentle arc",
    "U-turn",
    "Ellipse",
    "Expanding spiral",
    "S-turn",
    "Zigzag",
    "Figure eight",
    "Growing oscillation",
    "Variable-speed turn",
    "Bearing wrap",
    "Tightening turn",
    "Brake and reverse",
]
PROFILES = [
    "Nominal",
    "Low noise",
    "High noise",
    "Extreme noise",
    "Range noise",
    "Bearing noise",
    "Temporal correlation",
    "Heavy tails",
    "Range drift",
    "Bearing bias",
    "Coarse quantization",
    "Single outlier",
    "Outlier burst",
    "Random misses",
    "Final 1 s gap",
    "Periodic interference",
    "Correlated channels",
    "Mixed errors",
]
T = np.arange(51, dtype=float) / 10
OFFSETS = [
    (1700, 2100),
    (-900, 2700),
    (1300, 1600),
    (-1200, 1800),
    (2600, 1100),
    (-1200, 900),
    (590, 850),
    (-820, 730),
    (-510, 2150),
    (1130, 570),
    (-680, 500),
    (830, 1180),
    (920, 1640),
    (-490, -2600),
    (750, 1220),
    (-1300, 680),
]


def position(m, t):
    """East, north. Smooth or piecewise C1 functions admit complex-step differentiation."""
    pi = np.pi
    if m == 0:
        x, y = 135 * t, -76 * t
    elif m == 1:
        x, y = 65 * t + 13 * t * t, 0.48 * (65 * t + 13 * t * t)
    elif m == 2:
        u = np.where(t.real < 4, t, 4.0)
        x, y = -135 * u + 16.875 * u * u, 60 * u - 7.5 * u * u
    elif m == 3:
        u = np.where(t.real > 2, t - 2, 0.0)
        x, y = 8 * u * u, -5 * u * u
    elif m == 4:
        x, y = 1850 * np.sin(0.11 * t), 1850 * (np.cos(0.11 * t) - 1)
    elif m == 5:
        x, y = 165 * np.sin(pi * t / 5), 165 * (1 - np.cos(pi * t / 5))
    elif m == 6:
        x, y = 90 * np.cos(2 * pi * t / 5), 47 * np.sin(2 * pi * t / 5)
    elif m == 7:
        x, y = (28 + 16 * t) * np.cos(2.4 * pi * t / 5), (28 + 16 * t) * np.sin(
            2.4 * pi * t / 5
        )
    elif m == 8:
        x, y = 170 * t, 88 * np.sin(2 * pi * t / 5)
    elif m == 9:
        u = (2 * pi / 2.1) * t
        x, y = 92 * t, 44 * np.arcsin(0.90 * np.sin(u))
    elif m == 10:
        x, y = 70 * np.sin(2 * pi * t / 5), 40 * np.sin(4 * pi * t / 5)
    elif m == 11:
        x, y = -105 * t, (10 + 10 * t) * np.sin(3.4 * pi * t / 5)
    elif m == 12:
        u = 0.32 * t + 0.15 * np.sin(2 * pi * t / 5)
        x, y = 370 * (np.cos(u) - 1), 370 * np.sin(u)
    elif m == 13:
        x, y = 195 * t, -32 * t + 32 * np.sin(1.3 * t)
    elif m == 14:
        u = 0.07 * t + 0.086 * t * t
        x, y = 205 * np.sin(u), 205 * (1 - np.cos(u))
    elif m == 15:
        # Smooth reversal of angular motion at 3 s.
        u = 0.84 * t - 0.14 * t * t
        x, y = 185 * (np.cos(u) - 1), 185 * np.sin(u)
    else:
        raise ValueError("unknown path")
    return np.column_stack((x + OFFSETS[m][0], y + OFFSETS[m][1]))


@lru_cache(maxsize=16)
def trajectory(m):
    # No future observations are consulted. Use the derivative of the exact path.
    v = position(m, T + 1.0e-20j).imag / 1.0e-20
    truth = np.column_stack((position(m, T), v))
    truth.setflags(write=False)
    return truth


def make(m, p, s):
    if not (0 <= m < 16 and 0 <= p < 18 and 0 <= s < 16):
        raise ValueError("case outside grid")
    return observe(m, p, s, trajectory(m), PATHS[m], "C", 820100 + 100 * m + s)


def observe(m, p, s, truth, label, prefix, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(51, 2))
    e = z * [10.0, 0.01]
    miss = np.zeros(51, dtype=bool)
    sign = 1 if rng.random() < 0.5 else -1
    if 1 <= p <= 5:
        e = z * np.array([[3, 0.003], [25, 0.025], [50, 0.05], [50, 0.01], [10, 0.05]][p - 1])
    elif p == 6:
        for j in range(1, 51):
            e[j] = 0.9 * e[j - 1] + math.sqrt(0.19) * e[j]
    elif p == 7:
        e = e / np.sqrt(rng.chisquare(3, size=(51, 2)))
    elif p == 8:
        e[:, 0] += sign * 16 * T
    elif p == 9:
        e[:, 1] += sign * 0.035
    elif p == 11:
        e[49] += sign * np.array([180, 0.045])
    elif p == 12:
        e[45:50] += sign * np.array([180, 0.045])
    elif p == 13:
        miss[2:] = rng.random(49) < 0.35
    elif p == 14:
        miss[41:] = True
    elif p == 15:
        e[::5] += np.array([110, -0.035]) * sign
    elif p == 16:
        e[:, 1] = 0.01 * (0.85 * z[:, 0] + math.sqrt(1 - 0.85**2) * z[:, 1])
    elif p == 17:
        e *= 1.6
        e[:, 0] += sign * 7 * T
        e[40:43] += sign * np.array([145.0, -0.05])
        miss[2:] = rng.random(49) < 0.15
        miss[40:43] = False
        miss[46:] = True
    x, y = truth[:, :2].T
    r, a = np.hypot(x, y) + e[:, 0], np.arctan2(x, y) + e[:, 1]
    if p == 10:
        r, a = np.rint(r / 40) * 40, np.rint(a / 0.025) * 0.025
    a = (a + np.pi) % (2 * np.pi) - np.pi
    if np.min(r) <= 0:
        raise ValueError("range")
    rows = [
        (
            [float(t), None, None]
            if miss[j]
            else [float(t), round(float(r[j]), 3), round(float(a[j]), 7)]
        )
        for j, t in enumerate(T)
    ]
    # All estimators get the same fixed nominal specification even under misspecification.
    return Case(
        f"{prefix}{m:02d}-{p:02d}-{s:02d}",
        label + " · " + PROFILES[p],
        seed,
        rows,
        truth.tolist(),
        10.0,
        0.01,
    )


def panel():
    """Six conditions per path. Each secondary profile hits one path in each family."""
    for m in range(16):
        family, member = divmod(m, 4)
        profiles = [0, 17] + [1 + 4 * k + (member + family * (k + 1)) % 4 for k in range(4)]
        for p in profiles:
            yield m, p, 0
