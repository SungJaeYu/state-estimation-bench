"""Second family. Random starts with smooth acceleration commands in a fixed rotated basis."""

from functools import lru_cache
import numpy as np
from noise_cases import observe, T, PROFILES

PATHS = [
    "Straight cruise",
    "Acceleration",
    "Deceleration",
    "Accelerate then brake",
    "Left bend",
    "Right bend",
    "Turn entry",
    "Turn exit",
    "Direction change",
    "Double reversal",
    "Lateral shift",
    "Swerve and return",
    "Accelerating bend",
    "Decelerating bend",
    "Late turn",
    "Irregular acceleration",
]
NODES, WEIGHTS = np.polynomial.legendre.leggauss(32)


def command(m, t):
    """Return acceleration along and perpendicular to the initial direction."""
    flat = np.ones_like(t)
    z = np.zeros_like(t)
    pi = np.pi
    return np.stack(
        [
            (z, z),
            (4 * flat, z),
            (-4 * flat, z),
            (4 * np.cos(pi * t / 5), z),
            (z, 8 * flat),
            (z, -8 * flat),
            (z, 9 * t / 5),
            (z, 9 * (1 - t / 5)),
            (z, 9 * np.cos(pi * t / 5)),
            (z, -9 * np.cos(2 * pi * t / 5)),
            (z, 9 * np.sin(2 * pi * t / 5)),
            (z, 9 * np.sin(4 * pi * t / 5) * np.sin(pi * t / 5) ** 2),
            (4 * flat, 7 * flat),
            (-4 * flat, -7 * flat),
            (z, -9 * np.exp(-(((t - 4.55) / 0.45) ** 2))),
            (4 * np.sin(1.91 * t), 5 * np.cos(1.3 * t) + 4 * np.sin(2.83 * t)),
        ][m],
        axis=-1,
    )


@lru_cache(maxsize=256)
def initial(m, s):
    rng = np.random.default_rng(1425000 + 100 * m + s)
    r = rng.uniform(1800, 10000)
    bearing, theta = rng.uniform(-np.pi, np.pi, 2)
    pos = r * np.array([np.sin(bearing), np.cos(bearing)])
    axes = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    speed = rng.uniform(80.0, 240.0)
    gain = rng.uniform(0.8, 1.15)
    return pos, axes, speed, gain


def state(m, s, t):
    pos, axes, speed, gain = initial(m, s)
    # Integrate a(u) and (t-u)a(u) over [0,t]. No time differencing of noisy positions.
    t = np.asarray(t)[:, None]
    u = t * (NODES + 1.0) * 0.5
    a = gain * command(m, u) @ axes
    w = (WEIGHTS * 0.5 * t)[..., None]
    dp = np.sum(w * (t - u)[..., None] * a, axis=1)
    dv = np.sum(w * a, axis=1)
    v0 = axes[0] * speed
    return np.column_stack([pos + v0 * t + dp, v0 + dv])


@lru_cache(maxsize=256)
def trajectory(m, s):
    x = state(m, s, T)
    x.setflags(write=False)
    return x


def make(m, p, s):
    if not (0 <= m < 16 and 0 <= p < 18 and 0 <= s < 16):
        raise ValueError("case outside grid")
    return observe(m, p, s, trajectory(m, s), PATHS[m], "B", 1726000 + 100 * m + s)


def panel():
    for m in range(16):
        for p in (0, 17):
            yield m, p, 0
