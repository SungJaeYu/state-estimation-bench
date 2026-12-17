"""Deterministic observations. Only blind() may cross the model boundary."""

from dataclasses import dataclass
import hashlib
import json
import math
import random

from targets import (
    MANEUVER_NAMES,
    MotionSegment,
    RadarSensorModel,
    SegmentedScenario,
    Target,
    scenario_maneuver,
)

LABELS = (
    "Straight 100 m/s",
    "Straight 200 m/s",
    "Straight 300 m/s",
    "Turn 1°/s",
    "Turn 2°/s",
    "Turn 4°/s",
    "S-turn reversal",
    "Accelerate 2 m/s²",
    "Brake 5 m/s²",
    "Increasing turn rate",
)
ENDS = (15, 15, 15, 24, 24, 24, 33, 25, 53, 19)
STRESS = ("gap", "spike", "burst", "irregular", "compound", "wrap")
STRESS_LABELS = (
    "Final 1 s gap",
    "Single outlier",
    "Outlier burst",
    "Irregular timing",
    "Acceleration and turns",
    "Bearing wrap",
)
SR, SA = 10.0, 0.01


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(compact(obj).encode()).hexdigest()


@dataclass
class Case:
    id: str
    label: str
    seed: int
    rows: list
    truth: list
    sr: float
    sa: float

    def blind(self):
        return dict(sigma_range_m=self.sr, sigma_azimuth_rad=self.sa, observations=self.rows)


def make_case(i, trial=0, seconds=5, noise=1.0):
    """32 cases, 2 initial directions per preset. Related stress cases reuse the noise."""
    if not 0 <= i < 32 or not 0 < seconds <= 30:
        raise ValueError("case index or history length out of bounds")
    j, north = divmod(i, 2)
    condition = "nominal" if j < 10 else STRESS[j - 10]
    k = j if j < 10 else 5
    seed = 61501 + trial * 100 + (i if j < 10 or j >= 14 else 10 + north)
    label = (LABELS[k] if j < 10 else STRESS_LABELS[j - 10]) + (" · North" if north else " · East")
    motion = scenario_maneuver(MANEUVER_NAMES[k], outbound=bool(north))
    end = ENDS[k]
    if condition == "compound":
        motion = SegmentedScenario(
            motion.target,
            [
                MotionSegment(10, 0),
                MotionSegment(3, 0.073, 4),
                MotionSegment(1.5, -0.052, -3),
                MotionSegment(1, 0.018, 6),
            ],
        )
        end = 15
    elif condition == "wrap":
        label = STRESS_LABELS[-1] + (" · Westbound" if north else " · Eastbound")
        sign = -1 if north else 1
        motion = SegmentedScenario(
            Target(1, -2500 * sign, -4000, 200 * sign, 0), [MotionSegment(40, 0)]
        )
        end = 15
    # Phase choices never depend on measurement noise or observed errors.
    if seconds > end:
        raise ValueError("requested window starts before this maneuver")
    t0 = end - seconds
    motion.update(t0)
    sensor = RadarSensorModel(SR * noise, SA * noise, pd=1.0, clutter_rate=0)
    rng, clock = random.Random(seed), random.Random(seed + 170000)
    truth, rows = [], []
    tprev = 0
    for tick in range(seconds * 10 + 1):
        t = tick * 100
        if condition == "irregular" and 0 < tick < seconds * 10:
            t += clock.randint(-44, 44)
        motion.update((t - tprev) / 1000)
        tprev = t
        obj = motion.target
        (z,) = sensor.measure([obj], t, rng)
        r, a = z.range_m, z.azimuth_rad
        remain = seconds * 10 - tick
        if (condition == "spike" and remain == 1) or (
            condition == "burst" and 1 <= remain <= 5
        ):
            r += 180
            a += 0.045
        a = (a + math.pi) % math.tau - math.pi
        rows.append(
            [t / 1000, None, None]
            if condition == "gap" and remain < 10
            else [t / 1000, round(r, 3), round(a, 7)]
        )
        truth.append([obj.x_m, obj.y_m, obj.vx_mps, obj.vy_mps])
    return Case(f"C{i+1:02d}", label, seed, rows, truth, SR * noise, SA * noise)


def cases(trial=0):
    return [make_case(i, trial) for i in range(32)]
