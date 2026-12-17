"""Offline sensitivity to five Astra Direct replies per fixed input.

Run after score.py. Each synthetic observation sequence has five medium
responses, including its original response. We leave the 17 other estimates
(including the original Astra Hybrid) fixed. Ranks are one plus the number of
strictly smaller RMSEs. Combining five replies incurs five calls and is shown
separately, never added to the single-reply leaderboard.

Each random panel selects one complete reply independently and uniformly
for each of the 32 inputs. The same draw underlies both component profiles
and their union. The empirical percentiles and fractions describe variability
under these choices. They are neither a confidence interval on future data
nor a forecast of service reliability. Trajectories and noise never change.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

import bounded_cases as b

DIRECT = "Astra Direct"
TRANSFORMER = "Transformer"
PROFILES = ("nominal", "mixed", "all")
ROUNDS = range(1, 6)
SEED, DRAWS = 20261217, 50_000
ROOT = Path.cwd() / "results"


def _rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _errors(states, truth):
    """Return the separate Euclidean errors of position and velocity."""
    diff = np.asarray(states) - truth
    return np.linalg.norm(diff.reshape(*diff.shape[:-1], 2, 2), axis=-1)


def _rms(errors):
    return np.sqrt(np.mean(np.square(errors), axis=-2))


def load(results):
    """Validate all 160 replies and the baseline panel before writing results."""
    panel = list(b.panel())
    ids = [f"B{m:02}-{p:02}-{s:02}" for m, p, s in panel]
    profiles = np.array(["nominal" if p == 0 else "mixed" for _, p, _ in panel])
    truth = np.stack([b.trajectory(m, s)[-1] for m, _, s in panel])
    key = {
        (k if j == 1 else f"{k}-r{j}"): (j - 1, i)
        for i, k in enumerate(ids)
        for j in ROUNDS
    }
    replies = np.full((len(ROUNDS), len(ids), 4), np.nan)
    fixed = {}
    for row in _rows(results / "observations.csv"):
        k, method = row["id"], row["method"]
        if k not in key:
            continue  # Effort probes, forecasts, ablations and history variants.
        j, i = key[k]
        if row["horizon"] != "0" or row["profile"] != profiles[i]:
            raise ValueError(f"Wrong endpoint or noise profile on {k}")
        if method == DIRECT:
            target = replies[j, i]
        elif j == 0:
            if method not in fixed:
                fixed[method] = np.full_like(truth, np.nan)
            target = fixed[method][i]
        else:
            raise ValueError(f"Unexpected repeat for {method} on {k}")
        if not np.isnan(target).all():
            raise ValueError(f"Duplicate {method} on {k}")
        target[:] = [float(row[t]) for t in ("x", "y", "vx", "vy")]
        if not np.isfinite(target).all():
            raise ValueError(f"Nonfinite {method} on {k}")
        np.testing.assert_allclose(
            _errors(target, truth[i]),
            [float(row["pos_error_m"]), float(row["vel_error_mps"])],
            atol=1e-8,
            rtol=0,
            err_msg=f"State and error disagree for {method} on {k}",
        )
    missing = np.isnan(replies[:, :, 0]).sum()
    if missing:
        raise ValueError(
            f"{missing} of 160 repeat responses missing. Refresh score.py after collection."
        )
    if (
        len(fixed) != 17
        or not {"Astra Hybrid", TRANSFORMER}.issubset(fixed)
        or not all(np.isfinite(x).all() for x in fixed.values())
    ):
        raise ValueError("Expected an intact panel of 17 fixed comparison methods")

    summary = {}
    for row in _rows(results / "summary.csv"):
        if row["study"] != "repeat":
            continue
        profile = row["profile"]
        k = (profile, int(row["condition"]), row["method"])
        if k in summary or int(row["n"]) != (32 if profile == "all" else 16):
            raise ValueError(f"Duplicate or wrong count for {k}")
        summary[k] = np.array([float(row["position"]), float(row["velocity"])])
    if len(summary) != 3 * 5 * 18:
        raise ValueError(
            "Expected three complete noise groups and all 18 methods in five rounds"
        )
    return replies, fixed, truth, profiles, summary


def analyze(results=ROOT):
    replies, fixed, truth, profiles, summary = load(Path(results))
    errors = _errors(replies, truth)
    rng = np.random.default_rng(SEED)
    choices = rng.integers(0, len(ROUNDS), size=(DRAWS, len(truth)))
    sampled = errors[choices, np.arange(len(truth))]
    rounds, ensembles, sensitivity = [], [], []
    for profile in PROFILES:
        idx = np.flatnonzero((profiles == profile) | (profile == "all"))
        group = dict(profile=profile, n=len(idx))
        reference = {
            name: _rms(_errors(states[idx], truth[idx]))
            for name, states in fixed.items()
        }
        rivals = np.stack(list(reference.values()))
        direct = _rms(errors[:, idx])
        for j in ROUNDS:
            for name, pair in {**reference, DIRECT: direct[j - 1]}.items():
                np.testing.assert_allclose(
                    pair,
                    summary[profile, j, name],
                    rtol=0,
                    atol=1e-8,
                    err_msg=f"Repeat summary mismatch for {profile}, round {j}, {name}",
                )
            pos, vel = direct[j - 1]
            rp, rv = 1 + np.sum(rivals < direct[j - 1], axis=0)
            rounds.append(
                dict(
                    **group,
                    round=j,
                    methods=1 + len(reference),
                    position_rmse_m=pos,
                    position_rank=rp,
                    velocity_rmse_mps=vel,
                    velocity_rank=rv,
                    transformer_position_rmse_m=reference[TRANSFORMER][0],
                    transformer_velocity_rmse_mps=reference[TRANSFORMER][1],
                )
            )
        for name, combine in (
            ("coordinate_mean", np.mean),
            ("coordinate_median", np.median),
        ):
            state = combine(replies[:, idx], axis=0)
            pos, vel = _rms(_errors(state, truth[idx]))
            ensembles.append(
                dict(
                    **group,
                    aggregate=name,
                    calls_per_input=len(ROUNDS),
                    position_rmse_m=pos,
                    velocity_rmse_mps=vel,
                )
            )

        # Reduce only over inputs per random panel. Retain the two metrics separately.
        metrics = _rms(sampled[:, idx])
        qlo, median, qhi = np.percentile(metrics, [2.5, 50, 97.5], axis=0)
        better = metrics[:, 0] < reference[TRANSFORMER][0]
        sensitivity.append(
            dict(
                **group,
                draws=DRAWS,
                seed=SEED,
                transformer_position_rmse_m=reference[TRANSFORMER][0],
                draws_below_transformer=int(better.sum()),
                fraction_below_transformer=float(np.mean(better)),
                position_p025_m=qlo[0],
                position_p50_m=median[0],
                position_p975_m=qhi[0],
                velocity_p025_mps=qlo[1],
                velocity_p50_mps=median[1],
                velocity_p975_mps=qhi[1],
            )
        )
    return rounds, ensembles, sensitivity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=ROOT, help="score.py output directory"
    )
    args = parser.parse_args()
    rounds, ensembles, sensitivity = analyze(args.results)
    _write(args.results / "repeat_rounds.csv", rounds)
    _write(args.results / "repeat_ensemble.csv", ensembles)
    _write(args.results / "repeat_resampling.csv", sensitivity)
    for row in sensitivity:
        print(
            row["profile"],
            "fixed inputs",
            row["n"],
            "draws",
            row["draws"],
            "position RMSE below Transformer",
            f"{row['fraction_below_transformer']:.2%}",
        )


if __name__ == "__main__":
    main()
