"""Paired trajectory bootstrap for the original t=5 s estimates (horizon zero).

The grouping unit is a path, including both measurements of that path in the
combined comparison. Negative RMSE differences favor Astra Direct. Win counts
are head-to-head on individual original endpoints, not resampled wins.

These percentiles describe sensitivity to weighting this fixed set of synthetic
paths. Only the original response per input is used, so they do not measure
session-to-session variation or guarantee future performance.
"""

import csv
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
METHODS = ("Astra Direct", "Transformer")
SEED, N_BOOT = 20261217, 50_000


def load():
    errors = np.full((16, 2, 2, 2), np.nan)  # path, profile, method, metric
    with (ROOT / "results/noise/endpoints.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["pool"] != "bounded" or r["method"] not in METHODS:
                continue
            m, p = int(r["m"]), int(r["p"])
            idx = (m, (0, 17).index(p), METHODS.index(r["method"]))
            if r["case"] != f"B{m:02}-{p:02}-00" or not np.isnan(errors[idx]).all():
                raise ValueError("unexpected path, seed or duplicate endpoint")
            errors[idx] = float(r["pos_error_m"]), float(r["vel_error_mps"])
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("incomplete or invalid paired panel")
    return errors


def paired():
    errors = load()
    draws = np.random.default_rng(SEED).integers(0, 16, size=(N_BOOT, 16))
    for group, profiles in (("nominal", [0]), ("mixed", [1]), ("combined", [0, 1])):
        for i, (metric, unit) in enumerate((("position", "m"), ("velocity", "m/s"))):
            endpoint = np.take(errors[..., i], profiles, axis=1)
            # Average squared errors *within path* before resampling. Each draw
            # jointly selects both methods and every profile in the group.
            mse_path = np.mean(endpoint**2, axis=1)
            a, t = np.sqrt(mse_path.mean(axis=0))
            rmse = np.sqrt(mse_path[draws].mean(axis=1))
            low, high = np.percentile(rmse[:, 0] - rmse[:, 1], [2.5, 97.5])
            gap = endpoint[:, :, 0] - endpoint[:, :, 1]
            yield dict(
                group=group,
                horizon_s=0,
                metric=metric,
                unit=unit,
                paths=len(mse_path),
                endpoints=gap.size,
                astra_rmse=round(a, 6),
                transformer_rmse=round(t, 6),
                astra_minus_transformer=round(a - t, 6),
                p025=round(low, 6),
                p975=round(high, 6),
                astra_wins=int((gap < 0).sum()),
                transformer_wins=int((gap > 0).sum()),
                ties=int((gap == 0).sum()),
                replicates=N_BOOT,
                seed=SEED,
            )


if __name__ == "__main__":
    rows = list(paired())
    with (ROOT / "results/robustness.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
