"""CPU reference calculations for the five follow-up studies, entirely offline.

Run OPENBLAS_NUM_THREADS=1 python pc.py. The PC baselines are deterministic, so
repeated prompts and reasoning-effort settings share the same Bxx-pp-00 rows.

* Filtering starts at the first detection. Missing samples after that, including
  the final gaps, remain in the input. The end time always stays at t=5s.
* Robust-LS uses the full window at actual sample times. For LSTM/Transformer,
  preserve the frozen weights and the ten-token design. Pool into ten equal
  time bins with relative time and counts rescaled by the window duration.
  The first bin includes both the start and its right endpoint, as in training.
  Off-5s results test this preprocessing adaptation outside the training duration.
* Each of the 16 final states has a constant-velocity (CV) forecast. In addition
  CA-EKF and CT-EKF propagate their own latent acceleration and turn rate over
  the same horizons by appending timestamps with no observations. Truth is
  accessed only after every forecast has been produced.
"""

import csv
from pathlib import Path

import numpy as np

import bounded_cases as b
import filters
import learned
import variants

ROOT = Path.cwd()
FIELDS = (
    "id",
    "method",
    "horizon",
    "x",
    "y",
    "vx",
    "vy",
    "pos_error_m",
    "vel_error_mps",
)
BANK = ("CV-EKF", "CA-EKF", "CT-EKF")


def pool_tokens(err, sigma, t, valid):
    """Generalize learned._tokens from 50 intervals to 10, 30, 50 or 100."""
    per_bin, remainder = divmod(valid.shape[-1] - 1, 10)
    if remainder or not per_bin:
        raise ValueError("expected a whole number of intervals per bin")
    cuts = np.r_[0, np.arange(1, 10) * per_bin + 1]
    mask = valid[:, None, :]

    def total(a):
        return np.add.reduceat(a * mask, cuts, axis=2)

    counts = total(1.0)
    den = np.maximum(counts, 1.0)
    scaled = np.clip(err / (sigma + 8.0), -4.0, 4.0)
    avg = total(scaled) / den
    seconds = -t[..., :1]  # learned._anchor expresses times relative to the endpoint
    features = [
        avg,
        total(np.clip(err / 40.0, -4.0, 4.0)) / den,
        np.sqrt(np.maximum(0, total(scaled**2) / den - avg**2)),
        total(np.log(sigma / 25.0)) / den,
        np.broadcast_to(counts / per_bin, avg.shape),
        np.broadcast_to(total(t / (seconds / 2) + 1) / den, avg.shape),
        np.broadcast_to(np.linspace(-1, 1, 10), avg.shape),
    ]
    return np.stack(features, axis=-1).reshape(-1, 10, len(features))


def residuals(rows, models):
    data = np.asarray(rows, dtype=float)
    valid = np.isfinite(data[:, 1:]).all(axis=1)[None, :]
    if valid.sum() < 2 or not np.allclose(
        np.diff(data[:, 0]), 0.1, atol=1.0e-10, rtol=0
    ):
        raise ValueError("need a 10 Hz window with at least two detections")
    t, r, az = np.nan_to_num(data).T
    anchor, basis, *args = learned._anchor(t[None], r[None], az[None], valid)
    tokens = pool_tokens(*args, valid)
    if len(rows) == 51:
        np.testing.assert_allclose(
            tokens, learned._tokens(*args, valid), rtol=0, atol=1.0e-12
        )
    out = {"Robust-LS": learned._world(basis, anchor)}
    for name, params in models.items():
        delta = learned._forward(params, tokens).reshape(1, 2, 2) * learned.SCALE
        out[name] = learned._world(basis, anchor + delta)
    return out


def estimates(rows, sr, sa, seed, models, forecast=False):
    """Only observations, sensor settings, PRNG seed and fixed weights enter here."""
    first = next(i for i, obs in enumerate(rows) if obs[1] is not None)
    scans = rows[first:]
    n = len(scans)
    horizons = variants.HORIZONS if forecast else ()
    propagation = [[rows[-1][0] + h, None, None] for h in horizons]
    traces = filters.run_filters(scans + propagation, sr, sa, seed=seed)
    end = {key: seq[n - 1] for key, seq in traces.items()}
    end["Gated CT"] = filters.gated_ct(scans, sr, sa)
    end["Equal blend"] = np.mean([end[k] for k in BANK], axis=0)
    end.update(residuals(rows, models))
    if len(end) != 16 or not np.isfinite(list(end.values())).all():
        raise ArithmeticError("invalid CPU endpoint")
    ahead = {}
    for i, h in enumerate(horizons):
        ahead[h] = {name + " + CV": x[:2] + h * x[2:] for name, x in end.items()}
        for mode in ("CA", "CT"):
            key = mode + "-EKF"
            ahead[h][key + " + " + mode] = traces[key][n + i, :2]
        if not np.isfinite(list(ahead[h].values())).all():
            raise ArithmeticError("invalid CPU forecast")
    return end, ahead


def result_rows(case_id, h, predictions, actual):
    for method, state in predictions.items():
        error = state - actual
        pos = np.linalg.norm(error[:2])
        velocities = ("", "") if h else tuple(state[2:])
        vel = "" if h else np.linalg.norm(error[2:])
        yield (case_id, method, h, *state[:2], *velocities, pos, vel)


def build():
    models = learned.load_models(ROOT / "models.npz")
    with (ROOT / "results/noise/endpoints.csv").open() as f:
        original = {
            (r["case"], r["method"]): [float(r[k]) for k in FIELDS[3:]]
            for r in csv.DictReader(f)
            if r["pool"] == "bounded"
            and r["method"] not in ("Astra Direct", "Astra Hybrid")
        }
    records, ref_inputs = [], {}
    for m, p, s in b.panel():
        c = b.make(m, p, s)
        ref_inputs[m, p] = c.blind()
        end, _ = estimates(c.rows, c.sr, c.sa, c.seed, models)
        for row in result_rows(c.id, 0, end, c.truth[-1]):
            np.testing.assert_allclose(
                row[3:], original.pop(row[:2]), atol=5.1e-7, rtol=0
            )
            records.append(row)
    assert not original and len(records) == 512
    print(
        "Verified all 512 reference endpoints against the original B panel.", flush=True
    )
    for group in ("ablation", "history", "forecast"):
        for c, mode, _ in variants.extra(group):
            end, ahead = estimates(
                c.rows, c.sr, c.sa, c.seed, models, mode == "forecast"
            )
            if mode == "forecast":
                m, p = map(int, c.id[1:].split("-"))
                assert c.blind() == ref_inputs[m, p]
                for h, truth in zip(variants.HORIZONS, variants.future(m), strict=True):
                    records.extend(result_rows(c.id, h, ahead[h], truth))
            else:
                records.extend(result_rows(c.id, 0, end, c.truth[-1]))
    assert len(records) == len({r[:3] for r in records}) == 208 * 16 + 32 * 3 * 18
    return records


if __name__ == "__main__":
    rows = build()
    out = ROOT / "results/pc.csv"
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} records to {out.name}")
