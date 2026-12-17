"""Run the 16 × 18 × 16 CPU grid. No API access or model requests.

Run from the repository root with: python noise_grid.py --workers 4
Pass --bounded to use the independent acceleration-limited trajectory family.
Interrupted runs reuse completed cells with matching observations and estimator code.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
import os
from pathlib import Path
import sys
import tempfile
import time

# Keep each process single-threaded when using a multi-threaded BLAS build.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from evaluate import estimates, write_csv
from learned import load_models
from noise_cases import make
from scenarios import digest

M, P, S = 16, 18, 16
METHODS = (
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
    "Gated CT",
    "Equal blend",
    "Robust-LS",
    "LSTM",
    "Transformer",
)
CACHE = Path("runs")
OUT = Path("out")


@lru_cache(maxsize=1)
def models():
    return load_models("models.npz")


def fingerprint():
    # Source files control dynamics, method ordering, inference, and input construction.
    sources = ("filters.py", "learned.py", "models.npz", "evaluate.py", "noise_grid.py")
    return digest(
        [
            sys.version,
            np.__version__,
            *[sha256(Path(f).read_bytes()).hexdigest() for f in sources],
        ]
    )


def save(path, **arrays):
    """Publish only after the zip archive is complete. Arrays have no object dtype."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        draft = Path(tmp.name)
        np.savez_compressed(tmp, **arrays)
    draft.replace(path)


def cell(job):
    m, p, version, bounded = job
    if bounded:
        from bounded_cases import make as make_bounded

        generator = make_bounded
    else:
        generator = make
    batch = [generator(m, p, s) for s in range(S)]
    hashes = [digest(c.blind()) for c in batch]
    truth = np.array([c.truth[-1] for c in batch], dtype=np.float64)
    key = digest([version, m, p, hashes, [int(c.seed) for c in batch], truth.tolist()])
    path = CACHE / ("bounded" if bounded else "grid") / f"m{m:02d}-p{p:02d}.npz"
    shape = (S, len(METHODS), 4)
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if archive["key"].item() == key:
                values = archive["values"]
                if values.shape == shape and np.isfinite(values).all():
                    return m, p, values, truth, hashes, True

    values = np.empty(shape, np.float64)
    for s, c in enumerate(batch):
        try:
            result = estimates(c, models=models())
            if set(result) != set(METHODS):
                raise ValueError("Unexpected CPU methods")
            values[s] = [result[name] for name in METHODS]
        except Exception as exc:
            raise RuntimeError(f"Unscored case m={m}, p={p}, s={s}, id={c.id}") from exc
    if not (np.isfinite(values).all() and np.isfinite(truth).all()):
        raise ArithmeticError(f"Nonfinite result m={m}, p={p}")
    save(path, key=key, values=values)
    return m, p, values, truth, hashes, False


def summarize(pos, vel, *, details=False):
    """Pool individual endpoint errors equally, without clipping or trimming."""
    pos = pos.reshape(-1, len(METHODS))
    vel = vel.reshape(-1, len(METHODS))
    pr, vr = (np.sqrt(np.mean(np.square(x), axis=0)) for x in (pos, vel))
    median, p95 = np.percentile(pos, [50, 95], axis=0)
    v95 = np.percentile(vel, 95, axis=0)
    for i, method in enumerate(METHODS):
        row = dict(
            method=method,
            n=len(pos),
            pos_rmse_m=pr[i],
            vel_rmse_mps=vr[i],
            pos_median_m=median[i],
            pos_p95_m=p95[i],
            vel_p95_mps=v95[i],
        )
        if details:
            row.update(
                pos_max_m=pos[:, i].max(),
                vel_max_mps=vel[:, i].max(),
                pos_over_100m=int((pos[:, i] > 100).sum()),
            )
        yield row


def export(values, truth, hashes, *, bounded=False):
    prefix = "bounded_grid" if bounded else "grid"
    if not (
        np.isfinite(values).all()
        and np.isfinite(truth).all()
        and (np.char.str_len(hashes) == 64).all()
    ):
        raise ValueError("Grid incomplete")
    with np.errstate(invalid="raise", over="raise"):
        delta = values - truth[..., None, :]
        pos = np.linalg.norm(delta[..., :2], axis=-1)
        vel = np.linalg.norm(delta[..., 2:], axis=-1)
        summary = []
        for scope, j, pe, ve in [
            ("all", "", pos, vel),
            *(("motion", m, pos[m], vel[m]) for m in range(M)),
            *(("profile", p, pos[:, p], vel[:, p]) for p in range(P)),
        ]:
            summary.extend(
                dict(scope=scope, index=j, **r) for r in summarize(pe, ve, details=True)
            )
        write_csv(OUT / f"{prefix}_summary.csv", summary)
        write_csv(
            OUT / f"{prefix}.csv",
            (
                dict(m=m, p=p, **r)
                for m, p in product(range(M), range(P))
                for r in summarize(pos[m, p], vel[m, p])
            ),
        )

    save(
        OUT / f"{prefix}.npz",
        names=np.array(METHODS),
        estimates=values,
        truth=truth,
        input_hashes=hashes,
    )
    where = np.unravel_index(pos.argmax(), pos.shape)
    print(
        "Largest position error:",
        f"{pos[where]:.3f} m",
        METHODS[where[3]],
        "m,p,s =",
        tuple(map(int, where[:3])),
    )


def run(workers, bounded=False):
    start = time.perf_counter()
    (CACHE / ("bounded" if bounded else "grid")).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    shape = (M, P, S)
    values = np.full(shape + (len(METHODS), 4), np.nan)
    truth = np.full(shape + (4,), np.nan)
    hashes = np.full(shape, "", dtype="U64")
    version = fingerprint()
    jobs = [(m, p, version, bounded) for m, p in product(range(M), range(P))]
    reused = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, (m, p, v, t, h, cached) in enumerate(pool.map(cell, jobs), 1):
            values[m, p], truth[m, p], hashes[m, p] = v, t, h
            reused += cached
            if count % 12 == 0 or count == 1:
                print(
                    f"{count*S}/{M*P*S} windows, {reused} cached cells, "
                    f"{time.perf_counter()-start:.1f} s",
                    flush=True,
                )
    export(values, truth, hashes, bounded=bounded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=4, type=int, choices=range(1, 33))
    parser.add_argument(
        "--bounded", action="store_true", help="Use the bounded trajectory grid"
    )
    args = parser.parse_args()
    run(args.workers, args.bounded)
