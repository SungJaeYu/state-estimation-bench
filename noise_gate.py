"""Exploratory diagnostic. No changes to the scored bank.

Replay the Gaussian conditions with the simulated standard deviations supplied
to the gated CT-EKF. Compare to the nominal setting and to the original CPU grid.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math

import numpy as np
import noise_cases
import bounded_cases
from filters import _correct, _predict, _dynamics, _xy, _extend, _SPEED_SD
from evaluate import write_csv

SIGMAS = [(10, 0.01), (3, 0.003), (25, 0.025), (50, 0.05), (50, 0.01), (10, 0.05)]


def replay(c, sigmas):
    R = np.diag(np.square(sigmas))
    t0, r, a = c.rows[0]
    P = np.diag([0.0, 0.0, _SPEED_SD**2, _SPEED_SD**2])
    xy, P[:2, :2] = _xy([r, a], R)
    state = _extend((np.r_[xy, 0.0, 0.0], P), "CT")
    count = 0
    last = 0
    for i, (t, r, a) in enumerate(c.rows[1:], 1):
        dt = t - t0
        t0 = t
        pred = _predict(state, "CT", dt, _dynamics(dt), False)
        state, _ = _correct(pred, np.array([r, a]), R, False, nis_limit=-2 * math.log(0.001))
        if state is pred:
            count += 1
        else:
            last = i
    return state[0][:4], count, 50 - last


def single(job):
    b, m, p, s = job
    src = bounded_cases if b else noise_cases
    c = src.make(m, p, s)
    base = replay(c, SIGMAS[0])
    known = replay(c, SIGMAS[p]) if p else base
    return base, known


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/noise"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for b, part in enumerate(["shape", "bounded"]):
            path = args.source / ("bounded_grid.npz" if b else "grid.npz")
            with np.load(path, allow_pickle=False) as z:
                k = z["names"].tolist().index("Gated CT")
                ref = z["estimates"][:, :6, :, k]
                truth = z["truth"]
            for p, sd in enumerate(SIGMAS):
                jobs = [(b, m, p, s) for m in range(16) for s in range(16)]
                res = list(pool.map(single, jobs, chunksize=8))
                for i, assumed in enumerate([SIGMAS[0], sd]):
                    x, count, tail = zip(*(item[i] for item in res))
                    if i == 0:
                        np.testing.assert_allclose(
                            x, ref[:, p].reshape(-1, 4), atol=1.0e-7, rtol=1.0e-9
                        )
                    diff = np.array(x) - truth[:, p].reshape(-1, 4)
                    dist = np.linalg.norm(diff[:, :2], axis=1)
                    rows.append(
                        dict(
                            pool=part,
                            p=p,
                            setting=["nominal", "known"][i],
                            sd_m=assumed[0],
                            sd_rad=assumed[1],
                            n=len(jobs),
                            rmse_m=np.sqrt(np.mean(dist**2)),
                            median_m=np.median(dist),
                            p95_m=np.percentile(dist, 95),
                            max_m=max(dist),
                            rejects=sum(count),
                            opportunities=50 * len(jobs),
                            no_update_final_second=int((np.array(tail) >= 10).sum()),
                        )
                    )
    Path("out").mkdir(exist_ok=True)
    write_csv(Path("out/gate.csv"), rows)


if __name__ == "__main__":
    main()
