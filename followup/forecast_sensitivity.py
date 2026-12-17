"""Sensitivity to which of the five existing Medium state estimates is extrapolated."""

import csv
import numpy as np
from score import R, write
from variants import HORIZONS, future


def run():
    with (R / "observations.csv").open() as f:
        table = {
            (r["id"], r["method"], int(r["horizon"])): r for r in csv.DictReader(f)
        }
    out = []
    for h in HORIZONS:
        for profile, pids in [("nominal", [0]), ("mixed", [17]), ("all", [0, 17])]:
            pairs = [(m, p) for m in range(16) for p in pids]
            ref = lambda m, p: "F%02d-%02d" % (m, p)
            direct = [table[ref(m, p), "Astra Forecast", h] for m, p in pairs]
            x = np.array([float(r["pos_error_m"]) for r in direct])
            truth = np.stack([future(m)[HORIZONS.index(h)] for m, p in pairs])
            rms = lambda a: np.sqrt(np.mean(a * a))
            for rd in range(1, 6):
                suffix = "" if rd == 1 else "-r" + str(rd)
                states = [
                    table["B%02d-%02d-00" % (m, p) + suffix, "Astra Direct", 0]
                    for m, p in pairs
                ]
                u = np.array(
                    [[float(r[t]) for t in ("x", "y", "vx", "vy")] for r in states]
                )
                y = np.linalg.norm(u[:, :2] + h * u[:, 2:] - truth, axis=1)
                if rd == 1:
                    np.testing.assert_allclose(
                        y,
                        [
                            float(
                                table[ref(m, p), "Astra Direct + CV", h]["pos_error_m"]
                            )
                            for m, p in pairs
                        ],
                        atol=1.0e-7,
                        rtol=0,
                    )
                out.append(
                    dict(
                        profile=profile,
                        horizon_s=h,
                        n=len(x),
                        cv_round=rd,
                        direct_rmse_m=rms(x),
                        cv_rmse_m=rms(y),
                        direct_minus_cv_m=rms(x) - rms(y),
                        direct_closer=int(np.sum(x < y)),
                        ties=int(np.sum(x == y)),
                    )
                )
    assert len(out) == 45
    write("forecast_sensitivity.csv", out)
    # Exploratory robustness check. Leave out both noise conditions for each path.
    methods = sorted({m for (q, m, h) in table if q.startswith("F")})
    assert len(methods) == 20
    omit = []
    for h in HORIZONS:
        errors = {
            name: np.array(
                [
                    [float(table[ref(m, p), name, h]["pos_error_m"]) for p in (0, 17)]
                    for m in range(16)
                ]
            )
            for name in methods
        }
        for i in range(16):
            scores = {k: rms(np.delete(v, i, axis=0)) for k, v in errors.items()}
            order = sorted(scores, key=scores.get)
            omit.append(
                dict(
                    horizon_s=h,
                    omitted_path=i,
                    n=30,
                    best=order[0],
                    forecast_rank=order.index("Astra Forecast") + 1,
                    cv_rank=order.index("Astra Direct + CV") + 1,
                    forecast_rmse_m=scores["Astra Forecast"],
                    cv_rmse_m=scores["Astra Direct + CV"],
                    transformer_cv_rmse_m=scores["Transformer + CV"],
                )
            )
    assert len(omit) == 48
    write("forecast_leave_path_out.csv", omit)
    return out


if __name__ == "__main__":
    for r in run():
        if r["profile"] == "all":
            print(
                "Horizon",
                r["horizon_s"],
                "round",
                r["cv_round"],
                "direct %.2f CV %.2f" % (r["direct_rmse_m"], r["cv_rmse_m"]),
            )
