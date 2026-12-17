"""Predefined matched comparisons. Scores outputs never overwrite the input/response archive."""

from collections import defaultdict
import csv, json
import numpy as np
from pathlib import Path
import score
import variants

PROFILES = ["nominal", "mixed", "all"]


def panels():
    obs = list(csv.DictReader((score.R / "observations.csv").open()))
    out = defaultdict(dict)
    for r in obs:
        k = r["id"]
        name = r["method"]
        i = (int(k[1:3]), r["profile"])
        if k.startswith("A"):
            out["ablation", k[4:], name][i] = r
        if k.startswith("H"):
            out["history", str(int(k[-2:])), name][i] = r
        if k.startswith("F"):
            out["forecast", r["horizon"], name][i] = r
        if k.startswith("B"):
            if len(k) == 9:
                out["history", "5", name][i] = r
                out["repeat", "1", name][i] = r
                if i[1] == "mixed":
                    out["ablation", "full", name][i] = r
            elif k.endswith(("r2", "r3", "r4", "r5")):
                out["repeat", k[-1], name][i] = r
                if k.endswith("r5"):
                    out["effort", "medium", name][i] = r
            else:
                out["effort", k.split("-")[-1], name][i] = r
    return out


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def time_report(p):
    timing = []
    for setting in ("low", "medium", "high", "xhigh"):
        group = p["effort", setting, "Astra Direct"]
        if len(group) != 32:
            continue
        for prof in PROFILES:
            rows = [r for i, r in group.items() if prof == "all" or i[1] == prof]
            elapsed = np.array([float(r["wall_s"]) for r in rows])
            toks = [float(r["output_tokens"]) for r in rows]
            pe = np.array([float(r["pos_error_m"]) for r in rows])
            ve = np.array([float(r["vel_error_mps"]) for r in rows])
            timing.append(
                dict(
                    profile=prof,
                    effort=setting,
                    n=len(rows),
                    position_rmse_m=rms(pe),
                    velocity_rmse_mps=rms(ve),
                    position_median_m=np.median(pe),
                    position_p95_m=np.percentile(pe, 95),
                    position_max_m=pe.max(),
                    worst_path=rows[pe.argmax()]["id"][:9],
                    cli_median_s=np.median(elapsed),
                    cli_p95_s=np.percentile(elapsed, 95),
                    cli_max_s=elapsed.max(),
                    longest=rows[elapsed.argmax()]["id"][:9],
                    median_output_tokens=np.median(toks),
                    output_tokens=int(sum(toks)),
                )
            )
    if timing:
        score.write("timing.csv", timing)
    return timing


def paired_forecast(p):
    # Fixed input, paired paths. Same draws are used for each forecast time.
    rng = np.random.default_rng(83571)
    w = rng.multinomial(16, [1 / 16] * 16, size=20000).astype(float) / 16
    comp = []
    for h in variants.HORIZONS:
        direct = p["forecast", str(h), "Astra Forecast"]
        if len(direct) != 32:
            continue
        for prof in PROFILES:
            for other in (
                "Astra Direct + CV",
                "Transformer + CV",
                "UKF + CV",
                "CT-EKF + CT",
            ):
                ref = p["forecast", str(h), other]
                assert sorted(ref) == sorted(direct)
                idx = [i for i in sorted(ref) if prof == "all" or i[1] == prof]
                d, x = [
                    np.array([float(m[i]["pos_error_m"]) for i in idx])
                    for m in [direct, ref]
                ]
                boot = lambda z: np.sqrt(w @ (z.reshape(16, -1) ** 2).mean(1))
                lo, hi = np.percentile(boot(d) - boot(x), [2.5, 97.5])
                comp.append(
                    dict(
                        profile=prof,
                        horizon=h,
                        reference=other,
                        n=len(idx),
                        forecast_rmse_m=rms(d),
                        reference_rmse_m=rms(x),
                        direct_minus_reference_m=rms(d) - rms(x),
                        forecast_closer=(d < x).sum(),
                        paired_p025_m=lo,
                        paired_p975_m=hi,
                    )
                )
    if comp:
        score.write("forecast_comparisons.csv", comp)
    return comp


def ablation_repeat(p):
    # One modified response for each input compared to alternative unmodified runs.
    output = []
    for comp in variants.COMPONENTS:
        rm = p["ablation", comp, "Astra Direct"]
        if len(rm) != 16:
            continue
        keys = sorted(rm)
        base = [p["repeat", str(k), "Astra Direct"] for k in range(1, 6)]
        if any(len(b) != 32 for b in base):
            continue
        for metric in ("pos_error_m", "vel_error_mps"):
            get = lambda data: np.array([float(data[key][metric]) for key in keys])
            modified = get(rm)
            scores = np.array([rms(get(v)) for v in base])
            output.append(
                dict(
                    removed=comp,
                    metric=metric,
                    n=16,
                    modified_rmse=rms(modified),
                    delta_vs_first=rms(modified) - scores[0],
                    min_delta=rms(modified) - scores.max(),
                    max_delta=rms(modified) - scores.min(),
                    below_original_rounds=int((scores > rms(modified)).sum()),
                )
            )
    if output:
        score.write("ablation_baselines.csv", output)
    return output


def paired_efforts(p):
    """Quantify sensitivity to the 16 paths, conditional on one answer at each level."""
    from itertools import combinations

    rng = np.random.default_rng(912064)
    w = rng.multinomial(16, [1 / 16] * 16, size=50000).astype(float) / 16
    output = []
    for prof in PROFILES:
        for a, b in combinations(("low", "medium", "high", "xhigh"), 2):
            ra, rb = [p["effort", k, "Astra Direct"] for k in (a, b)]
            if len(ra) != 32 or len(rb) != 32:
                continue
            keys = [i for i in sorted(ra) if prof == "all" or i[1] == prof]
            for metric in ["pos_error_m", "vel_error_mps"]:
                u, v = [np.array([float(r[i][metric]) for i in keys]) for r in (ra, rb)]
                calc = lambda e: np.sqrt(w @ (e.reshape(16, -1) ** 2).mean(1))
                delta = rms(v) - rms(u)
                lo, hi = np.percentile(calc(v) - calc(u), [2.5, 97.5])
                output.append(
                    dict(
                        profile=prof,
                        metric=metric,
                        baseline=a,
                        compared=b,
                        n=len(keys),
                        delta=delta,
                        p025=lo,
                        p975=hi,
                        improved=int((v < u).sum()),
                        tied=int((v == u).sum()),
                    )
                )
    if output:
        score.write("effort_comparisons.csv", output)
    return output


def leave_path_out(p):
    settings = ("low", "medium", "high", "xhigh")
    sets = {k: p["effort", k, "Astra Direct"] for k in settings}
    if any(len(z) != 32 for z in sets.values()):
        return []
    rows = []
    for m in range(16):
        reduced = {
            k: [r for (i, pr), r in z.items() if i != m] for k, z in sets.items()
        }
        for field in ("pos_error_m", "vel_error_mps"):
            scores = {
                k: rms([float(r[field]) for r in ss]) for k, ss in reduced.items()
            }
            rows.append(
                dict(
                    omitted_path=m,
                    metric=field,
                    best=min(scores, key=scores.get),
                    **scores
                )
            )
    score.write("leave_path_out.csv", rows)
    return rows


if __name__ == "__main__":
    p = panels()
    print(
        "Timing rows",
        len(time_report(p)),
        "forecast pairs",
        len(paired_forecast(p)),
        "ablation baselines",
        len(ablation_repeat(p)),
    )
    print(
        "Matched effort comparisons",
        len(paired_efforts(p)),
        "Leave-one-path-out",
        len(leave_path_out(p)),
    )
