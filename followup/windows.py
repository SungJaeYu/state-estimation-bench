"""Endpoint diagnostics for the four histories and three forecast horizons."""

from collections import defaultdict
from math import sqrt, fsum
from statistics import median
import numpy as np


def details(rows):
    # This compares methods only on complete, identically ordered inputs.
    groups = defaultdict(dict)
    for r in rows:
        k, meth = r["id"], r["method"]
        if k.startswith("H"):
            study, seconds = "history", int(k[-2:])
        elif k.startswith("B") and len(k) == 9 and meth != "Astra Hybrid":
            study, seconds = "history", 5
        elif k.startswith("F"):
            study, seconds = "forecast", int(r["horizon"])
        else:
            continue
        for pr in ("all", r["profile"]):
            index = (int(k[1:3]), r["profile"])
            section = groups[study, seconds, pr, meth]
            assert index not in section
            section[index] = float(r["pos_error_m"])
    out = []
    for (study, seconds, pr, meth), block in sorted(groups.items()):
        n = 32 if pr == "all" else 16
        if len(block) != n:
            continue
        worst = max(sorted(block), key=block.get)
        sid = f"{worst[0]:02d}"
        err = list(block.values())
        same_path_excluded = [e for (m, _), e in block.items() if m != worst[0]]
        rms = lambda x: sqrt(fsum(e**2 for e in x) / len(x))
        sq = fsum(e**2 for e in err)
        out.append(
            dict(
                study=study,
                seconds=seconds,
                profile=pr,
                method=meth,
                n=n,
                rmse_m=rms(err),
                median_m=median(err),
                p95_m=float(np.percentile(err, 95)),
                max_m=max(err),
                worst_path=sid,
                worst_condition=worst[1],
                max_share_of_squared_error_pct=(
                    100 * max(err) ** 2 / sq if sq else 0.0
                ),
                rmse_excluding_worst_path_m=rms(same_path_excluded),
            )
        )
    return out
