"""Compact plot coordinates. All original precision values and expected errors remain in CSV."""

from collections import defaultdict
from math import sin, cos, hypot
import numpy as np
import bounded_cases as b
import variants


def make(cases, rows):
    basic = {}
    name = {}
    endpoints = defaultdict(dict)

    def point(x, y):
        return [round(float(x), 4), round(float(y), 4)]

    for k, c in cases.items():
        if k[0] == "B" and len(k) > 9 or k[0] == "F":
            continue
        basic[k] = dict(
            truth=[point(x, y) for x, y, *_ in c.truth],
            obs=[
                point(r * sin(a), r * cos(a)) if r is not None else None
                for t, r, a in c.rows
            ],
            begin=c.rows[0][0],
        )
    for r in rows:
        method = r["method"]
        if method not in name:
            name[method] = len(name)
        k = r["id"] + ("/" + str(r["horizon"]) if r["horizon"] else "")
        endpoints[k][name[method]] = point(r["x"], r["y"]) + [
            round(r["pos_error_m"], 5)
        ]
    extrap = []
    for m in range(16):
        x = b.state(m, 0, np.arange(51, 101) * 0.1)
        np.testing.assert_allclose(
            x[[9, 29, 49], :2], variants.future(m), atol=1.0e-8, rtol=0
        )
        extrap.append([point(*pair[:2]) for pair in x])
    return dict(
        labels=b.PATHS, paths=basic, future=extrap, method=name, values=endpoints
    )
