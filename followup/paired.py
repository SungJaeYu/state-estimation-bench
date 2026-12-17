"""Fixed-response sensitivity to trajectory composition, not a replacement for model replication."""

from collections import defaultdict
from pathlib import Path
import csv
import numpy as np
from score import write
from variants import COMPONENTS


def run():
    data = defaultdict(dict)
    with open("results/observations.csv") as f:
        for r in csv.DictReader(f):
            key = r["id"]
            m = int(key[1:3])
            method = r["method"]
            profile = r["profile"]
            fields = (float(r["pos_error_m"]), float(r["vel_error_mps"] or "nan"))
            if key.startswith("A"):
                data["ablation", key[4:], method, profile][m] = fields
            elif key.startswith("H"):
                data["history", str(int(key[-2:])), method, profile][m] = fields
            elif key.startswith("B") and len(key) == 9:
                if profile == "mixed":
                    data["ablation", "full", method, profile][m] = fields
                data["history", "5", method, profile][m] = fields
    rng = np.random.default_rng(1527)
    W = rng.multinomial(16, [1 / 16] * 16, size=20000).astype(float) / 16
    rows = []
    for (study, cond, method, pr), z in sorted(data.items()):
        base = "full" if study == "ablation" else "5"
        if cond == base or len(z) != 16:
            continue
        ref = data[study, base, method, pr]
        if sorted(z) != sorted(ref):
            continue
        for ix, metric in enumerate(["position", "velocity"]):
            a, b = [np.array([arr[i][ix] for i in range(16)]) for arr in (ref, z)]
            old = np.sqrt((a**2).mean())
            new = np.sqrt((b**2).mean())
            delta = np.sqrt(W @ (b**2)) - np.sqrt(W @ (a**2))
            q0, q1 = np.percentile(delta, [2.5, 97.5])
            rows.append(
                dict(
                    study=study,
                    profile=pr,
                    condition=cond,
                    reference=base,
                    method=method,
                    metric=metric,
                    reference_rmse=old,
                    changed_rmse=new,
                    delta=new - old,
                    p025=q0,
                    p975=q1,
                    improved=int((b < a).sum()),
                    n=16,
                )
            )
    write("paired_effects.csv", rows)
    print(len(rows), "paired comparisons")


if __name__ == "__main__":
    run()
