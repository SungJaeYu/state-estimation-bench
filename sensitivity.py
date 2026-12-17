"""Additional noise realizations for CPU/learned methods only, never pooled with Astra."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from evaluate import estimates, write_csv, stats, GROUPS
from learned import load_models
from scenarios import cases


def run(trial):
    models = load_models("models.npz")
    return [dict(truth=c.truth, estimates=estimates(c, models=models)) for c in cases(trial)]


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        trials = list(pool.map(run, range(1, 11)))
    rows = []
    for group, (a, b) in GROUPS.items():
        for j, batch in enumerate(trials, 1):
            rows.extend(dict(group=group, trial=j, **r) for r in stats(batch[a:b]))
        pooled = [c for batch in trials for c in batch[a:b]]
        rows.extend(dict(group=group, trial="pooled", **r) for r in stats(pooled))
    Path("out").mkdir(exist_ok=True)
    write_csv(Path("out/noise.csv"), rows)
