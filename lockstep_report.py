"""Summarize current-time errors. Default execution is fully offline."""

import argparse
from pathlib import Path
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import tempfile
import numpy as np
from lockstep import (
    ROOT,
    NAME,
    cpu,
    panel,
    step,
    track,
    bounded_cases,
    noise_cases,
    compact,
    live_panel,
)

ARCHIVE = ROOT / "results/lockstep"
METRICS = [
    "updates",
    "position_rmse_m",
    "velocity_rmse_mps",
    "position_p95_m",
    "velocity_p95_mps",
    "position_median_m",
    "position_max_m",
]


def metrics(samples):
    e = np.asarray(samples)
    rms = np.sqrt(np.mean(e**2, axis=0))
    return [
        len(samples),
        *np.round(
            [*rms, *np.percentile(e, 95, axis=0), np.median(e[:, 0]), np.max(e[:, 0])],
            6,
        ),
    ]


def save(path, columns, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows(records)


def grid_one(key):
    c = bounded_cases.make(*key)
    samples = {}
    for i in range(1, len(c.rows)):
        values = cpu(c.rows[: i + 1], c.sr, c.sa, c.seed)
        for k, v in values.items():
            d = v - np.array(c.truth[i])
            samples.setdefault(k, []).append(
                [np.linalg.norm(d[:2]), np.linalg.norm(d[2:])]
            )
    return key, samples


def grid(dest, workers):
    # This independent CPU sweep always uses seed index zero.
    keys = [(m, p, 0) for p in range(18) for m in range(16)]
    groups = {}
    with ProcessPoolExecutor(workers) as pool:
        for n, ((m, p, s), samples) in enumerate(pool.map(grid_one, keys)):
            for k, errors in samples.items():
                groups.setdefault((p, k), []).extend(errors)
            if (n + 1) % 16 == 0:
                print(n + 1, "CPU tracks", flush=True)
    assert all(len(samples) == 800 for samples in groups.values())
    save(
        dest / "cpu_noise.csv",
        ["profile_id", "profile", "method", *METRICS],
        ([p, noise_cases.PROFILES[p], k, *metrics(v)] for (p, k), v in groups.items()),
    )


def read_case(c, directory):
    states = []
    for i, values, score, r in track(c, partial(step, directory=directory)):
        if i:
            if (
                set(r["kinds"]) - {"agent_message", "reasoning"}
                or "agent_message" not in r["kinds"]
            ):
                raise ValueError("unexpected activity")
            if not 0 < r["wall_s"] < float("inf"):
                raise ValueError("missing time")
            states.append((i, values, score, r))
    if len(states) != 50:
        raise ValueError("incomplete replay")
    return states


def load_archive(source, directory):
    seen = set()
    allowed = {(c.id, i) for c in panel() for i in range(1, 51)}
    with source.open() as f:
        for line in f:
            r = json.loads(line)
            key = r["case"], r["step"]
            if key not in allowed or key in seen:
                raise ValueError("unexpected or duplicate record")
            seen.add(key)
            file = directory / key[0] / f"{key[1]:02}.json"
            file.parent.mkdir(exist_ok=True)
            file.write_text(compact(r))
    if seen != allowed:
        raise ValueError("missing records")


def report(dest, directory, workers, export=False):
    by_method = {}
    by_path = []
    raw = []
    states = []
    timeline = []
    endpoints = {}
    cases = panel()
    with (ROOT / "results/noise/endpoints.csv").open() as f:
        for row in csv.DictReader(f):
            if row["pool"] == "bounded" and not row["method"].startswith("Astra"):
                endpoints[row["case"], row["method"]] = [
                    float(row[k]) for k in ("x", "y", "vx", "vy")
                ]
    with ProcessPoolExecutor(workers) as pool:
        for c, seq in zip(
            cases, pool.map(partial(read_case, directory=directory), cases), strict=True
        ):
            profile = noise_cases.PROFILES[int(c.id.split("-")[1])]
            per_path = {}
            for i, estimates, errors, r in seq:
                raw.append(r)
                t, rho, theta = c.rows[i]
                timeline.append(
                    [c.id, i, t, rho, theta, *np.round(c.truth[i], 8), r["wall_s"]]
                )
                subsets = [
                    "All",
                    profile,
                    "First second" if i <= 10 else "After first second",
                    "Detection" if rho is not None else "Missed",
                    "Final scan" if i == 50 else "Before final scan",
                ]
                if profile == "Mixed errors":
                    if 40 <= i <= 42:
                        subsets.append("Mixed burst")
                    if i >= 46:
                        subsets.append("Mixed final gap")
                for name, x in estimates.items():
                    err = errors[name]
                    if i == 50 and name != NAME:
                        np.testing.assert_allclose(
                            x, endpoints.pop((c.id, name)), atol=5.1e-7, rtol=0
                        )
                    states.append([c.id, i, name, *np.round(x, 8), *np.round(err, 8)])
                    per_path.setdefault(name, []).append(err)
                    for label in subsets:
                        by_method.setdefault(label, {}).setdefault(name, []).append(err)
            for name, pairs in per_path.items():
                by_path.append([c.id, profile, name, *metrics(pairs)])
    if endpoints or len(raw) != 1600 or len(states) != 27200:
        raise AssertionError("panel coverage")
    summary = []
    for group, meth in by_method.items():
        ranked = sorted(
            ((k, metrics(v)) for k, v in meth.items()), key=lambda row: row[1][1]
        )
        for rank, (k, v) in enumerate(ranked, 1):
            summary.append([group, rank, k, *v])
    save(dest / "summary.csv", ["subset", "position_rank", "method", *METRICS], summary)
    save(dest / "tracks.csv", ["case", "profile", "method", *METRICS], by_path)
    save(
        dest / "timeline.csv",
        [
            "case",
            "step",
            "time_s",
            "range_m",
            "bearing_rad",
            "truth_x",
            "truth_y",
            "truth_vx",
            "truth_vy",
            "wall_s",
        ],
        timeline,
    )
    save(
        dest / "states.csv",
        [
            "case",
            "step",
            "method",
            "x",
            "y",
            "vx",
            "vy",
            "position_error_m",
            "velocity_error_mps",
        ],
        states,
    )
    if export:
        (dest / "astra.jsonl").write_text("".join(compact(r) + "\n" for r in raw))
    cost = {
        k: sum(r["usage"][k] for r in raw)
        for k in (
            "input_tokens",
            "cached_input_tokens",
            "output_tokens",
            "reasoning_output_tokens",
        )
    }
    print("Verified 1,600 responses, 27,200 states and 512 reference endpoints.")
    print(
        "Accepted requests only",
        cost,
        "wall seconds p50/p95",
        np.percentile([r["wall_s"] for r in raw], [50, 95]),
    )
    for row in summary:
        if row[0] in ("All", "Nominal", "Mixed errors") and (
            row[1] == 1 or row[2] == NAME
        ):
            print(*row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=ROOT / "out/lockstep")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--grid", action="store_true", help="Run only the larger CPU sweep"
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Start up to 1,600 successful calls plus retries. Requires a signed-in CLI.",
    )
    args = p.parse_args()
    if not 1 <= args.workers <= 32:
        p.error("workers must be 1..32")
    if args.out.resolve() == ARCHIVE.resolve():
        p.error("choose a separate output folder")
    if args.grid:
        grid(args.out, args.workers)
    elif args.live:
        directory = args.out / "ticks"
        live_panel(directory, args.workers, panel())
        report(args.out, directory, args.workers, export=True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            load_archive(ARCHIVE / "astra.jsonl", Path(tmp))
            report(args.out, Path(tmp), args.workers)


if __name__ == "__main__":
    main()
