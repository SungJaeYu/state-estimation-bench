"""Offline scoring, with strict matching of model prompts and numerical observations."""

import argparse
import csv
import json
import math
from pathlib import Path
from dataclasses import asdict

import numpy as np

from astra import MODEL, TASKS, parse, prompt
from filters import run_filters, gated_ct
from scenarios import cases, compact, digest

BANK = ("CV-EKF", "CA-EKF", "CT-EKF")
GROUPS = {"all": (0, 32), "presets": (0, 20), "stress": (20, 32)}


def classical(case):
    traces = run_filters(case.rows, case.sr, case.sa, seed=case.seed)
    end = {key: trace[-1] for key, trace in traces.items()}
    end["Gated CT"] = gated_ct(case.rows, case.sr, case.sa)
    end["Equal blend"] = np.mean([end[k] for k in BANK], axis=0)
    return end


def check(rec, case, mode):
    request = prompt(case.blind(), mode)
    if (
        rec["model"] != MODEL
        or rec["mode"] != mode
        or rec["case"] != case.id
        or rec["input_sha256"] != digest(case.blind())
        or rec["prompt_sha256"] != digest(request)
        or "agent_message" not in rec["kinds"]
        or set(rec["kinds"]) - {"agent_message", "reasoning"}
    ):
        raise ValueError("Request mismatch or tool use: " + case.id)
    return parse(json.loads(rec["answer"]), mode)


def read_log(path):
    if path.is_dir():
        return [json.loads(p.read_text()) for p in sorted(path.glob("C*.json"))]
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def pair(log, batch):
    records = {(r["case"], r["mode"]): r for r in log}
    if (
        len(records) != len(log)
        or set(records) != {(c.id, m) for c in batch for m in TASKS}
        or len({(r["effort"], r["cli"]) for r in log}) != 1
    ):
        raise ValueError("Incomplete, duplicate or mixed run")
    return {c.id: {m: check(records[c.id, m], c, m) for m in TASKS} for c in batch}


def estimates(c, answers=None, models=None):
    end = classical(c)
    if models is not None:
        from learned import robust, predict

        end["Robust-LS"] = robust(c.rows)
        end.update(predict(models, c.rows))
    if answers:
        end["Astra Direct"] = answers["direct"]
        end["Astra Hybrid"] = np.array(answers["weight"]) @ np.stack([end[k] for k in BANK])
    result = {}
    for key, state in end.items():
        v = np.asarray(state, dtype=float)
        if v.shape != (4,) or not np.isfinite(v).all():
            raise ValueError((c.id, key))
        result[key] = v.tolist()
    return result


def errors(c):
    truth = c["truth"][-1]
    return {
        k: [math.dist(v[:2], truth[:2]), math.dist(v[2:], truth[2:])]
        for k, v in c["estimates"].items()
    }


def stats(data):
    err = [errors(c) for c in data]
    names = list(err[0])
    values = np.array([[r[k] for k in names] for r in err])
    for i, k in enumerate(names):
        pos, vel = values[:, i, :].T
        yield dict(
            method=k,
            n=len(pos),
            pos_rmse_m=math.sqrt(np.mean(pos**2)),
            vel_rmse_mps=math.sqrt(np.mean(vel**2)),
            pos_median_m=np.median(pos),
            pos_p95_m=np.percentile(pos, 95),
            pos_max_m=max(pos),
            vel_p95_mps=np.percentile(vel, 95),
            vel_max_mps=max(vel),
            pos_wins=int((pos == values[:, :, 0].min(1)).sum()),
        )


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow(
                {
                    k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def score(log=None, weights=None, output=Path("out")):
    batch = cases()
    answers = pair(log, batch) if log is not None else {}
    models = None
    if weights:
        from learned import load_models

        models = load_models(weights)
    data = [dict(**asdict(c), estimates=estimates(c, answers.get(c.id), models)) for c in batch]
    if log:
        for c in data:
            c["weights"] = answers[c["id"]]["weight"]
            c["seconds"] = next(
                r["wall_s"] for r in log if r["case"] == c["id"] and r["mode"] == "direct"
            )
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    for group, (a, b) in GROUPS.items():
        ranked = sorted(stats(data[a:b]), key=lambda r: r["pos_rmse_m"])
        rows.extend(dict(group=group, **r) for r in ranked)
        print(group, " | ".join(f"{r['method']} {r['pos_rmse_m']:.2f}" for r in ranked))
    excluded = [c for c in data if c["id"] not in {"C25", "C26"}]
    rows.extend(
        dict(group="without_burst", **r)
        for r in sorted(stats(excluded), key=lambda r: r["pos_rmse_m"])
    )
    write_csv(output / "summary.csv", rows)
    write_csv(
        output / "endpoints.csv",
        (
            dict(
                case=c["id"],
                seed=c["seed"],
                method=k,
                x=v[0],
                y=v[1],
                vx=v[2],
                vy=v[3],
                pos_error_m=e[k][0],
                vel_error_mps=e[k][1],
            )
            for c in data
            for e in [errors(c)]
            for k, v in c["estimates"].items()
        ),
    )
    write_csv(
        output / "cases.csv",
        (
            dict(
                case=c.id,
                label=c.label,
                seed=c.seed,
                truth_x=c.truth[-1][0],
                truth_y=c.truth[-1][1],
                truth_vx=c.truth[-1][2],
                truth_vy=c.truth[-1][3],
                input_sha256=digest(c.blind()),
            )
            for c in batch
        ),
    )
    if log:
        write_csv(
            output / "weights.csv",
            (
                dict(case=c.id, cv=ans["weight"][0], ca=ans["weight"][1], ct=ans["weight"][2])
                for c in batch
                for ans in [answers[c.id]]
            ),
        )
        timing = []
        for mode in TASKS:
            part = [r for r in log if r["mode"] == mode]
            seconds = [r["wall_s"] for r in part]
            timing.append(
                dict(
                    mode=mode,
                    valid=len(part),
                    median_s=np.median(seconds),
                    p95_s=np.percentile(seconds, 95),
                    max_s=max(seconds),
                    input_tokens=sum(r["usage"]["input_tokens"] for r in part),
                    output_tokens=sum(r["usage"]["output_tokens"] for r in part),
                )
            )
        write_csv(output / "cli.csv", timing)
    html = Path("dashboard.html").read_text()
    assert html.count("__BENCH_DATA__") == 1
    payload = compact(
        dict(cases=data, model=MODEL if log else "", effort=log[0]["effort"] if log else "")
    )
    (output / "index.html").write_text(
        html.replace("__BENCH_DATA__", payload.replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=Path("results/astra.jsonl"))
    p.add_argument("--weights", type=Path, default=Path("models.npz"))
    p.add_argument("--no-astra", action="store_true")
    p.add_argument("--no-learned", action="store_true")
    p.add_argument("--output", type=Path, default=Path("out"))
    args = p.parse_args()
    score(
        None if args.no_astra else read_log(args.records),
        None if args.no_learned else args.weights,
        args.output,
    )
