"""Rebuild the second experiment from archived CPU estimates and CLI receipts offline."""

import argparse
from pathlib import Path
import json
import numpy as np

import bounded_cases
import noise_cases
from astra import MODEL
from evaluate import BANK, errors, pair, stats, write_csv
from scenarios import compact, digest

BUNDLES = {"shape": (noise_cases, "grid.npz"), "bounded": (bounded_cases, "bounded_grid.npz")}


def load_records(path):
    if path.is_dir():
        return [json.loads(f.read_text()) for f in sorted(path.glob("*.json"))]
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def match(src, archive, records):
    keys = list(src.panel())
    batch = [src.make(*key) for key in keys]
    answers = pair(records, batch)
    if any(r["effort"] != "medium" or r["model"] != MODEL for r in records):
        raise ValueError("Wrong model or effort")
    with np.load(archive, allow_pickle=False) as z:
        methods = z["names"].tolist()
        x, y = z["estimates"], z["truth"]
        hashes = z["input_hashes"]
    if x.shape != (16, 18, 16, 16, 4) or y.shape != (16, 18, 16, 4) or len(set(methods)) != 16:
        raise ValueError("Unexpected grid shape")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite grid")
    # The two axes after m and p are the realization and CPU method.
    grid = np.sqrt(
        np.square(x - y[..., None, :]).reshape(16, 18, 16, 16, 2, 2).sum(-1).mean(axis=2)
    )
    out = []
    for key, c in zip(keys, batch):
        if digest(c.blind()) != hashes[key] or not np.allclose(
            c.truth[-1], y[key], atol=1.0e-8, rtol=0
        ):
            raise ValueError("Mismatched observation or target " + c.id)
        est = dict(zip(methods, x[key].tolist()))
        a = answers[c.id]
        est["Astra Direct"] = a["direct"]
        est["Astra Hybrid"] = (
            np.asarray(a["weight"]) @ np.array([est[k] for k in BANK])
        ).tolist()
        out.append(
            dict(
                id=c.id,
                m=key[0],
                p=key[1],
                rows=c.rows,
                truth=c.truth,
                estimates=est,
                weights=a["weight"],
            )
        )
    return out, grid, methods + ["Astra Direct", "Astra Hybrid"]


def matched_delta(pool, data, methods):
    """Effect of each corruption relative to the exact same tracks at nominal noise."""
    baseline = {d["m"]: errors(d) for d in data if d["p"] == 0}
    for p in sorted({d["p"] for d in data}):
        subset = [d for d in data if d["p"] == p]
        orig = np.array([[baseline[d["m"]][k] for k in methods] for d in subset])
        here = np.array([list(errors(d).values()) for d in subset])
        before = np.sqrt(np.mean(orig**2, axis=0))
        after = np.sqrt(np.mean(here**2, axis=0))
        for j, name in enumerate(methods):
            yield dict(
                pool=pool,
                p=p,
                method=name,
                n=len(subset),
                pos_reference_m=before[j, 0],
                pos_rmse_m=after[j, 0],
                change_m=after[j, 0] - before[j, 0],
                vel_reference_mps=before[j, 1],
                vel_rmse_mps=after[j, 1],
                change_mps=after[j, 1] - before[j, 1],
                pos_worse=int((here[:, j, 0] > orig[:, j, 0]).sum()),
            )


def panel_summary(pool, data):
    for group, subset in [
        ("all", data),
        ("nominal", [c for c in data if c["p"] == 0]),
        ("mixed", [c for c in data if c["p"] == 17]),
        ("common", [c for c in data if c["p"] in (0, 17)]),
    ]:
        ranking = sorted(stats(subset), key=lambda row: row["pos_rmse_m"])
        for i, stat in enumerate(ranking):
            yield dict(pool=pool, group=group, rank=i + 1, **stat)


def cli_stats(pool, records):
    for mode in ["direct", "weight"]:
        rows = [r for r in records if r["mode"] == mode]
        t = [r["wall_s"] for r in rows]
        yield dict(
            pool=pool,
            mode=mode,
            n=len(rows),
            median_s=np.median(t),
            p95_s=np.percentile(t, 95),
            max_s=max(t),
            input_tokens=sum(r["usage"]["input_tokens"] for r in rows),
            output_tokens=sum(r["usage"]["output_tokens"] for r in rows),
        )


def endpoints(pool, data):
    for c in data:
        err = errors(c)
        for method, state in c["estimates"].items():
            yield dict(
                pool=pool,
                case=c["id"],
                m=c["m"],
                p=c["p"],
                method=method,
                x=state[0],
                y=state[1],
                vx=state[2],
                vy=state[3],
                pos_error_m=err[method][0],
                vel_error_mps=err[method][1],
            )


def leave_one_out(pool, data):
    """Paired sensitivity to deleting each path with all its observations."""
    for omitted in range(16):
        keep = [c for c in data if c["m"] != omitted]
        scores = sorted(stats(keep), key=lambda r: r["pos_rmse_m"])
        for i, row in enumerate(scores, 1):
            yield dict(
                pool=pool,
                omitted_m=omitted,
                method=row["method"],
                rank=i,
                n=len(keep),
                pos_rmse_m=row["pos_rmse_m"],
            )


def build(source, output, live=False):
    output.mkdir(parents=True, exist_ok=True)
    files = {k: [] for k in ("summary", "changes", "cli", "endpoints", "windows")}
    pools = {}
    for name, (src, filename) in BUNDLES.items():
        log = source / (name + ".jsonl")
        if live:
            log = Path("runs/noise" if name == "shape" else "runs/bounded_live")
        records = load_records(log)
        data, grid, methods = match(src, source / filename, records)
        files["summary"].extend(panel_summary(name, data))
        files.setdefault("leave_one_out", []).extend(leave_one_out(name, data))
        files["changes"].extend(matched_delta(name, data, methods))
        files["cli"].extend(cli_stats(name, records))
        files["endpoints"].extend(endpoints(name, data))
        for c in data:
            x, y, vx, vy = c["truth"][-1]
            files["windows"].append(
                dict(
                    pool=name,
                    case=c["id"],
                    m=c["m"],
                    p=c["p"],
                    path=src.PATHS[c["m"]],
                    profile=src.PROFILES[c["p"]],
                    x=x,
                    y=y,
                    vx=vx,
                    vy=vy,
                    valid=sum(row[1] is not None for row in c["rows"]),
                    cv=c["weights"][0],
                    ca=c["weights"][1],
                    ct=c["weights"][2],
                )
            )
        pools[name] = dict(
            paths=src.PATHS,
            profiles=src.PROFILES,
            methods=methods,
            grid=grid.tolist(),
            cases=[{**c, "estimates": [c["estimates"][k] for k in methods]} for c in data],
        )
    for name, rows in files.items():
        write_csv(output / (name + ".csv"), rows)
    payload = dict(**pools["shape"], bounded=pools["bounded"])
    html = Path("noise_dashboard.html").read_text()
    assert html.count("__NOISE_DATA__") == 1
    (output / "index.html").write_text(
        html.replace("__NOISE_DATA__", compact(payload).replace("<", r"\u003c"))
    )
    for row in files["summary"]:
        if row["group"] == "all":
            print(
                row["pool"],
                row["rank"],
                row["method"],
                round(row["pos_rmse_m"], 2),
                round(row["vel_rmse_mps"], 2),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("results/noise"))
    p.add_argument("--output", type=Path, default=Path("out/noise"))
    p.add_argument(
        "--from-runs", action="store_true", help="Read previously completed logs from runs/"
    )
    args = p.parse_args()
    build(args.source, args.output, args.from_runs)
