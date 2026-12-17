"""Recompute endpoint and extrapolation results offline from signed-in CLI receipts and PC outputs."""

from collections import defaultdict
from pathlib import Path
import argparse, csv, json
import numpy as np
from run import label, planned, validate
from astra import parse, prompt, MODEL
from scenarios import compact, digest
import bounded_cases as b
import variants as v

R = Path("results")


def write(name, rows):
    with (R / name).open("w", newline="", encoding="utf-8") as out:
        if not rows:
            return
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def existing():
    byid = {b.make(*k).id: b.make(*k) for k in b.panel()}
    out = {}
    for line in (R / "noise/bounded.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["mode"] != "direct":
            continue
        k = r["case"]
        c = byid[k]
        assert k not in out and r["model"] == MODEL and r["effort"] == "medium"
        assert r["input_sha256"] == digest(c.blind()) and r["prompt_sha256"] == digest(
            prompt(c.blind(), "direct")
        )
        assert set(r["kinds"]) <= {"reasoning", "agent_message"}
        out[k] = r
    assert set(out) == set(byid)
    return byid, out


def inventory():
    cases, rec = existing()
    jobs = [
        z
        for g in ("effort", "repeat", "ablation", "history", "forecast")
        for z in planned(g)
    ]
    manifest = []
    for c, m, e in jobs:
        assert c.id not in cases
        cases[c.id] = c
        ok = validate(c, m, e)
        if ok:
            rec[c.id] = json.loads(label(c, m).read_text())
        manifest.append(
            dict(
                id=c.id,
                mode=m,
                effort=e,
                complete=int(ok),
                input_sha256=digest(c.blind()),
                prompt_sha256=digest(prompt(c.blind(), m)),
            )
        )
    assert len(jobs) == 432
    write("manifest.csv", manifest)
    return cases, rec, dict(complete=len(rec) - 32, planned=len(jobs))


def groups(case):
    key = case.id
    m = int(key[1:3])
    p = 17 if key.startswith("A") else int(key[4:6])
    profile = "mixed" if p else "nominal"
    return m, profile


def build(partial=False):
    cases, recs, counts = inventory()
    if not partial and counts["complete"] != counts["planned"]:
        raise ValueError(
            f"Missing records {counts}. For offline partial assessment pass --partial."
        )
    # keyed by case, method and horizon; values are an error and the state, never truth
    values = {}
    measurements = []

    def store(k, method, h, state, source=None):
        idx = k, method, h
        assert idx not in values
        m, profile = groups(cases[k])
        xy = np.asarray(state, dtype=float)
        assert xy.shape == ((2,) if h else (4,)) and np.isfinite(xy).all()
        ref = v.future(m)[v.HORIZONS.index(h)] if h else np.asarray(cases[k].truth[-1])
        err = xy - ref
        pos = float(np.linalg.norm(err[:2]))
        vel = None if h else float(np.linalg.norm(err[2:]))
        row = dict(
            id=k,
            profile=profile,
            method=method,
            horizon=h,
            x=xy[0],
            y=xy[1],
            vx=xy[2] if not h else None,
            vy=xy[3] if not h else None,
            pos_error_m=pos,
            vel_error_mps=vel,
            wall_s=source["wall_s"] if source else None,
            output_tokens=source["usage"]["output_tokens"] if source else None,
        )
        values[idx] = row
        measurements.append(row)
        return row

    for k, r in recs.items():
        state = np.asarray(parse(json.loads(r["answer"]), r["mode"]))
        if k.startswith("F"):
            for i, h in enumerate(v.HORIZONS):
                store(k, "Astra Forecast", h, state[i * 2 : i * 2 + 2], r)
        else:
            store(k, "Astra Direct", 0, state, r)
            if k.startswith("B") and len(k) == 9:
                assert k.endswith("-00")
                f = "F" + k[1:6]
                assert cases[f].blind() == cases[k].blind()
                for h in v.HORIZONS:
                    store(f, "Astra Direct + CV", h, state[:2] + h * state[2:], r)
    with (R / "pc.csv").open() as stream:
        for r in csv.DictReader(stream):
            h = int(r["horizon"])
            state = [float(r[t]) for t in (("x", "y") if h else ("x", "y", "vx", "vy"))]
            row = store(r["id"], r["method"], h, state)
            for name in ("pos_error_m", "vel_error_mps"):
                if row[name] is not None and abs(row[name] - float(r[name])) > 2.0e-5:
                    raise ValueError((r["id"], r["method"], name))
    # The original hybrid uses fixed, previously saved weights. No new hybrid call is counted.
    for r in csv.DictReader((R / "noise/endpoints.csv").open()):
        if r["pool"] == "bounded" and r["method"] == "Astra Hybrid":
            store(
                r["case"],
                "Astra Hybrid",
                0,
                [float(r[i]) for i in ("x", "y", "vx", "vy")],
            )
    write("observations.csv", measurements)
    # Explicit inclusion prevents pooling different durations, noise profiles, model calls and predictions.
    agg = defaultdict(lambda: defaultdict(dict))

    def add(study, condition, method, r):
        for prof in ([r["profile"]] if study == "ablation" else [r["profile"], "all"]):
            key = (r["id"][1:3], r["profile"])
            target = agg[study, str(condition), prof][method]
            assert key not in target
            target[key] = r

    for (k, name, h), r in values.items():
        if k.startswith("A"):
            add("ablation", k[4:], name, r)
        elif k.startswith("F"):
            add("forecast", h, name, r)
        elif k.startswith("H"):
            add("history", int(k[-2:]), name, r)
        elif len(k) == 9:
            if name != "Astra Hybrid":
                add("history", 5, name, r)
                if r["profile"] == "mixed":
                    add("ablation", "full", name, r)
            if name == "Astra Direct":
                add("repeat", 1, name, r)
            else:
                for i in range(1, 6):
                    add("repeat", i, name, r)
        else:
            suffix = k.split("-")[-1]
            if suffix.startswith("r"):
                add("repeat", int(suffix[1:]), name, r)
                if suffix == "r5":
                    add("effort", "medium", name, r)
            else:
                add("effort", suffix, name, r)
    rows = []

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))

    def median(x):
        return float(np.median(x)) if x[0] is not None else None

    for (study, condition, prof), table in sorted(agg.items()):
        n = 32 if prof == "all" else 16
        good = {name: x for name, x in table.items() if len(x) == n}
        if study == "repeat" and "Astra Direct" not in good:
            continue
        if not good:
            continue
        keys = sorted(next(iter(good.values())))
        assert all(sorted(x) == keys for x in good.values())
        errs = {
            name: np.array([x[k]["pos_error_m"] for k in keys])
            for name, x in good.items()
        }
        best = np.min(list(errs.values()), axis=0)
        for method, sub in good.items():
            get = lambda key: [sub[k][key] for k in keys]
            e = errs[method]
            ve = get("vel_error_mps")
            rows.append(
                dict(
                    study=study,
                    condition=condition,
                    profile=prof,
                    method=method,
                    n=n,
                    position=rms(e),
                    velocity=rms(ve) if ve[0] is not None else None,
                    p95=float(np.percentile(e, 95)),
                    seconds=median(get("wall_s")),
                    tokens=median(get("output_tokens")),
                    wins=int(np.sum(e <= best + 1e-8)) if len(good) > 1 else None,
                )
            )
    dispersions = []
    for m, p, s in b.panel():
        k = b.make(m, p, s).id
        u = [
            values.get((label, "Astra Direct", 0))
            for label in [k] + [f"{k}-r{i}" for i in range(2, 6)]
        ]
        if None in u:
            continue
        a = np.array([[item["x"], item["y"]] for item in u])
        dispersions.append(
            dict(
                id=k,
                profile=u[0]["profile"],
                spread=rms(np.linalg.norm(a - a.mean(axis=0), axis=1)),
                max_pair=float(
                    np.linalg.norm(a[:, None, :] - a[None, :, :], axis=2).max()
                ),
                mean_error=float(np.mean([r["pos_error_m"] for r in u])),
            )
        )
    if dispersions:
        write("dispersion.csv", dispersions)
    else:
        (R / "dispersion.csv").write_text("id,profile,spread,max_pair,mean_error\n")
    write("summary.csv", rows)
    payload = dict(rows=rows, dispersion=dispersions, counts=counts)
    from windows import details

    metrics = details(measurements)
    write("window_diagnostics.csv", metrics)
    payload["windows"] = metrics
    from sensitivity import matched

    payload["matched"] = [
        r for r in matched(measurements, verbose=False) if r["method"] == "Astra Direct"
    ]
    from pathview import make

    payload["pathData"] = make(cases, measurements)
    txt = compact(payload)
    (R / "data.json").write_text(txt, encoding="utf8")
    if Path("explorer.html").is_file():
        src = Path("explorer.html").read_text(encoding="utf8")
        assert src.count("__DATA__") == 1
        (R / "Astra-Radar-Results.html").write_text(
            src.replace("__DATA__", txt), encoding="utf8"
        )
    print(
        "Astra coverage:",
        counts,
        "metrics:",
        len(rows),
        "measurements:",
        len(measurements),
    )
    return payload


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--partial", action="store_true")
    build(a.parse_args().partial)
