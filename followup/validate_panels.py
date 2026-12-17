"""Read-only verification of the history and forecast panels. Run after scoring and diagnostics."""

from collections import defaultdict
import argparse, csv, hashlib, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

args = argparse.ArgumentParser()
args.add_argument(
    "--partial",
    action="store_true",
    help="verify the last scored snapshot even if further responses exist",
)
args.add_argument("root", nargs="?", type=Path, default=Path.cwd())
a = args.parse_args()
sys.path.insert(0, str(a.root.resolve()))
import astra, bounded_cases as b, variants

R = a.root / "results"


def csvrows(f):
    with (R / (f + ".csv")).open() as s:
        return list(csv.DictReader(s))


def close(x, y):
    np.testing.assert_allclose(np.float64(x), np.float64(y), atol=5e-8, rtol=1e-11)


def digest(obj):
    txt = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(txt.encode()).hexdigest()


def rms(e):
    return np.sqrt(np.mean(e**2))


def xyz(r, h):
    return np.array(
        [float(r[k]) for k in (("x", "y") if h else ("x", "y", "vx", "vy"))]
    )


manifest = {r["id"]: r for r in csvrows("manifest")}
assert len(manifest) == 432
approved = {k for k, v in manifest.items() if int(v["complete"])}
assert a.partial or len(approved) == 432
old = {
    r["case"]: r
    for r in map(json.loads, (R / "noise/bounded.jsonl").read_text().splitlines())
    if r["mode"] == "direct"
}
assert len(old) == 32
pred = {}
hs = [1, 3, 5]
profiles = ["nominal", "mixed", "all"]
for m, p, _ in b.panel():
    c = b.make(m, p, 0)
    for t in [5, 1, 3, 10, None]:
        v = c if t in (None, 5) else variants.history(m, p, t)
        key = f"F{m:02}-{p:02}" if t is None else v.id
        mode = "forecast" if t is None else "direct"
        blind = v.blind()
        assert set(blind) == {"sigma_range_m", "sigma_azimuth_rad", "observations"}
        cmd = astra.prompt(blind, mode)
        assert json.loads(cmd.splitlines()[-1]) == blind
        obs = v.rows
        close([r[0] for r in obs], np.arange(50 - 10 * (t or 5), 51) / 10)
        n = min(len(c.rows), len(obs))
        assert obs[-n:] == c.rows[-n:] and all(
            (z is None) == (ang is None) for _, z, ang in obs
        )
        assert p == 0 or all(z is None for _, z, _ in obs[-5:])
        close(v.truth[-1], b.state(m, 0, np.array([5.0]))[0])
        if key not in old:
            assert (manifest[key]["input_sha256"], manifest[key]["prompt_sha256"]) == (
                digest(blind),
                digest(cmd),
            )
            if key not in approved:
                continue
        rec = (
            old[key]
            if key in old
            else json.loads((a.root / "raw" / (key + "-" + mode + ".json")).read_text())
        )
        assert (
            rec["case"] == key
            and rec["mode"] == mode
            and rec["effort"] == "medium"
            and rec["model"] == "gpt-6.3-astra"
        )
        assert set(rec["kinds"]) <= {"agent_message", "reasoning"}
        assert rec["input_sha256"] == digest(blind) and rec["prompt_sha256"] == digest(
            cmd
        )
        z = json.loads(rec["answer"])
        if t is None:
            assert set(z) == {"x1", "y1", "x3", "y3", "x5", "y5"}
            for h in hs:
                pred[key, "Astra Forecast", h] = np.array([z[f"x{h}"], z[f"y{h}"]])
        else:
            assert set(z) == {"x", "y", "vx", "vy"}
            pred[key, "Astra Direct", 0] = xyz(z, 0)

for r in csvrows("pc"):
    k, method, h = r["id"], r["method"], int(r["horizon"])
    if k[0] in "HBF":
        pred[k, method, h] = xyz(r, h)
for (k, method, h), out in list(pred.items()):
    if k.startswith("B"):
        for dt in hs:
            q = "F" + k[1:6], method + " + CV", dt
            extrap = out[:2] + dt * out[2:]
            if method == "Astra Direct":
                pred[q] = extrap
            else:
                close(pred[q], extrap)
obs = [
    r
    for r in csvrows("observations")
    if r["id"][0] in "HF"
    or r["id"].startswith("B")
    and len(r["id"]) == 9
    and r["method"] != "Astra Hybrid"
]
assert len(obs) == len(pred)
tables = defaultdict(dict)
reference = {
    (m, h): b.state(m, 0, np.array([5.0 + h]))[0] for m in range(16) for h in (0, *hs)
}
for r in obs:
    k, method, h = r["id"], r["method"], int(r["horizon"])
    m, p = int(k[1:3]), int(k[4:6])
    profile = "mixed" if p == 17 else "nominal"
    assert r["profile"] == profile
    state = pred.pop((k, method, h))
    close(xyz(r, h), state)
    truth = reference[m, h][: len(state)]
    pos = np.linalg.norm(state[:2] - truth[:2])
    vel = np.nan if h else np.linalg.norm(state[2:] - truth[2:])
    close(pos, r["pos_error_m"])
    if h:
        assert not r["vel_error_mps"] and not r["vx"] and not r["vy"]
    else:
        close(vel, r["vel_error_mps"])
    study = "forecast" if h else "history"
    cond = h or (5 if k[0] == "B" else int(k[-2:]))
    for pr in (profile, "all"):
        panel = tables[study, cond, pr, method]
        assert (m, profile) not in panel
        panel[m, profile] = (pos, vel)
assert not pred
arr = {
    k: np.array([panel[q] for q in sorted(panel)])
    for k, panel in tables.items()
    if len(panel) == (32 if k[2] == "all" else 16)
}
summary = {
    (r["study"], int(r["condition"]), r["profile"], r["method"]): r
    for r in csvrows("summary")
    if r["study"] in {"history", "forecast"}
}
assert set(summary) == set(arr)
for (study, t, pr, method), z in arr.items():
    r = summary[study, t, pr, method]
    assert int(r["n"]) == len(z)
    close(r["position"], rms(z[:, 0]))
    close(r["p95"], np.percentile(z[:, 0], 95))
    if study == "history":
        close(r["velocity"], rms(z[:, 1]))
    else:
        assert not r["velocity"]
    peers = {q[-1]: x[:, 0] for q, x in arr.items() if q[:3] == (study, t, pr)}
    assert int(r["wins"]) == int(
        np.sum(z[:, 0] <= np.min(list(peers.values()), axis=0) + 1e-8)
    )
    if method in ("Astra Direct", "Astra Forecast"):
        pos = rms(z[:, 0])
        rank = 1 + sum(rms(e) < pos for e in peers.values())
        print(
            f"{study} {t:2} {pr:7} {method:14} position={pos:7.2f} #{rank:2}/{len(peers)}",
            end=" ",
        )
        if study == "forecast":
            cv = peers["Astra Direct + CV"]
            print(f"CV={rms(cv):.2f} paired wins={np.sum(z[:,0]<cv)}/{len(cv)}")
        else:
            print(f"velocity={rms(z[:,1]):.2f}")
weights = {
    seed: np.random.default_rng(seed)
    .multinomial(16, [1 / 16] * 16, size=20000)
    .astype(float)
    for seed in (83571, 1527)
}


def pair(x, y, seed):
    w = weights[seed]
    boot = lambda z: np.sqrt(w @ (z**2).reshape(16, -1).mean(axis=1) / 16)
    return np.percentile(boot(x) - boot(y), [2.5, 97.5])


if ("forecast", 1, "all", "Astra Forecast") in arr:
    comp = csvrows("forecast_comparisons")
    assert len(comp) == 36
    for r in comp:
        key = "forecast", int(r["horizon"]), r["profile"]
        x, y = [
            arr[(*key, method)][:, 0] for method in ("Astra Forecast", r["reference"])
        ]
        close(
            [
                r["forecast_rmse_m"],
                r["reference_rmse_m"],
                r["direct_minus_reference_m"],
            ],
            [rms(x), rms(y), rms(x) - rms(y)],
        )
        assert int(r["forecast_closer"]) == int(sum(x < y))
        close([r["paired_p025_m"], r["paired_p975_m"]], pair(x, y, 83571))
hist = [r for r in csvrows("paired_effects") if r["study"] == "history"]
assert len(hist) == sum(
    2 for k in arr if k[0] == "history" and k[1] != 5 and k[2] != "all"
)
for r in hist:
    idx = int(r["metric"] == "velocity")
    x, y = [
        arr["history", t, r["profile"], r["method"]][:, idx]
        for t in (int(r["condition"]), 5)
    ]
    close(
        [r["reference_rmse"], r["changed_rmse"], r["delta"]],
        [rms(y), rms(x), rms(x) - rms(y)],
    )
    assert int(r["improved"]) == int(sum(x < y))
    close([r["p025"], r["p975"]], pair(x, y, 1527))
matched = csvrows("history_matched")
for r in matched:
    pr = r["profile"]
    ids = [
        m
        for m in range(16)
        if all(
            (m, pr) in tables["history", s, pr, "Astra Direct"] for s in (1, 3, 5, 10)
        )
    ]
    assert list(map(int, r["path_ids"].split())) == ids and int(r["n"]) == len(ids)
    z = np.array(
        [tables["history", int(r["seconds"]), pr, r["method"]][m, pr] for m in ids]
    )
    close([r["position_rmse_m"], r["velocity_rmse_mps"]], [rms(z[:, 0]), rms(z[:, 1])])
print(
    f"Passed {len(approved)}/432 snapshot · {len(obs)} forecast/history records · {len(arr)} summaries · {len(hist)} paired history rows · {len(matched)} matched rows"
)
