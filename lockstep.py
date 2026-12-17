"""10 Hz causal replay. Only explicit live mode may call a model."""

from pathlib import Path
import json
import subprocess
import numpy as np
import astra, bounded_cases, filters, learned, noise_cases
from scenarios import compact, digest

ROOT = Path(__file__).resolve().parent
MODEL = astra.MODEL
EFFORT = "low"
INSTRUCTIONS = """Track one moving point. Return ONLY JSON {"x":number,"y":number,"vx":number,"vy":number} for the CURRENT scan in meters and m/s (east x, north y). No tools or explanation.
Rows are [time seconds, range meters, bearing radians clockwise from north]. x=r*sin(bearing), y=r*cos(bearing). Nominal noise SD 10 m and 0.01 rad. Motion can change. Be robust to outliers and drift. For null measurements coast to the current time. Use the measurements so far and your last [x,y,vx,vy] as a prior, initially a single detection with unknown velocity initialized to zero. Give your best numerical estimate.
"""


def request(rows, previous):
    return INSTRUCTIONS + compact(dict(previous=previous, scans=rows))


def response(text):
    return astra.parse(json.loads(text), "direct")


def step(case_id, rows, prev, directory, live=False):
    i = len(rows) - 1
    path = directory / case_id / f"{i:02}.json"
    req = request(rows, prev)
    key = dict(
        case=case_id, step=i, model=MODEL, effort=EFFORT, prompt_hash=digest(req)
    )
    if path.exists():
        r = json.loads(path.read_text())
        if any(r[k] != v for k, v in key.items()):
            raise ValueError(f"changed input at {case_id} {i}")
    elif live:
        path.parent.mkdir(parents=True, exist_ok=True)
        r = dict(**key, **astra.invoke(req, EFFORT))
        response(r["answer"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(compact(r))
        tmp.replace(path)
    else:
        raise FileNotFoundError(path)
    return response(r["answer"]), r


MODELS = learned.load_models(ROOT / "models.npz")
NAME = "Astra"


def cpu(rows, sr, sa, seed):
    # Replaying a deterministic prefix preserves each recursive filter's state,
    # including the PF random stream. No code sees later observations.
    out = {k: x[-1] for k, x in filters.run_filters(rows, sr, sa, seed).items()}
    out["Gated CT"] = filters.gated_ct(rows, sr, sa)
    out["Equal blend"] = np.mean([out[k + "-EKF"] for k in ("CV", "CA", "CT")], 0)
    if len(rows) == 1:
        for k in ("Robust-LS", *MODELS):
            out[k] = out["Raw"].copy()
    else:
        # Left pad with missing scans to preserve the frozen 51-slot input.
        n = 51 - len(rows)
        a = np.array([[i / 10, None, None] for i in range(-n, 0)] + rows, float)
        valid = np.isfinite(a[:, 1])[None, :]
        t, r, az = np.nan_to_num(a).T
        anchor, basis, *args = learned._anchor(t[None], r[None], az[None], valid)
        tokens = learned._tokens(*args, valid)
        out["Robust-LS"] = learned._world(basis, anchor)
        for k, v in MODELS.items():
            delta = learned._forward(v, tokens).reshape(1, 2, 2) * learned.SCALE
            out[k] = learned._world(basis, anchor + delta)
    if len(out) != 16 or not np.isfinite(list(out.values())).all():
        raise ArithmeticError("invalid CPU result")
    return out


def track(c, query):
    prefix = []
    previous = None
    for i, z in enumerate(c.rows):
        prefix.append(z)
        values = cpu(prefix, c.sr, c.sa, c.seed)
        if i == 0:
            previous = values["Raw"].tolist()
            record = None
        else:
            previous, record = query(c.id, list(prefix), previous)
        values[NAME] = np.array(previous)
        truth = np.asarray(c.truth[i])
        score = {
            name: [
                float(np.linalg.norm((x - truth)[:2])),
                float(np.linalg.norm((x - truth)[2:])),
            ]
            for name, x in values.items()
        }
        yield i, values, score, record


def panel():
    return [bounded_cases.make(*key) for key in bounded_cases.panel()]


def collect(c, directory, limit=50):
    import time

    def ask(cid, rows, prev):
        for attempt in range(4):
            try:
                return step(cid, rows, prev, directory, True)
            except (
                RuntimeError,
                ValueError,
                TimeoutError,
                subprocess.TimeoutExpired,
            ) as exc:
                print(
                    "REJECT",
                    cid,
                    len(rows) - 1,
                    type(exc).__name__,
                    str(exc)[:100],
                    flush=True,
                )
                if attempt == 3 or any(
                    x in str(exc).lower()
                    for x in (
                        "quota",
                        "usage limit",
                        "authentication",
                        "changed input",
                        "billing",
                    )
                ):
                    raise
                time.sleep(12 * 2**attempt)

    for i, values, score, r in track(c, ask):
        if i:
            print(c.id, i, r["wall_s"], round(score[NAME][0], 2), flush=True)
        if i >= limit:
            break


def live_panel(directory, workers, cases):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(collect, c, directory) for c in cases]
        for j in as_completed(jobs):
            j.result()
