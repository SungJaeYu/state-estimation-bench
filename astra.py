"""Opt-in synthetic benchmark via the signed-in Codex CLI. Each call is independent."""

import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

from scenarios import cases, compact, digest

MODEL = "gpt-6.3-astra"
COMMON = """You are estimating one moving point on a horizontal plane at the FINAL timestamp.
Use only the observations below. No tools, files, code execution, web, or explanation.
Each row is [time seconds, range meters, azimuth radians clockwise from north].
East x = range*sin(azimuth), north y = range*cos(azimuth). Velocity is in m/s.
Null indicates a missed measurement. Noise sigmas are nominal. Outliers, motion
changes and bearing wrap are possible. Estimate the current state, not a future one.
"""
TASKS = {
    "direct": 'Return ONLY a JSON object with four finite numbers: {"x":number,"y":number,"vx":number,"vy":number}.',
    "weight": 'Return ONLY {"cv":number,"ca":number,"ct":number}. Allocate nonnegative weights summing to one to combine three independent Cartesian EKF estimates: constant velocity, constant acceleration and coordinated turn, respectively. Use the observed dynamics to minimize final state error.',
}
KEYS = {"direct": ("x", "y", "vx", "vy"), "weight": ("cv", "ca", "ct")}


FORECAST = """Given one moving point on a horizontal plane, forecast its positions
1, 3 and 5 seconds AFTER the final timestamp, including if it has a missing observation.
Use only the observations below. No tools, files, code execution, web, or explanation.
Each row is [time seconds, range meters, azimuth radians clockwise from north].
East x = range*sin(azimuth), north y = range*cos(azimuth).
Null indicates a missed measurement. Noise sigmas are nominal. Outliers, motion
changes and bearing wrap are possible. Return ONLY one JSON object in meters:
{"x1":number,"y1":number,"x3":number,"y3":number,"x5":number,"y5":number}.
"""
KEYS["forecast"] = ("x1", "y1", "x3", "y3", "x5", "y5")


def prompt(blind, mode):
    if mode == "forecast":
        return FORECAST + compact(blind)
    return COMMON + TASKS[mode] + "\n" + compact(blind)


def parse(obj, mode):
    if not isinstance(obj, dict) or set(obj) != set(KEYS[mode]):
        raise ValueError("fields")
    vals = [obj[k] for k in KEYS[mode]]
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in vals):
        raise ValueError("non-finite")
    if mode == "weight":
        if min(vals) < 0 or abs(sum(vals) - 1) > 0.001:
            raise ValueError("weights")
        vals = [x / sum(vals) for x in vals]
    return vals


def invoke(request, effort):
    auth = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
    if not auth.exists():
        raise RuntimeError("A signed-in Codex CLI is required")
    with tempfile.TemporaryDirectory(prefix="sebench-") as td:
        root = Path(td)
        work, profile = root / "work", root / "profile"
        work.mkdir()
        profile.mkdir()
        (profile / "auth.json").symlink_to(auth.resolve())
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "PATH",
                "LANG",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
                "HTTPS_PROXY",
                "HTTP_PROXY",
                "NO_PROXY",
            )
        }
        env.update(HOME=str(root), CODEX_HOME=str(profile))
        cmd = [
            "codex",
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--disable",
            "shell_tool",
            "--disable",
            "memories",
            "--disable",
            "apps",
            "--disable",
            "multi_agent",
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            'web_search="disabled"',
            "-c",
            f'model_reasoning_effort="{effort}"',
            "-m",
            MODEL,
            "--json",
            "-",
        ]
        t0 = time.perf_counter()
        p = subprocess.run(
            cmd,
            cwd=work,
            env=env,
            input=request,
            text=True,
            timeout=600,
            capture_output=True,
        )
        wall = round(time.perf_counter() - t0, 3)
    events = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
    if p.returncode or not events or events[-1].get("type") != "turn.completed":
        err = [x.get("message", "") for x in events if x.get("type") == "error"]
        raise RuntimeError((err[-1] if err else p.stderr.strip().split("\n")[-1])[:350])
    items = [x["item"] for x in events if "item" in x]
    kinds = sorted(set(item["type"] for item in items))
    if "error" in kinds:
        # Reject even recovered sessions with an explicit CLI error. Log only a diagnostic category.
        messages = " ".join(
            str(i.get("message", "")) for i in items if i["type"] == "error"
        ).lower()
        categories = [
            "usage limit",
            "rate limit",
            "quota",
            "too many requests",
            "billing",
            "authentication",
            "reconnect",
            "stream",
            "timeout",
            "disconnected",
        ]
        category = next((k for k in categories if k in messages), "unspecified")
        raise RuntimeError("CLI error item (" + category + "), result excluded")
    if set(kinds) - {"reasoning", "agent_message"}:
        raise RuntimeError("Unexpected tool activity: " + str(kinds))
    messages = [
        x["item"]["text"]
        for x in events
        if x["type"] == "item.completed" and x["item"]["type"] == "agent_message"
    ]
    if len(messages) != 1:
        raise RuntimeError("Expected a single response")
    return dict(
        wall_s=wall, usage=events[-1].get("usage"), kinds=kinds, answer=messages[0]
    )


def job(case, mode, effort, output, version):
    request = prompt(case.blind(), mode)
    meta = dict(
        case=case.id,
        mode=mode,
        model=MODEL,
        effort=effort,
        input_sha256=digest(case.blind()),
        prompt_sha256=digest(request),
    )
    path = output / f"{case.id}-{mode}.json"
    if path.exists():
        found = json.loads(path.read_text())
        if not all(found.get(k) == v for k, v in meta.items()):
            raise RuntimeError("Cached run differs from request")
        parse(json.loads(found["answer"]), mode)
        return
    result = {**meta, "cli": version, **invoke(request, effort)}
    # Publish only a complete record. An interrupted write must never look like a cache hit.
    with tempfile.NamedTemporaryFile(dir=output, delete=False, mode="w") as f:
        tmp = Path(f.name)
        f.write(compact(result) + "\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    parse(json.loads(result["answer"]), mode)
    print(case.id, mode, result["wall_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--output", type=Path, default=Path("runs/pilot"))
    p.add_argument(
        "--effort", choices=["low", "medium", "high", "xhigh"], default="medium"
    )
    p.add_argument("--mode", choices=["direct", "weight", "both"], default="both")
    p.add_argument("--ids", nargs="+")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = p.parse_args()
    jobs = [
        (c, m)
        for c in cases()
        if not args.ids or c.id in args.ids
        for m in TASKS
        if args.mode in ("both", m)
    ]
    if not jobs or args.ids and set(args.ids) - {c.id for c, _ in jobs}:
        p.error("unknown case")
    print(
        f"{len(jobs)} planned requests, {MODEL}, {args.effort}, live={args.live}",
        flush=True,
    )
    if args.live:
        args.output.mkdir(parents=True, exist_ok=True)
        version = subprocess.check_output(["codex", "--version"], text=True).strip()

        def execute(pair):
            return job(*pair, args.effort, args.output, version)

        pool = concurrent.futures.ThreadPoolExecutor(args.workers)
        try:
            list(pool.map(execute, jobs))
        finally:
            pool.shutdown(cancel_futures=True)
