"""Five follow-up studies. Default mode only prints the design. Live runs are opt-in."""

from pathlib import Path
import subprocess, json, random, time, argparse, threading, collections, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import bounded_cases as b, astra
from scenarios import compact, digest

D = Path("raw")


def settings():
    for m, p, s in b.panel():
        c = b.make(m, p, s)
        for r in range(2, 6):
            yield (replace(c, id=c.id + f"-r{r}"), "direct", "medium")
        for level in ["low", "high", "xhigh"]:
            yield (replace(c, id=c.id + "-" + level), "direct", level)


def planned(group):
    if group == "repeat":
        return [z for z in settings() if z[0].id.endswith(("r2", "r3", "r4"))]
    if group == "effort":
        return [z for z in settings() if not z[0].id.endswith(("r2", "r3", "r4"))]
    from variants import extra

    return list(extra(group))


def label(c, mode):
    return D / (c.id + "-" + mode + ".json")


def validate(c, mode, effort):
    path = label(c, mode)
    if not path.exists():
        return False
    r = json.loads(path.read_text())
    assert (c.id, mode, effort, astra.MODEL) == tuple(
        r[k] for k in ["case", "mode", "effort", "model"]
    )
    assert r["input_sha256"] == digest(c.blind()) and r["prompt_sha256"] == digest(
        astra.prompt(c.blind(), mode)
    )
    assert not set(r["kinds"]) - {"agent_message", "reasoning"}
    astra.parse(json.loads(r["answer"]), mode)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    ap.add_argument(
        "--spacing", type=float, default=4.0, help="minimum seconds between CLI starts"
    )
    args = ap.parse_args()
    D.mkdir(exist_ok=True)
    alljobs = []
    for g in args.groups:
        group = planned(g)
        random.Random(271828).shuffle(group)
        alljobs.extend(group)
    assert len(set(label(c, m) for c, m, e in alljobs)) == len(alljobs)
    jobs = [t for t in alljobs if not validate(*t)]
    print(len(jobs), "missing of", len(alljobs), args.groups, flush=True)
    if not args.live:
        sys.exit()
    v = subprocess.check_output(["codex", "--version"], text=True).strip()
    stop = threading.Event()
    schedule_lock = threading.Lock()
    next_launch = 0.0

    def once(z):
        global next_launch
        c, mode, effort = z
        with schedule_lock:
            if stop.wait(max(0.0, next_launch - time.monotonic())):
                return
            next_launch = time.monotonic() + max(args.spacing, 0.0)
        if stop.is_set():
            return
        try:
            astra.job(c, mode, effort, D, v)
            assert validate(*z)
        except Exception as e:
            msg = str(e)[:210]
            print("ERROR", c.id, type(e).__name__, msg, flush=True)
            if any(
                w in msg.lower()
                for w in [
                    "usage limit",
                    "quota",
                    "rate limit",
                    "authenticat",
                    "sign in",
                    "not supported",
                    "billing",
                    "too many requests",
                ]
            ):
                stop.set()
            if label(c, mode).exists():
                Path("invalid").mkdir(exist_ok=True)
                label(c, mode).rename(
                    Path("invalid") / (c.id + str(time.time_ns()) + ".json")
                )
            raise

    with ThreadPoolExecutor(args.workers) as pool:
        fs = [pool.submit(once, t) for t in jobs]
        errors = 0
        for f in as_completed(fs):
            if f.cancelled():
                continue
            if f.exception():
                errors += 1
                if errors >= 6:
                    stop.set()
            if stop.is_set():
                for other in fs:
                    other.cancel()
    print("OK", sum(validate(*z) for z in alljobs), "of", len(alljobs), flush=True)
    sys.exit(int(bool(errors)))
