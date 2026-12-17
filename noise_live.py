"""Model runner for a fixed panel of synthetic inputs. No calls without --live."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from pathlib import Path
import subprocess
import random
from astra import TASKS, job
import noise_cases
import bounded_cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--bounded", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = p.parse_args()
    src = bounded_cases if args.bounded else noise_cases
    if args.output is None:
        args.output = Path("runs/bounded_live" if args.bounded else "runs/noise")
    tasks = [(src.make(*key), mode) for key in src.panel() for mode in TASKS]
    random.Random(83017).shuffle(tasks)
    print(f"{len(tasks)} planned, {args.live=}", flush=True)
    if not args.live:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    version = subprocess.check_output(["codex", "--version"], text=True).strip()
    # Stop new work if the service reports a quota or login failure.
    problems = []
    with ThreadPoolExecutor(args.workers) as pool:
        fs = {
            pool.submit(job, c, m, "medium", args.output, version): (c.id, m) for c, m in tasks
        }
        for f in as_completed(fs):
            if f.cancelled():
                continue
            try:
                f.result()
            except Exception as exc:
                print("ERROR", fs[f], str(exc)[:180], flush=True)
                problems.append(fs[f])
                if len(problems) >= 4 or any(
                    x in str(exc).lower()
                    for x in ("rate limit", "quota", "usage limit", "login", "unauthorized")
                ):
                    for fut in fs:
                        fut.cancel()
    if problems:
        raise SystemExit(f"Review {problems}")


if __name__ == "__main__":
    main()
