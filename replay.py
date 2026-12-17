"""Recompute all three reports from archived model replies without calling an API."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "followup"
ARCHIVE = ROOT / "results/followup"
OUT = ROOT / "out"


def execute(where, *args):
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(CODE), str(ROOT)]),
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    command = [sys.executable, *map(str, args)]
    print("Running", *command[1:], flush=True)
    subprocess.run(command, cwd=where, env=env, check=True)


def prepare(folder):
    """Use a fresh scratch directory so stray local receipts cannot enter a replay."""
    (folder / "raw").mkdir()
    (folder / "results/noise").mkdir(parents=True)
    for name in ("bounded.jsonl", "summary.csv", "endpoints.csv"):
        shutil.copyfile(ROOT / "results/noise" / name, folder / "results/noise" / name)
    shutil.copyfile(ROOT / "models.npz", folder / "models.npz")
    shutil.copyfile(CODE / "explorer.html", folder / "explorer.html")
    shutil.copyfile(ARCHIVE / "pc.csv", folder / "results/pc.csv")
    with (ARCHIVE / "astra.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            key = r["case"]
            if not re.fullmatch("[ABHF][a-z0-9-]+", key) or r["mode"] not in (
                "forecast",
                "direct",
            ):
                raise ValueError(f"Unexpected case {key}")
            target = folder / "raw" / f"{key}-{r['mode']}.json"
            with target.open("x", encoding="utf-8") as dst:
                dst.write(line)
    if len(list((folder / "raw").glob("*.json"))) != 432:
        raise ValueError("Expected exactly 432 follow-up replies")


def equal(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1.0e-8, abs_tol=1.0e-7)
    except ValueError:
        return False


def compare(expected, actual):
    with expected.open(encoding="utf-8", newline="") as a, actual.open(
        encoding="utf-8", newline=""
    ) as b:
        for number, (ref, row) in enumerate(
            zip(csv.reader(a), csv.reader(b), strict=True), 1
        ):
            if len(row) != len(ref) or not all(equal(x, y) for x, y in zip(ref, row)):
                raise ValueError(f"Archive mismatch at {expected.name}, row {number}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute-pc",
        action="store_true",
        help="Also run the follow-up filters and the PF seed sensitivity check",
    )
    parser.add_argument(
        "--test", action="store_true", help="Run original and follow-up Python tests"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Validation requires assertions. Run without -O.")
    OUT.mkdir(exist_ok=True)
    for script in ("evaluate", "checks", "noise_score"):
        execute(ROOT, ROOT / f"{script}.py")
    for name in (
        "summary.csv",
        "cases.csv",
        "endpoints.csv",
        "checks.csv",
        "noise/summary.csv",
        "noise/endpoints.csv",
        "noise/windows.csv",
        "noise/changes.csv",
    ):
        compare(ROOT / "results" / name, OUT / name)
    if args.test:
        execute(ROOT, "-m", "unittest", "discover", "-s", "tests")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        work = Path(tmp)
        prepare(work)
        if args.recompute_pc:
            execute(work, CODE / "pc.py")
        for script in (
            "variants",
            "score",
            "repeat_analysis",
            "diagnostics",
            "bootstrap",
            "paired",
            "forecast_sensitivity",
            "validate_panels",
        ):
            execute(work, CODE / f"{script}.py")
        if args.recompute_pc:
            execute(work, CODE / "sensitivity.py")
        if args.test:
            execute(work, "-m", "unittest", "discover", "-s", CODE)
        for f in sorted(ARCHIVE.glob("*.csv")):
            if f.name == "pf_ranks.csv" and not args.recompute_pc:
                continue
            compare(f, work / "results" / f.name)
        report = OUT / "followup/results"
        report.mkdir(parents=True, exist_ok=True)
        for f in (work / "results").iterdir():
            if f.is_file():
                shutil.copyfile(f, report / f.name)
    print("Archive checks passed. Open these files in your browser:")
    for name in (
        "index.html",
        "noise/index.html",
        "followup/results/Astra-Radar-Results.html",
    ):
        print(OUT / name)


if __name__ == "__main__":
    main()
