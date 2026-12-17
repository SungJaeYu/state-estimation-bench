"""Secondary four-window checks. Keep these attempts outside the primary ranking."""

import argparse
import math
from pathlib import Path
from evaluate import check, read_log, write_csv
from scenarios import cases

IDS = ["C03", "C11", "C21", "C25"]


def compare(primary, secondary):
    selected = {c.id: c for c in cases() if c.id in IDS}
    original = {
        r["case"]: r for r in primary if r["mode"] == "direct" and r["case"] in selected
    }
    more = {(r["case"], r["effort"]): r for r in secondary}
    if len(original) != 4 or len(more) != 12 or len(secondary) != 12:
        raise ValueError("Incomplete repeat set")
    for key, c in selected.items():
        base = check(original[key], c, "direct")
        for run in ("low", "medium", "repeat", "high"):
            level = "medium" if run == "repeat" else run
            rec = original[key] if run == "medium" else more[key, level]
            if rec["effort"] != level or rec["cli"] != original[key]["cli"]:
                raise ValueError("CLI or level mismatch")
            ans = check(rec, c, "direct")
            yield dict(
                case=key,
                run=run,
                effort=level,
                pos_error_m=math.dist(ans[:2], c.truth[-1][:2]),
                vel_error_mps=math.dist(ans[2:], c.truth[-1][2:]),
                shift_vs_primary_m=math.dist(ans[:2], base[:2]),
                wall_s=rec["wall_s"],
                output_tokens=rec["usage"]["output_tokens"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", type=Path, default=Path("results/astra.jsonl"))
    p.add_argument("--checks", type=Path, default=Path("results/checks.jsonl"))
    args = p.parse_args()
    Path("out").mkdir(exist_ok=True)
    write_csv(Path("out/checks.csv"), compare(read_log(args.primary), read_log(args.checks)))
