"""Build the offline player from scored data. No model calls or CDNs."""

import csv
from pathlib import Path
from lockstep import ROOT, compact, panel, cpu, NAME
import numpy as np


def build(folder, destination):
    cases = panel()
    data = {}
    for c in cases:
        start = cpu(c.rows[:1], c.sr, c.sa, c.seed)["Raw"].tolist()
        data[c.id] = dict(
            label=c.label.split(" · ")[0],
            truth=c.truth,
            obs=c.rows,
            start=start,
            states={},
            seconds=[],
        )
    with (folder / "timeline.csv").open() as f:
        for row in csv.DictReader(f):
            item = data[row["case"]]
            assert len(item["seconds"]) + 1 == int(row["step"])
            item["seconds"].append(float(row["wall_s"]))
    with (folder / "states.csv").open() as f:
        for row in csv.DictReader(f):
            item = data[row["case"]]
            xs = item["states"].setdefault(row["method"], [item["start"]])
            i = int(row["step"])
            assert len(xs) == i
            x = [float(row[k]) for k in ("x", "y", "vx", "vy")]
            d = np.array(item["truth"][i]) - x
            for err, k in ((d[:2], "position_error_m"), (d[2:], "velocity_error_mps")):
                assert abs(np.linalg.norm(err) - float(row[k])) < 1e-6
            xs.append([round(v, 5) for v in x])
    for item in data.values():
        assert NAME in item["states"] and len(item["states"]) == 17
        assert len(item["seconds"]) == 50 and all(
            len(xs) == 51 for xs in item["states"].values()
        )
    with (folder / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    html = (ROOT / "lockstep_view.html").read_text()
    destination.write_text(html.replace("/*RECORDS*/null", compact([data, summary])))


if __name__ == "__main__":
    import sys

    build(
        Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/lockstep",
        Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/lockstep.html",
    )
