"""Draw the README figure from python replay.py outputs. Standard library only."""

import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
results = root / "out/followup/results"
q = json.loads((results / "data.json").read_text(encoding="utf8"))["pathData"]
obs = q["paths"]["B11-17-00"]
future = q["future"][11]
names = ("Astra Forecast", "Astra Direct + CV")
with (results / "forecast_leave_path_out.csv").open() as f:
    subset = next(
        r
        for r in csv.DictReader(f)
        if r["horizon_s"] == "5" and r["omitted_path"] == "11"
    )
with (results / "forecast_comparisons.csv").open() as f:
    main = next(
        r
        for r in csv.DictReader(f)
        if r["horizon"] == "5" and r["profile"] == "all" and r["reference"] == names[1]
    )
colors = ["#58e5c5", "#ffae78"]
fg, dim, grid = "#f4f7fa", "#aac2d0", "#244151"
out = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 510" width="1160" height="510" role="img">',
    "<title>Five-second forecast on trajectory 11, and pooled RMSE with and without this trajectory</title>",
    '<rect width="1160" height="510" rx="16" fill="#091923"/>',
]
add = out.append


def text(x, y, label, size=20, color=fg, bold=False, right=False):
    anchor = "end" if right else "start"
    add(
        f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{label}</text>'
    )


def point(p):
    return (186 + (p[0] - 9050) * 0.182, 268 - p[1] * 0.182)


def line(x1, y1, x2, y2, c=grid, w=1):
    add(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>')


def dot(x, y, c, r=3):
    add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}"/>')


def path(seq, dash):
    pts = " ".join("%.2f,%.2f" % point(p) for p in seq)
    add(
        f'<polyline points="{pts}" fill="none" stroke="{fg}" stroke-width="3" stroke-dasharray="{dash}"/>'
    )


text(30, 41, "PATH 11   /   MIXED ERRORS", 18, dim, True)
for i in range(10):
    line(30, 70 + 43 * i, 415, 70 + 43 * i)
    line(30 + 42 * i, 70, 30 + 42 * i, 457)
for p in obs["obs"]:
    if p:
        dot(*point(p), "#8eacc0", 3.2)
path(obs["truth"], "none")
path([obs["truth"][-1]] + future, "6 6")
x, y = point(future[-1])
dot(x, y, fg, 6)
text(30, 98, "Truth", 18)
for i, name in enumerate(names):
    pt = q["values"]["F11-17/5"][str(q["method"][name])]
    xx, yy = point(pt)
    line(xx + 9, yy, 247, yy, colors[i], 2)
    dot(xx, yy, colors[i], 7)
    text(257, yy + 6, ["Direct", "Projection"][i], 19, colors[i], True)
xx, yy = point(obs["truth"][-1])
dot(xx, yy, fg, 5)
text(207, yy + 6, "Cutoff", 17, dim)
line(48, 430, 48 + 500 * 0.182, 430, dim, 3)
text(48, 418, "500 m", 16, dim)
text(31, 489, "Dots show returns. Dashes show truth after cutoff.", 14, dim)
line(446, 29, 446, 482)
text(484, 49, "POSITION RMSE   /   FIVE SECONDS AHEAD", 18, dim, True)
text(482, 109, "One path changed the winner", 36, fg, True)
text(484, 151, "Astra forecast vs. projecting its first state estimate", 21, dim)
for i, label in enumerate(["Direct", "Projection"]):
    text(912 + 207 * i, 228, label, 22, colors[i], True, True)
for j, row in enumerate([main, subset]):
    y = 292 + j * 83
    line(484, y - 40, 1123, y - 40)
    text(484, y, ["All 16 paths", "Without path 11"][j], 24, fg, True)
    for i, v in enumerate(
        (
            row["forecast_rmse_m"],
            row["reference_rmse_m"] if j == 0 else row["cv_rmse_m"],
        )
    ):
        text(912 + 207 * i, y, f"{float(v):.2f} m", 27, colors[i], True, True)
line(484, 413, 1123, 413)
text(484, 451, "Both noise profiles stay paired. Lower values are better.", 19, dim)
text(484, 483, "The main comparison includes all 32 inputs.", 19, dim)
add("</svg>")
(root / "docs/media/path-11.svg").write_text("\n".join(out) + "\n", encoding="utf8")
