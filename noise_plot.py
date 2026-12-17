"""Optional static trajectory plate for the README. Matplotlib only, offline."""

from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

import noise_cases
from noise_score import load_records, match

NAMES = [
    "Diagonal cruise",
    "Acceleration",
    "Braking to rest",
    "Start from rest",
    "Shallow arc",
    "U-turn",
    "Ellipse",
    "Outward spiral",
    "S-curve",
    "Zigzag",
    "Figure eight",
    "Growing oscillation",
    "Variable-speed arc",
    "Bearing wrap",
    "Tightening turn",
    "Angular reversal",
]


def render():
    base = Path("results/noise")
    data, _, _ = match(noise_cases, base / "grid.npz", load_records(base / "shape.jsonl"))
    fg, sub, teal, orange = "#163349", "#4b6170", "#008679", "#ca500d"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0})
    fig = plt.figure(figsize=(13.8, 10.4), facecolor="#f1f5f7")

    def text(x, y, content, color=fg, fs=11, bold=False, ha="left"):
        fig.text(
            x,
            y,
            content,
            color=color,
            size=fs,
            va="center",
            ha=ha,
            fontweight="bold" if bold else "normal",
        )

    text(0.035, 0.958, "How does trajectory shape affect the estimate?", fg, 22, True)
    text(
        0.035,
        0.914,
        "16 synthetic paths   /   5 s at 10 Hz   /   nominal noise   /   one trial per path",
        sub,
        12,
    )
    text(0.035, 0.877, "●  Measurement", "#678399", 11, True)
    text(0.20, 0.877, "━  True path", teal, 11, True)
    text(0.34, 0.877, "+  True endpoint", fg, 11, True)
    text(0.51, 0.877, "◆  Astra Direct endpoint and position error", orange, 11, True)
    for c in data:
        if c["p"] != 0:
            continue
        i = c["m"]
        left = 0.032 + (i % 4) * 0.236
        bottom = 0.073 + (3 - i // 4) * 0.195
        w, h = 0.226, 0.181
        fig.add_artist(
            mpl.patches.Rectangle(
                (left, bottom),
                w,
                h,
                fc="white",
                ec="#dde6ea",
                transform=fig.transFigure,
                zorder=-1,
            )
        )
        text(left + 0.009, bottom + h - 0.023, f"{i+1:02}   {NAMES[i]}", fg, 10.7, True)
        ax = fig.add_axes([left + 0.012, bottom + 0.031, w - 0.024, h - 0.072])
        truth = np.array(c["truth"])[:, :2]
        estimate = c["estimates"]["Astra Direct"][:2]
        _, r, a = np.array(c["rows"]).T
        ax.scatter(r * np.sin(a), r * np.cos(a), s=10, c="#9cb1c2", edgecolors="none", zorder=1)
        ax.plot(*truth.T, c=teal, lw=1.7, zorder=2)
        ax.scatter(*truth[0], marker="o", s=26, edgecolors=teal, facecolors="white", zorder=3)
        ax.scatter(*estimate, marker="D", s=32, color=orange, zorder=4)
        ax.scatter(*truth[-1], marker="+", s=94, lw=1.9, c=fg, zorder=5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.12)
        ax.set_axis_off()
        error = np.linalg.norm(truth[-1] - estimate)
        text(left + w - 0.009, bottom + 0.017, f"{error:.1f} m", orange, 10.8, True, "right")
    text(
        0.035,
        0.037,
        "East right, north up. Each panel uses a separate scale. The open circle marks the start.",
        sub,
        10,
    )
    text(0.965, 0.037, "STATE ESTIMATION BENCH   /   02", fg, 10, True, "right")
    Path("out").mkdir(exist_ok=True)
    fig.savefig("out/paths.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    render()
