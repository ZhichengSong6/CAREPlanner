"""Plot actual finite-return endpoints and measured free samples in the four base cells."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np


def plot(data, path):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 175,
        }
    )
    fig, (ax, side) = plt.subplots(
        1, 2, figsize=(9, 4.6), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    names = ["−X", "−Y", "+Y", "+X"]
    green = "#087b74"
    rust = "#ba4827"
    ax.add_patch(Circle((0, 0), 95, facecolor="#dfdfdc", edgecolor="#606661", lw=1.5))
    for key, c in zip(names, data["cells"]):
        x, y, _ = np.array(c["center_m"]) * 1000
        ax.add_patch(
            Rectangle((x - 25, y - 25), 50, 50, fill=False, ec="#303e4b", lw=1.1)
        )
        ax.annotate(
            key,
            (x, y),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            weight="bold",
        )
    pts = np.array([e["hit_m"] for e in data["endpoints"]]) * 1000
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        s=12,
        facecolor=rust,
        edgecolor="none",
        alpha=0.8,
        label="External ToF endpoint",
    )
    ax.set(
        xlim=(-145, 145),
        ylim=(-145, 145),
        aspect="equal",
        xlabel="Base X (mm)",
        ylabel="Base Y (mm)",
    )
    ax.set_title("Where the returns landed", loc="left", weight="bold")
    ax.text(
        0, -8, "base flange\n95 mm radius", ha="center", va="center", color="#4c5752"
    )
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.28), fontsize=9
    )
    for i, c in enumerate(data["cells"]):
        lo, hi = np.array(c["free_sample_z_min_max_m"]) * 1000
        side.vlines(i, lo, hi, color=green, linewidth=5)
        side.plot([i, i], [lo, hi], "_", color=green, markersize=13)
        side.plot(
            i, c["hit_z_min_median_max_m"][1] * 1000, "o", color=rust, markersize=6
        )
    side.axhline(0, color="#585d5d", lw=0.8, zorder=0)
    side.axhline(25, color="#a0a4a3", lw=0.8, ls="--")
    side.text(0.09, 25.4, "top of sampled voxel", fontsize=9, color="#5f6462")
    side.plot([], [], color=green, lw=4, label="Measured free sample range")
    side.plot([], [], "o", color=rust, label="Median hit height")
    side.set(
        xticks=range(4),
        xticklabels=names,
        xlim=(-0.45, 3.45),
        ylim=(-3, 28),
        ylabel="Height above ground plane (mm)",
    )
    side.set_title("Air and ground in the same voxel", loc="left", weight="bold")
    side.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.35), fontsize=9
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.27, top=0.87, wspace=0.35)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("evidence", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    plot(json.loads(args.evidence.read_text()), args.output)
