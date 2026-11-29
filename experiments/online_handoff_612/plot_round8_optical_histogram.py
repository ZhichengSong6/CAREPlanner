"""Plot mutually exclusive native-mapper outcomes for collision-free head/pose pairs."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np


REASONS = [
    ("outside_stride8_fov", "目标未落在实际采样视场"),
    ("before_min_range", "低于最小量程"),
    ("beyond_range_or_no_finite_return", "超程或没有有效回波"),
    ("world_before_cell", "世界几何或占据格遮挡"),
    ("endpoint_guard", "25 mm 端点保护"),
    ("lattice_miss", "25 mm 采样漏格"),
    ("self_occlusion", "被机械臂自身遮挡"),
    ("free_world_return", "可写入目标格"),
]


def counts(result):
    by_reason = Counter()
    with result.open() as stream:
        for r in csv.DictReader(stream):
            if r["mode"] == "native25":
                by_reason[r["first_failure"]] += int(r["physically_clear_head_poses"])
    if set(by_reason) != {key for key, _ in REASONS} or not sum(by_reason.values()):
        raise ValueError("Missing native optical outcome in " + str(result))
    return by_reason


def plot(folder):
    sources = [
        (scene, counts(folder / scene / "map_checked_optical_histogram.csv"))
        for scene in ("height_clutter", "baseline")
    ]
    matplotlib.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "svg.fonttype": "path",
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    fig = plt.figure(figsize=(11, 5.8))
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=(4.1, 1.35),
        left=0.21,
        right=0.96,
        top=0.78,
        bottom=0.19,
        wspace=0.065,
    )
    ax = fig.add_subplot(gs[0])
    table = fig.add_subplot(gs[1], sharey=ax)
    colors = ("#126876", "#ab5e2e")
    names = ("障碍场景", "空场")
    y = np.arange(len(REASONS))
    for i, (_, data) in enumerate(sources):
        total = sum(data.values())
        values = [data[key] for key, _ in REASONS]
        ax.barh(
            y + (-0.185 if not i else 0.185),
            np.array(values) * 100 / total,
            height=0.32,
            color=colors[i],
            zorder=3,
        )
        x = (0.43, 0.99)[i]
        table.text(
            x, -0.75, names[i], ha="right", va="bottom", color=colors[i], fontsize=11
        )
        for j, v in enumerate(values):
            table.text(x, j, f"{v:,}", ha="right", va="center", fontsize=11)
    ax.set(
        yticks=y,
        yticklabels=[name for _, name in REASONS],
        xlim=(0, 85),
        ylim=(len(REASONS) - 0.5, -0.5),
        xlabel="占本场景无碰撞「姿态 × 传感头」组合的比例（%）",
    )
    ax.grid(axis="x", color="#dddddd", zorder=1)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    table.set(xlim=(0, 1))
    table.axis("off")
    fig.text(0.035, 0.94, "哪些条件挡住了对 20623 的观测？", size=19, weight="bold")
    fig.text(
        0.035,
        0.865,
        "case014  ·  原生 25 mm 射线写入规则  ·  每个组合按首个失败条件计一次",
        size=11,
    )
    fig.legend(
        handles=[
            Patch(color=c, label=f"{n}（{sum(data.values()):,} 组）")
            for c, n, (_, data) in zip(colors, names, sources)
        ],
        loc="lower left",
        bbox_to_anchor=(0.20, 0.015),
        ncol=2,
        frameon=False,
    )
    fig.savefig(
        folder / "optical_histogram.svg",
        metadata={
            "Date": None,
            "Description": "Native 25 mm map, first rejection per physically clear sensor head and pose combination.",
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h4_dir", type=Path)
    plot(cli.parse_args().h4_dir)
