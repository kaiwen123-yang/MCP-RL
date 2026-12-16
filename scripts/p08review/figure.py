"""Draw aggregate counts and one synchronized time history. No external visual assets."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from extract import angles

root, out = map(Path, sys.argv[1:])
plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
        "font.size": 11.5,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": "#45566b",
        "text.color": "#11283d",
        "xtick.color": "#56667a",
        "ytick.color": "#334b63",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    }
)
fig = plt.figure(figsize=(13, 9.8), facecolor="#ffffff")
fig.text(0.05, 0.946, "防摔收益集中在两组种子，后腿承重的变化更一致", weight="bold", size=22)
fig.text(
    0.05,
    0.906,
    "P08     /     6 对训练种子  ·  每种策略 5,760 个停令位置  ·  12 秒冻结判据",
    size=12,
    color="#526981",
)
A = "#b45819"
B = "#00786f"
grid = "#e1e7ed"


def title(x, y, s):
    fig.text(x, y, s, fontsize=14, weight="bold")


ds = pd.read_csv(out / "evidence/by_seed.csv")
c = ds[ds.arm == "coupled"].set_index("seed")
p = ds[ds.arm == "peak"].set_index("seed")
delta = p["pass"] - c["pass"]
title(0.05, 0.837, "A    严格通过数的变化    /    每组 960 个位置")
title(0.555, 0.837, "B    放行第 2 秒后腿冲量占比的平均变化")
a1 = fig.add_axes([0.11, 0.565, 0.325, 0.246])
a2 = fig.add_axes([0.615, 0.565, 0.315, 0.246])
v = pd.read_csv(out / "evidence/pairs.csv")
r = v[(v.selection == "both_reach_2s") & (v.metric == "sec2_rear")].iloc[0]
for ax, values, xlim, scale in [
    (a1, delta.values, (-45, 380), 0),
    (a2, [100 * r[f"delta_mean_{s}"] for s in c.index], (0, 13), 1),
]:
    ax.axvline(0, color="#aabac6", lw=1)
    ax.set_yticks(range(6), [str(s) for s in c.index])
    for j, val in enumerate(values):
        color = B if val > 0 else A
        ax.barh(j, val, height=0.50, color=color)
        ax.text(
            max(val, 0) + (5 if not scale else 0.18),
            j,
            (f"{val:+.2f}" if scale else f"{val:+d}"),
            va="center",
            color=color,
            weight="bold",
        )
    ax.set_xlim(xlim)
    ax.set_ylim(5.55, -0.55)
    ax.grid(axis="x", color=grid)
    ax.set_xticks([0, 3, 6, 9, 12] if scale else [0, 100, 200, 300])
fig.text(0.11, 0.508, "peak 减 coupled  ·  个", color="#586e86")
fig.text(0.615, 0.508, "同向变化见于 5,330 / 5,642 对  ·  百分点", color="#586e86")
title(0.05, 0.438, "C    同一复合指令下，后腿承重先下降，躯干随后明显倾斜")
fig.text(
    0.05,
    0.399,
    "8014    /    now    /    世界 350    ·    只展示这一对轨迹    ·    横轴为放行后的秒数",
    color="#526981",
)
fig.text(0.755, 0.397, "●  coupled", color=A, weight="bold")
fig.text(0.88, 0.397, "●  peak", color=B, weight="bold")
lower = [fig.add_axes([0.116, 0.125, 0.325, 0.225]), fig.add_axes([0.60, 0.125, 0.325, 0.225])]
for arm, color in [("coupled", A), ("peak", B)]:
    with np.load(root / f"now-{arm}-8014-350-363.npz") as x:
        b = x["now_restart"][0]
        n = min(600, x["now_first"][0] + 1)
        f = x["now_fz"][: 10 * n, 0].astype(float)
        cf = np.r_[np.zeros((1, 4)), f.cumsum(0)]
        idx = np.arange(b + 1, n + 1)
        impulse = cf[10 * idx] - cf[10 * idx - 200]
        rear = 100 * impulse[:, 2:].sum(1) / impulse.sum(1)
        tilt = angles(x["now_pose"][b:n, 0])[0]
        for ax, y in zip(lower, [rear, tilt]):
            ax.plot((idx - b) * 0.02, y, color=color, lw=2.1)
            if n < 600:
                ax.scatter([(n - b) * 0.02], [y[-1]], color=color, s=44, zorder=5)
for i, ax in enumerate(lower):
    ax.grid(color=grid)
    ax.set_xlim(0, 4)
    ax.set_xticks(range(5))
    ax.set_ylim(0, 80 if i else 60)
    ax.set_ylabel("躯干倾角（度）" if i else "前 400 ms 后腿冲量占比（%）")
    ax.set_xlabel("放行后时间（秒）", labelpad=7)
    ax.axvline(3.08, color=A, lw=1, ls=":")
lower[1].text(0.28, 64, "coupled 在 +3.08 s 终止", color=A, fontsize=10.5)
fig.text(
    0.05,
    0.031,
    "B 图限于双方都走到放行后 2 秒的配对。C 图的滚动窗口只使用过去数据，首次终止后不绘制重置轨迹。",
    color="#526981",
    size=10.6,
)
fig.savefig(out / "comparison.png", dpi=145)
