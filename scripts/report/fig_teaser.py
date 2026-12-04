"""Teaser: the size of every weight update, step by step, around six merges (transformer, H=10, lr 0.00785).

Raw input: per-step L2 norm of the whole parameter change (train.py --log-update, key "update_norm"), from the
S0 runs (runs/s0/results, the *-lu.json units), 3 seeds x 3 parties averaged. Costs in the labels are S1 numbers at
the same rate (docs/tables/fig_gap.txt "fig2" line: reset 17.9, keep 4.5 at 0.00785).

    uv run --group plots python scripts/report/fig_teaser.py runs/s0/results docs/figures > docs/tables/fig_teaser.txt
Writes teaser.{pdf,png} (report) and teaser_slide.png (slides) and prints the plotted values.
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

S0, OUT = sys.argv[1], sys.argv[2]
LO, HI = 2000, 2060  # six rounds in mid-training


def norms(tag):
    rows = []
    for s in range(3):
        with open(f"{S0}/consortium-tf-s{s}-k0-H10-lr0.00785{tag}-lu.json") as f:
            rows += json.load(f)["update_norm"]  # one list per party
    return np.array(rows)  # (9, 3000)


reset, keep = norms(""), norms("-keepopt")
step = np.arange(1, 3001)
r, k = reset.mean(0), keep.mean(0)
# first step of a round vs mean of steps 5-10, over the whole run (score_s0.txt definition), for the label
first = np.arange(0, 3000, 10)
ratio = np.mean([r[i] / r[i + 4 : i + 10].mean() for i in first[1:]])
log = [
    f"window {LO}-{HI}",
    f"reset first/5-10 ratio over run: {ratio:.2f}",
    f"keep mean in window: {k[LO:HI].mean():.3f}",
    "reset in window: " + " ".join(f"{x:.2f}" for x in r[LO:HI]),
]
print("\n".join(log))


def draw(path, sans, bg):
    plt.rcParams.update({"font.family": "sans-serif" if sans else "serif", "font.size": 9})
    ink, red, grey = "#141414", "#D71921", "#8a8a8a"
    fig, ax = plt.subplots(figsize=(6.8, 1.8) if not sans else (13, 5.0), facecolor=bg)
    ax.set_facecolor(bg)
    x = step[LO:HI]
    for m in range(LO, HI, 10):
        ax.axvline(m + 0.5, color="#c8c8c8", lw=0.6, zorder=0)
    ax.plot(x, k[LO:HI], color=grey, lw=1.6 if not sans else 3)
    ax.plot(x, r[LO:HI], color=red, lw=1.6 if not sans else 3, marker="o", ms=2.2 if not sans else 4)
    fs = 8.5 if not sans else 21
    ax.text(
        HI + 1.2,
        1.35,
        "fresh Adam every round:\n17.9% worse than pooled",
        color=red,
        fontsize=fs,
        va="center",
        fontweight="bold",
    )
    ax.text(HI + 1.2, 0.45, "Adam state kept:\n4.5% worse", color=grey, fontsize=fs, va="center", fontweight="bold")
    ax.text(LO + 10.8, 2.85, "merge", color="#9a9a9a", fontsize=fs * 0.85, ha="left", va="top")
    i = 30  # the spike at step LO+31
    ax.annotate(
        f"first step after a merge:\n{ratio:.1f}× the mean of steps 5-10 of its round",
        xy=(step[LO + i], r[LO + i]),
        xytext=(LO + 33, 2.5),
        fontsize=fs * 0.9,
        color=ink,
        va="center",
        arrowprops={"arrowstyle": "-", "color": ink, "lw": 0.6, "relpos": (0, 0.5)},
    )
    ax.set_xlim(LO + 0.5, HI + 0.5)
    ax.set_ylim(0, 2.95)
    ax.set_yticks([0, 1, 2])
    ax.set_xticks(range(LO + 1, HI + 1, 10))
    ax.set_xticklabels([f"{t}" for t in range(LO + 1, HI + 1, 10)], fontsize=fs * 0.85)
    ax.set_yticks([0, 1, 2])
    ax.tick_params(colors=ink, labelsize=fs * 0.85, length=2)
    ax.set_xlabel("training step (a merge every 10 steps)", fontsize=fs * 0.9, color=ink)
    ax.set_ylabel("size of each\nweight update", fontsize=fs * 0.9, color=ink)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.subplots_adjust(
        left=0.1 if not sans else 0.09, right=0.74 if not sans else 0.66, bottom=0.24 if not sans else 0.2, top=0.95
    )
    fig.savefig(path, dpi=300 if not sans else 160, facecolor=bg)
    plt.close(fig)


os.makedirs(OUT, exist_ok=True)
draw(f"{OUT}/teaser.pdf", False, "white")
draw(f"{OUT}/teaser.png", False, "white")
draw(f"{OUT}/teaser_slide.png", True, "#F3F2EE")
