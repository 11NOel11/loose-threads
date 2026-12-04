"""Figures 1 and 2 of the report, read from raw unit JSONs only.

    uv run --group plots python scripts/report/fig_gap.py runs docs/figures > docs/tables/fig_gap.txt

Inputs: <root>/s1/results (written by `loose_threads.run ... --out runs/s1`) (S1, 219 units), <root>/s2/results (S2, 72 units). Transformer, 3 parties, 3000 steps, k=0,
seeds 0-2. Cost = mean over parties of (consortium - pooled)/pooled test loss, per seed, against the pooled
transformer of the same seed at its own best lr (0.00785, picked by validation in S1). An arm's best lr = the lr with
the lowest 3-seed mean validation loss. Prints every plotted value so the report can cite it.
"""

import glob
import json
import os
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

root, out = sys.argv[1], sys.argv[2]
U = []
for sub in ("s1", "s2"):
    for p in glob.glob(os.path.join(root, sub, "results", "*.json")):
        with open(p) as f:
            r = json.load(f)
        r["args"]["small"] = -1 if r["args"]["small"] is None else r["args"]["small"]
        U.append(r)


def arm(a):
    if a.get("avg_opt"):
        return "avg"
    if a.get("keep_only"):
        return "keep-" + a["keep_only"]
    if a.get("keep_opt"):
        return "keep"
    return f"rewarm{a['rewarm']}" if a.get("rewarm") else "reset"


def grp(kind, H=None, mixed=False, name=None):
    g = {}
    for r in U:
        a = r["args"]
        if a["kind"] != kind or a["arch"] != "tf" or a["small"] != -1 or a.get("warmup", 100) != 100:
            continue
        if kind == "consortium" and (a["H"] != H or a["mixed"] != mixed or arm(a) != name):
            continue
        g.setdefault(a["lr"], {})[a["seed"]] = r
    return g


def best(g):
    return min(g, key=lambda lr: st.mean(st.mean(r["val"]) for r in g[lr].values()))


pool = grp("pooled")
ref = pool[best(pool)]
print("pooled best lr", best(pool))


def costs(g, lr):
    return [100 * st.mean((c - p) / p for c, p in zip(g[lr][s]["test"], ref[s]["test"])) for s in sorted(g[lr])]


def cell(H, mixed, name, lr=None):
    g = grp("consortium", H, mixed, name)
    lr = best(g) if lr is None else lr
    v = costs(g, lr)
    return st.mean(v), st.stdev(v), lr


# Figure 1: the gap to pooled, step by step
steps10 = [
    ("reset, pooled model's lr", cell(10, False, "reset", 0.00785), "grey"),
    ("reset, its own best lr", cell(10, False, "reset"), "fix"),
    ("reset + 10-step lr ramp", cell(10, False, "rewarm10"), "fix"),
    ("keep each party's Adam state", cell(10, False, "keep"), "fix"),
    ("average the Adam state", cell(10, False, "avg"), "fix"),
    ("average, mixed data", cell(10, True, "avg"), "ref"),
]
steps500 = [
    ("reset, its own best lr", cell(500, False, "reset"), "grey"),
    ("keep each party's Adam state", cell(500, False, "keep"), "fix"),
    ("average the Adam state*", cell(500, False, "avg"), "fix"),
    ("average, mixed data*", cell(500, True, "avg"), "ref"),
]
for H, steps in ((10, steps10), (500, steps500)):
    for lab, (m, s, lr), _ in steps:
        print(f"H={H} {lab}: {m:.1f} ± {s:.1f} (lr {lr:g})")

FIX, GREY, REF = "#c0392b", "#9a9a9a", "#d9d9d9"
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fig, axes = plt.subplots(2, 1, figsize=(5.6, 3.6), gridspec_kw={"height_ratios": [6, 4]}, sharex=True)
for ax, H, steps in ((axes[0], 10, steps10), (axes[1], 500, steps500)):
    y = list(range(len(steps)))[::-1]
    for yi, (lab, (m, s, _), kind) in zip(y, steps):
        c = {"fix": FIX, "grey": GREY, "ref": REF}[kind]
        ax.barh(yi, m, color=c, height=0.62, edgecolor="none")
        ax.errorbar(m, yi, xerr=s, color="black", lw=0.7, capsize=2)
        ax.text(m + s + 0.6, yi, f"{m:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for lab, _, _ in steps], fontsize=8)
    ax.set_xlim(0, 30)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"merge every {H} steps", fontsize=9, loc="left")
axes[1].set_xlabel("test loss above the pooled model (%), lower is better")
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_gap.pdf"))
fig.savefig(os.path.join(out, "fig_gap.png"), dpi=200)

# Figure 2: cost against learning rate, H=10, heterogeneous
fig, ax = plt.subplots(figsize=(3.5, 2.6))
style = {
    "reset": (GREY, "reset"),
    "rewarm10": ("#7f8c8d", "10-step ramp"),
    "keep": ("#e67e73", "keep Adam state"),
    "avg": (FIX, "average Adam state"),
}
for name, (c, lab) in style.items():
    g = grp("consortium", 10, False, name)
    lrs = sorted(g)
    ms = [st.mean(costs(g, lr)) for lr in lrs]
    sd = [st.stdev(costs(g, lr)) for lr in lrs]
    ax.errorbar(lrs, ms, yerr=sd, color=c, lw=1.4, marker="o", ms=3, capsize=1.5, elinewidth=0.6, label=lab)
    b = best(g)
    ax.plot([b], [st.mean(costs(g, b))], marker="o", ms=7, mfc="none", mec="black", mew=0.8)
    print(f"fig2 {name}: " + ", ".join(f"{lr:g}:{m:.1f}" for lr, m in zip(lrs, ms)))
ax.set_xscale("log")
ax.set_xticks([0.0025, 0.005, 0.01])
ax.set_xticklabels(["0.0025", "0.005", "0.01"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("peak learning rate (log scale)")
ax.set_ylabel("test loss above pooled (%)")
ax.set_ylim(0, 31)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=2, columnspacing=1)
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_lr.pdf"))
fig.savefig(os.path.join(out, "fig_lr.png"), dpi=200)
