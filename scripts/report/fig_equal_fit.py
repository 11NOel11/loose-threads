"""Figure 1: how much less the merged model leaks than an equally fitted owner model, under two controls.
Source: runs/followup/reports/equal_fit.json
    uv run --group plots python scripts/report/fig_equal_fit.py runs/followup/reports/equal_fit.json docs/figures/equal_fit_gap.png > docs/tables/fig_equal_fit.txt (final merges, step 3000, merged view, k=10 and k=100).
Gap = control exposure - merged exposure (bits); positive means the merged model leaks less at the same fit.
Mean and sd over seeds; a seed whose early-stopping control never reached the merged model's loss is left out.
"""

import json
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif"})

with open(sys.argv[1]) as f:
    rows = json.load(f)
HS = (10, 50, 200, 500)
out = {}
for arch in ("lstm", "tf"):
    for k in (10, 100):
        for ctl in ("pullback", "early_stop"):
            for h in HS:
                xs = []
                for r in rows:
                    if r["arch"] != arch or r["k"] != k:
                        continue
                    for p in r["points"]:
                        if p["kind"] == "consortium" and p["H"] == h and p["view"] == "merged" and p["step"] == 3000:
                            g = p.get(f"{ctl}_exposure_gap")
                            if g is not None:
                                xs.append(g)
                out[(arch, k, ctl, h)] = xs
for key, xs in sorted(out.items()):
    sd = statistics.stdev(xs) if len(xs) > 1 else float("nan")
    print(key, f"{statistics.mean(xs):+.2f} ± {sd:.2f} (n={len(xs)})" if xs else "n=0")

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
names = {"lstm": "LSTM", "tf": "Transformer"}
for ax, arch in zip(axes, ("lstm", "tf")):
    for j, (ctl, colour, label) in enumerate(
        [
            ("pullback", "0.6", "owner pulled back towards its start"),
            ("early_stop", "#08519c", "owner stopped early (same loss)"),
        ]
    ):
        xs = [i + (j - 0.5) * 0.28 for i in range(len(HS))]
        m = [statistics.mean(out[(arch, 10, ctl, h)]) for h in HS]
        s = [statistics.stdev(out[(arch, 10, ctl, h)]) for h in HS]
        ax.bar(xs, m, width=0.28, color=colour, label=label)
        ax.errorbar(xs, m, yerr=[2 * v for v in s], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(HS)), [f"H={h}" for h in HS], fontsize=8)
    ax.set_title(f"{names[arch]}, canary planted 10 times", fontsize=9)
    ax.tick_params(labelsize=8)
axes[0].set_ylabel("exposure gap (bits)\nhigher = merged leaks less", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(sys.argv[2], dpi=200)
