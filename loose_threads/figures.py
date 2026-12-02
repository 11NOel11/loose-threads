"""Figures for the report, drawn from the files the analysis scripts wrote.

    uv run --group plots python -m loose_threads.figures runs/main/reports --out figures/

equal_fit.png: for each model and canary count, exposure of the secret against the canary party's test loss. Grey
lines are the owner's own model pulled back towards the start (one line per seed); coloured points are merged models
(consortium at each H, and pooled); hollow points are what another member computes by removing its own update.

errors.png (if errors.json is there, from `errors --json`): the consortium's extra loss over the pooled model, one row
per model and party, one column per grouping (character class, position in the line, position in the input window),
one bar per H (mean over seeds, with the sd).
"""

import argparse
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

H_COLOURS = {10: "#08519c", 50: "#3182bd", 200: "#6baed6", 500: "#9ecae1"}
ARCH_NAMES = {"lstm": "LSTM", "tf": "Transformer"}


def equal_fit_figure(rows: list[dict], path: str) -> None:
    archs = sorted({r["arch"] for r in rows})
    ks = sorted({r["k"] for r in rows})
    fig, axes = plt.subplots(len(archs), len(ks), figsize=(3.4 * len(ks), 2.9 * len(archs)), squeeze=False)
    for i, arch in enumerate(archs):
        for j, k in enumerate(ks):
            ax = axes[i][j]
            for r in (r for r in rows if r["arch"] == arch and r["k"] == k):
                curve = sorted(r["curve"], key=lambda p: p["lam"])
                ax.plot([p["owner_test"] for p in curve], [p["exposure"] for p in curve], color="0.6", lw=1, zorder=1)
                final = max((p.get("step") or 0 for p in r["points"]), default=0)
                for p in r["points"]:
                    if (p.get("step") or 0) != final:  # mid-training merges are analysed separately
                        continue
                    colour = "black" if p["kind"] == "pooled" else H_COLOURS.get(p["H"], "C3")
                    marker = "s" if p["kind"] == "pooled" else "o"
                    face = colour if p["view"] == "merged" else "none"
                    ax.scatter(p["owner_test"], p["exposure"], s=22, marker=marker, facecolors=face, edgecolors=colour)
            ax.set_title(f"{ARCH_NAMES.get(arch, arch)}, canary x{k}", fontsize=9)
            ax.set_xlabel("canary party's test loss (nats/char)", fontsize=8)
            ax.set_ylabel("exposure (bits)", fontsize=8)
            ax.set_ylim(-0.5, 20.5)
            ax.tick_params(labelsize=7)
            losses = [
                p["owner_test"]
                for r in rows
                if r["arch"] == arch
                for p in r["points"]
                if (p.get("step") or 0) == max(q.get("step") or 0 for q in r["points"])
            ]
            if losses:  # the merged models sit in a narrow range of loss; show it with some of the curve around it
                ax.set_xlim(max(losses) + 0.8, min(losses) - 0.1)
            else:
                ax.invert_xaxis()  # better fit to the right
    handles = [plt.Line2D([], [], color="0.6", label="owner pulled back (one line per seed)")]
    handles += [plt.Line2D([], [], ls="", marker="o", color=c, label=f"merged, H={h}") for h, c in H_COLOURS.items()]
    handles += [plt.Line2D([], [], ls="", marker="s", color="black", label="pooled")]
    handles += [plt.Line2D([], [], ls="", marker="o", mfc="none", color="0.3", label="another member's view")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


AXIS_TITLES = {"class": "character class", "position": "position in the line", "window": "position in the window"}


def errors_figure(rows: list[dict], path: str) -> None:
    from .errors import CLASS_NAMES, POSITION_NAMES, WINDOW_NAMES

    order = {"class": CLASS_NAMES, "position": POSITION_NAMES, "window": WINDOW_NAMES}
    panels = sorted({(r["arch"], r["party"]) for r in rows})
    axes_used = [a for a in order if any(r["axis"] == a for r in rows)]
    hs = sorted({r["H"] for r in rows})
    fig, axes = plt.subplots(
        len(panels), len(axes_used), figsize=(3.6 * len(axes_used), 2.2 * len(panels)), squeeze=False
    )
    width = 0.8 / len(hs)
    for i, (arch, party) in enumerate(panels):
        for j, axis in enumerate(axes_used):
            ax = axes[i][j]
            names = order[axis]
            for k, h in enumerate(hs):
                cells = {
                    r["group"]: r["extra"]
                    for r in rows
                    if (r["arch"], r["party"], r["axis"], r["H"]) == (arch, party, axis, h)
                }
                xs = [n for n in range(len(names)) if names[n] in cells]
                means = [statistics.mean(cells[names[n]]) for n in xs]
                sds = [statistics.stdev(cells[names[n]]) if len(cells[names[n]]) > 1 else 0 for n in xs]
                ax.bar(
                    [x + (k - (len(hs) - 1) / 2) * width for x in xs],
                    means,
                    width,
                    yerr=sds,
                    capsize=1.5,
                    color=H_COLOURS.get(h, "C3"),
                    error_kw={"lw": 0.6},
                    label=f"H={h}",
                )
            ax.axhline(0, color="0.4", lw=0.6)
            ax.set_xticks(range(len(names)), names, fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.set_title(f"{ARCH_NAMES.get(arch, arch)}, {party}: {AXIS_TITLES[axis]}", fontsize=8)
            if j == 0:
                ax.set_ylabel("extra loss vs pooled\n(nats/char)", fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=H_COLOURS.get(h, "C3"), label=f"consortium, H={h}") for h in hs]
    fig.legend(handles=handles, loc="lower center", ncol=len(hs), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("reports")
    p.add_argument("--out", default="figures")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.reports, "equal_fit.json")) as f:
        equal_fit_figure(json.load(f), os.path.join(a.out, "equal_fit.png"))
    print("wrote", os.path.join(a.out, "equal_fit.png"))
    errors_json = os.path.join(a.reports, "errors.json")
    if os.path.exists(errors_json):
        with open(errors_json) as f:
            errors_figure(json.load(f), os.path.join(a.out, "errors.png"))
        print("wrote", os.path.join(a.out, "errors.png"))


if __name__ == "__main__":
    main()
