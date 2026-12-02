"""Figures for the report, drawn from the files the analysis scripts wrote.

    uv run --group plots python -m loose_threads.figures runs/main/reports --out figures/
    uv run --group plots python -m loose_threads.figures runs/main/reports --runs runs/mech --out figures/

equal_fit.png: for each model and canary count, exposure of the secret against the canary party's test loss. Grey
lines are the owner's own model pulled back towards the start (one line per seed); coloured points are merged models
(consortium at each H, and pooled); hollow points are what another member computes by removing its own update.

errors.png (if errors.json is there, from `errors --json`): the consortium's extra loss over the pooled model, one row
per model and party, one column per grouping (character class, position in the line, position in the input window),
one bar per H (mean over seeds, with the sd).

update_norm.png (with --runs, from units run with train.py --log-update): does a fresh AdamW take oversized steps
at the start of every round? One panel per model and H; x is the step inside the round (1 = the first step after a
merge), y the L2 norm of that step's change in all weights. For each optimizer arm (reset, keep both moments, keep only
m, keep only v, reset with re-warm-up) a seed's curve is the mean over parties and rounds at each step; the line is the
mean over seeds and the band runs from the lowest to the highest seed. Rounds longer than 50 steps are binned on a
log scale so the first steps after a merge stay visible.
"""

import argparse
import glob
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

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


ARM_COLOURS = {
    "reset": "black",
    "keep both moments": "#1b9e77",
    "keep only m": "#d95f02",
    "keep only v": "#7570b3",
    "reset + re-warm-up": "#e7298a",
}
BIN_ABOVE = 50  # rounds longer than this are binned


def arm(args: dict) -> str:
    """Which optimizer arm a unit belongs to, from its train.py arguments (older result files lack the new keys)."""
    if args.get("rewarm"):
        return "reset + re-warm-up"
    if args.get("keep_opt"):
        return "keep both moments"
    if args.get("keep_only"):
        return f"keep only {args['keep_only']}"
    return "reset"


def step_bins(H: int) -> list[tuple[int, int]]:
    """(first, last) steps of each bin inside a round, 1-based. Every step its own bin up to BIN_ABOVE; beyond that
    about 20 log-spaced bins, so the first steps after a merge are not averaged away."""
    if H <= BIN_ABOVE:
        return [(s, s) for s in range(1, H + 1)]
    edges = sorted({round(H ** (i / 20)) for i in range(21)} | {1, H})  # last step of each bin; step 1 is alone
    return [(previous + 1, last) for previous, last in zip([0] + edges[:-1], edges)]


def update_norm_curves(results: list[dict]) -> dict[tuple[str, int, str], dict]:
    """{(arch, H, arm): {"x", "mean", "low", "high", "seeds"}} from result files with "update_norm".

    A seed's value at a bin is the mean of every party's update norm at those steps of every round. "mean" is over
    seeds, "low" and "high" the lowest and highest seed. x is the bin's middle step."""
    per_seed: dict[tuple[str, int, str], list[list[float]]] = {}
    for r in results:
        a = r["args"]
        if "update_norm" not in r or a.get("kind") != "consortium":
            continue
        H = a["H"]
        bins = step_bins(H)
        curve = []
        for first, last in bins:
            values = [x for party in r["update_norm"] for i, x in enumerate(party) if first <= i % H + 1 <= last]
            curve.append(statistics.mean(values))
        per_seed.setdefault((a["arch"], H, arm(a)), []).append(curve)
    out = {}
    for key, curves in per_seed.items():
        bins = step_bins(key[1])
        out[key] = {
            "x": [(first + last) / 2 for first, last in bins],
            "mean": [statistics.mean(c[i] for c in curves) for i in range(len(bins))],
            "low": [min(c[i] for c in curves) for i in range(len(bins))],
            "high": [max(c[i] for c in curves) for i in range(len(bins))],
            "seeds": len(curves),
        }
    return out


def update_norm_figure(curves: dict[tuple[str, int, str], dict], path: str) -> None:
    archs = sorted({a for a, _, _ in curves})
    hs = sorted({h for _, h, _ in curves})
    fig, axes = plt.subplots(len(archs), len(hs), figsize=(3.6 * len(hs), 2.8 * len(archs)), squeeze=False)
    for i, arch in enumerate(archs):
        for j, H in enumerate(hs):
            ax = axes[i][j]
            for name, colour in ARM_COLOURS.items():
                c = curves.get((arch, H, name))
                if c is None:
                    continue
                ax.fill_between(c["x"], c["low"], c["high"], color=colour, alpha=0.2, lw=0)
                ax.plot(c["x"], c["mean"], color=colour, lw=1.4, marker="o" if H <= BIN_ABOVE else None, ms=2.5)
            if H > BIN_ABOVE:
                ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{ARCH_NAMES.get(arch, arch)}, merge every {H} steps", fontsize=9)
            ax.set_xlabel("step inside the round (1 = just after a merge)", fontsize=8)
            ax.set_ylabel("update size, L2 norm\n(log scale; higher = bigger step)", fontsize=8)
            plain = ticker.FuncFormatter(lambda v, _: f"{v:g}")  # 0.02, not 2e-02 or 2x10^-2
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_locator(ticker.LogLocator(subs=(2, 3, 5)))
            ax.yaxis.set_minor_formatter(plain)
            if H > BIN_ABOVE:
                ax.xaxis.set_major_formatter(plain)
                ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            else:  # step 1, the first step after a merge, always gets a tick
                every = 1 if H <= 10 else max(1, H // 5)
                ax.set_xticks([1] + list(range(every if every > 1 else 2, H + 1, every)))
            ax.tick_params(which="both", labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
    present = {name for _, _, name in curves}
    handles = [plt.Line2D([], [], color=c, lw=1.4, label=n) for n, c in ARM_COLOURS.items() if n in present]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def load_results(run_dir: str) -> list[dict]:
    results = []
    for path in sorted(glob.glob(os.path.join(run_dir, "results", "*.json"))):
        with open(path) as f:
            results.append(json.load(f))
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("reports")
    p.add_argument("--out", default="figures")
    p.add_argument(
        "--runs", help="a run directory whose units logged update sizes (--log-update): draw update_norm.png"
    )
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    equal_fit = os.path.join(a.reports, "equal_fit.json")
    if os.path.exists(equal_fit) or not a.runs:
        with open(equal_fit) as f:
            equal_fit_figure(json.load(f), os.path.join(a.out, "equal_fit.png"))
        print("wrote", os.path.join(a.out, "equal_fit.png"))
    errors_json = os.path.join(a.reports, "errors.json")
    if os.path.exists(errors_json):
        with open(errors_json) as f:
            errors_figure(json.load(f), os.path.join(a.out, "errors.png"))
        print("wrote", os.path.join(a.out, "errors.png"))
    if a.runs:
        curves = update_norm_curves(load_results(a.runs))
        if not curves:
            raise SystemExit(f"no consortium results with update_norm in {a.runs} (run train.py with --log-update)")
        update_norm_figure(curves, os.path.join(a.out, "update_norm.png"))
        print("wrote", os.path.join(a.out, "update_norm.png"))


if __name__ == "__main__":
    main()
