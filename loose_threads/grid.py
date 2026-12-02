"""The unit lists: learning-rate tuning first, then the main grid with the tuned settings.

Each line is the argument list of one `python -m loose_threads.train` unit. Units that already have a result are
skipped by train.py, so a list can be re-run safely.

    python -m loose_threads.grid tune > tune.txt              # 20 trials per model
    python -m loose_threads.grid best runs/tune > tuned.json  # pick each model's best trial
    python -m loose_threads.grid main tuned.json > main.txt   # the proposal's grid, 300 units
    python -m loose_threads.grid followup tuned.json > followup.txt   # canary runs with the stronger controls
    python -m loose_threads.grid optstate tuned.json > optstate.txt   # kept optimizer state with canaries
    python -m loose_threads.grid k1 tuned.json > k1.txt       # kill test K1: lr sweep and re-warm-up, 29 units
    python -m loose_threads.grid mech tuned.json > mech.txt   # which Adam moment the reset cost comes from, 25 units
    python -m loose_threads.grid beta2 tuned.json > beta2.txt # robustness: the reset cost with beta2 = 0.95, 9 units

Tuning (issue #5): every model gets 20 trials, each a pooled model trained on all three parties (one training run
per trial), scored by its mean validation loss over the parties (per character, so the subword transformer is
comparable). The pooled model is the reference every
consortium is compared with. The neural models try 20 peak learning rates spaced evenly in log scale from 1e-4 to
1e-2; the n-gram tries orders 1 to 10 with add-k smoothing 0.001 or 0.01. Test text is never used.
"""

import glob
import json
import os
import statistics
import sys

import numpy as np

H_VALUES = [10, 50, 200, 500]
K_VALUES = [0, 10, 100]
SMALL = 2  # the party cut to a tenth in the unequal-size setting
SEEDS = [0, 1, 2]
LRS = [float(f"{x:.3g}") for x in np.geomspace(1e-4, 1e-2, 20)]
NGRAM_TRIALS = [(order, d) for order in range(3, 9) for d in (0.5, 0.75, 0.9, 1.0)]  # the grid of #45


def tune_units() -> list[str]:
    out = [f"--kind pooled --arch {arch} --lr {lr:g} --no-ckpt" for arch in ("lstm", "tf", "tf-bpe") for lr in LRS]
    out += [f"--kind pooled --arch ngram --order {o} --discount {d:g}" for o, d in NGRAM_TRIALS]
    return out


def best(run_dir: str) -> dict:
    """The trial with the lowest mean validation loss, per model."""
    trials = {}
    for path in glob.glob(os.path.join(run_dir, "results", "*.json")):
        with open(path) as f:
            r = json.load(f)
        a = r["args"]
        setting = {"lr": a["lr"]} if a["arch"] != "ngram" else {"order": a["order"], "discount": a["discount"]}
        trials.setdefault(a["arch"], []).append((statistics.mean(r["val"]), setting))
    return {
        arch: {**min(ts, key=lambda t: t[0])[1], "val": min(ts, key=lambda t: t[0])[0], "trials": len(ts)}
        for arch, ts in sorted(trials.items())
    }


def settings_args(arch: str, tuned: dict) -> str:
    t = tuned[arch]
    return f"--order {t['order']} --discount {t['discount']:g}" if arch == "ngram" else f"--lr {t['lr']:g}"


def main_units(tuned: dict, archs=("lstm", "tf", "tf-bpe", "ngram"), seeds=SEEDS) -> list[str]:
    out = []
    for arch in archs:
        for seed in seeds:
            base = f"--arch {arch} --seed {seed} {settings_args(arch, tuned)}"
            out += [f"--kind local --party 0 --k {k} {base}" for k in K_VALUES]
            out += [f"--kind local --party {p} {base}" for p in (1, 2)]
            out += [f"--kind local --party {SMALL} --small {SMALL} {base}"]
            out += [f"--kind pooled --k {k} {base}" for k in K_VALUES]
            out += [f"--kind pooled --small {SMALL} {base}"]
            if arch != "ngram":
                out += [f"--kind consortium --H {h} --k {k} {base}" for h in H_VALUES for k in K_VALUES]
                out += [f"--kind consortium --H {h} --small {SMALL} {base}" for h in H_VALUES]
                out += [f"--kind consortium --H {h} --mixed {base}" for h in H_VALUES]
    return out


def followup_units(tuned: dict, archs=("lstm", "tf"), seeds=SEEDS) -> list[str]:
    """The canary runs again, for the stronger controls: the owner alone scored every 100 steps (early stopping),
    and every consortium scored at steps 1000, 2000 and 3000 (merges and members' views mid-training)."""
    out = []
    for arch in archs:
        for seed in seeds:
            base = f"--arch {arch} --seed {seed} {settings_args(arch, tuned)}"
            out += [f"--kind local --party 0 --k {k} --track-every 100 {base}" for k in (10, 100)]
            out += [f"--kind consortium --H {h} --k {k} {base}" for h in H_VALUES for k in (10, 100)]
    return out


def optstate_units(tuned: dict, archs=("lstm", "tf", "tf-bpe"), seeds=SEEDS) -> list[str]:
    """Every consortium setting of the main grid again with each party keeping its optimizer across merges
    (--keep-opt), so quality, canary exposure, the equal-fit controls and members' views can be compared with the
    reset runs of the main grid seed by seed. The subword model also gets the owner-alone runs tracked every 100
    steps, which the follow-up grid gave only the LSTM and the character transformer."""
    out = []
    for arch in archs:
        for seed in seeds:
            base = f"--arch {arch} --seed {seed} {settings_args(arch, tuned)}"
            keep = f"--keep-opt {base}"
            out += [f"--kind consortium --H {h} --k {k} {keep}" for h in H_VALUES for k in K_VALUES]
            out += [f"--kind consortium --H {h} --small {SMALL} {keep}" for h in H_VALUES]
            out += [f"--kind consortium --H {h} --mixed {keep}" for h in H_VALUES]
            if arch == "tf-bpe":
                out += [f"--kind local --party 0 --k {k} --track-every 100 {base}" for k in (10, 100)]
    return out


def k1_units(tuned: dict, H: int = 10, seeds=SEEDS) -> list[str]:
    """Kill test K1 (wiki plans/2026-11-25-scale-plan.md): is the reset penalty only a learning rate tuned on the
    pooled model, whose AdamW is never reset? The character transformer at H=10, no canary: reset and kept optimizers
    over the top half of the tuning grid (seed 0), and the tuned lr with the warm-up restarted over the first 2, 5 or
    10 steps of every round (3 seeds)."""
    lr = tuned["tf"]["lr"]
    base = f"--kind consortium --arch tf --H {H} --k 0"
    out = [f"{base} --seed 0 --lr {x:g}{keep}" for x in LRS[10:] for keep in ("", " --keep-opt")]
    out += [f"{base} --seed {s} --lr {lr:g} --rewarm {rw}" for rw in (2, 5, 10) for s in seeds]
    return out


def mech_units(tuned: dict, seeds=SEEDS) -> list[str]:
    """Which part of Adam's state the reset cost comes from: the character transformer, no canary, H=10 and H=500,
    each party keeping only the first moment (--keep-only m) or only the second (--keep-only v), next to the reset
    and fully kept optimizers, all recording the size of every update (--log-update); plus one re-warmed unit for
    the update-size figure."""
    base = f"--kind consortium --arch tf --k 0 {settings_args('tf', tuned)} --log-update"
    arms = ("", " --keep-opt", " --keep-only m", " --keep-only v")
    out = [f"{base} --H {h} --seed {s}{arm}" for h in (10, 500) for arm in arms for s in seeds]
    out.append(f"{base} --H 10 --seed 0 --rewarm 10")
    return out


def beta2_units(tuned: dict, beta2: float = 0.95, H: int = 10, seeds=SEEDS) -> list[str]:
    """Robustness (#59): does the reset cost survive a smaller beta2? The character transformer at H=10, no canary,
    reset and kept optimizers, plus the pooled model at the same beta2, so its cost vs pooled compares like with like.
    """
    base = f"--arch tf --k 0 {settings_args('tf', tuned)} --beta2 {beta2:g}"
    out = [f"--kind consortium --H {H} --seed {s} {base}{keep}" for keep in ("", " --keep-opt") for s in seeds]
    out += [f"--kind pooled --seed {s} {base}" for s in seeds]
    return out


def cli(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    if cmd == "tune":
        print("\n".join(tune_units()))
    elif cmd == "best":
        print(json.dumps(best(argv[1]), indent=2))
    elif cmd == "followup":
        with open(argv[1]) as f:
            print("\n".join(followup_units(json.load(f))))
    elif cmd == "optstate":
        with open(argv[1]) as f:
            print("\n".join(optstate_units(json.load(f))))
    elif cmd == "mech":
        with open(argv[1]) as f:
            print("\n".join(mech_units(json.load(f))))
    elif cmd == "beta2":
        with open(argv[1]) as f:
            print("\n".join(beta2_units(json.load(f))))
    elif cmd == "k1":
        with open(argv[1]) as f:
            print("\n".join(k1_units(json.load(f))))
    elif cmd == "main":
        with open(argv[1]) as f:
            print("\n".join(main_units(json.load(f))))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    cli(sys.argv[1:])
