"""Cost vs pooled for the optimizer-mechanism runs (K1 learning-rate sweep, re-warm-up, keep one Adam moment), and
the size of the first update of a round against the later ones.

    python -m loose_threads.score_mech runs/s0 runs/main > score_s0.txt

Cost = mean over parties of (consortium - pooled) / pooled test loss, against the pooled transformer of the same seed
in the main grid (tuned lr); a seed run twice is averaged first, so n counts seeds. Update size (units run with --log-update): per party, the mean over rounds of the first
step's update norm divided by the mean of steps 5-10 of the same round (H=10: rounds 50 onward, past the warm-up).
"""

import argparse
import glob
import json
import os
import statistics


def arm(a: dict) -> str:
    if a.get("keep_opt"):
        return "keep"
    if a.get("keep_only"):
        return "keep-" + a["keep_only"]
    if a.get("rewarm"):
        return f"rewarm{a['rewarm']}"
    return "reset"


def first_step_ratio(norms: list[float], H: int) -> float:
    first_round = 50 if H == 10 else 1
    rounds = range(first_round, len(norms) // H)
    first = statistics.mean(norms[r * H] for r in rounds)
    later = statistics.mean(statistics.mean(norms[r * H + 4 : r * H + 10]) for r in rounds)
    return first / later


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("run_dir", help="the mechanism runs (consortium transformer units)")
    p.add_argument("main_dir", help="the main grid, for the pooled reference")
    a = p.parse_args(argv)
    run_dir, main_dir = a.run_dir, a.main_dir
    pooled = {}
    for path in glob.glob(os.path.join(main_dir, "results", "pooled-tf-s*-k0-lr*.json")):
        with open(path) as f:
            r = json.load(f)
        if r["args"]["small"] in (None, -1) and not r["args"]["mixed"]:
            pooled[r["args"]["seed"]] = r["test"]
    rows = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "results", "consortium-tf-*.json"))):
        with open(path) as f:
            r = json.load(f)
        a = r["args"]
        cost = 100 * statistics.mean((c - p) / p for c, p in zip(r["test"], pooled[a["seed"]]))
        ratio = statistics.mean(first_step_ratio(u, a["H"]) for u in r["update_norm"]) if "update_norm" in r else None
        rows.setdefault((a["H"], a["lr"], arm(a)), []).append((a["seed"], cost, ratio))
    print("| H | lr | arm | cost vs pooled (%) | seeds | first step / steps 5-10 |")
    print("|---|---|---|---|---|---|")
    for (H, lr, name), v in sorted(rows.items()):
        by_seed = {}  # a seed run twice (the sweep unit and the one logging update sizes) counts once
        for seed, c, _ in v:
            by_seed.setdefault(seed, []).append(c)
        costs = [statistics.mean(cs) for cs in by_seed.values()]
        spread = f" ± {statistics.stdev(costs):.1f}" if len(costs) > 1 else ""
        ratios = [x for _, _, x in v if x is not None]
        ratio = f"{statistics.mean(ratios):.2f}" if ratios else "-"
        seeds = ",".join(str(s) for s in sorted(by_seed))
        print(f"| {H} | {lr:g} | {name} | {statistics.mean(costs):.1f}{spread} | {seeds} | {ratio} |")


if __name__ == "__main__":
    main()
