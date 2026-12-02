"""Table 1 (test loss per party, local / pooled / consortium) and the --keep-opt comparison, from unit results.

    python -m loose_threads.table1 runs/main runs/keepopt table1.json > table1.md
Every number: mean and sd over seeds of the per-seed value. Cost = (consortium - pooled) / pooled, mean over parties,
computed per seed against the pooled unit of the same seed (as score.py does).
"""

import json
import statistics
import sys

from .score import H_VALUES, load

ARCHS = ("ngram", "lstm", "tf", "tf-bpe")


def ms(xs):
    return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else float("nan"), len(xs))


def cost(test, ref):
    """Mean over parties of (consortium - pooled) / pooled."""
    return statistics.mean((t - r) / r for t, r in zip(test, ref))


def main(argv=None):
    main_dir, keep_dir, json_out = (sys.argv[1:] if argv is None else argv)[:3]
    units = [u for u in load(main_dir) if u["k"] == 0 and u["small"] == -1]
    out = {"table1": {}, "keepopt": {}}
    print("## Table 1: test loss (nats/char), mean ± sd over seeds\n")
    print("| model | setting | python | gutenberg | legal | mean |\n|---|---|---|---|---|---|")
    for arch in ARCHS:
        rows = [("local", {"kind": "local", "mixed": False})]
        rows += [("pooled", {"kind": "pooled", "mixed": False})]
        rows += [(f"consortium H={h}", {"kind": "consortium", "H": h, "mixed": False}) for h in H_VALUES]
        for name, want in rows:
            sel = [u for u in units if u["arch"] == arch and all(u[k] == v for k, v in want.items())]
            if not sel:
                continue
            seeds = sorted({u["seed"] for u in sel})
            per_party = []
            for p in range(3):
                if want["kind"] == "local":
                    xs = [u["test"][p] for u in sel if u["party"] == p]
                else:
                    xs = [u["test"][p] for u in sel]
                per_party.append(ms(xs))
            means = []
            for s in seeds:
                if want["kind"] == "local":
                    vals = [u["test"][u["party"]] for u in sel if u["seed"] == s]
                else:
                    vals = next(u["test"] for u in sel if u["seed"] == s)
                if len(vals) == 3:
                    means.append(statistics.mean(vals))
            m = ms(means)
            out["table1"][f"{arch}|{name}"] = {"per_party": per_party, "mean": m, "seeds": seeds}
            cells = " | ".join(f"{x[0]:.3f} ± {x[1]:.3f}" for x in per_party)
            print(f"| {arch} | {name} | {cells} | {m[0]:.3f} ± {m[1]:.3f} (n={m[2]}) |")

    # --keep-opt: cost vs pooled with and without the optimizer reset, same seeds.
    keep = [u for u in load(keep_dir) if u["kind"] == "consortium"]
    print("\n## --keep-opt: mean over parties of (consortium - pooled)/pooled, per seed then mean ± sd\n")
    print("| model | data | H | reset (main grid) | keep optimizer | keep minus reset (same seed) |")
    print("|---|---|---|---|---|---|")
    for u in keep:
        u["keep_opt"] = True
    for arch in sorted({u["arch"] for u in keep}):
        for mixed in (False, True):
            for h in sorted({u["H"] for u in keep if u["arch"] == arch}):
                pooled = {
                    u["seed"]: u["test"]
                    for u in units
                    if u["arch"] == arch and u["kind"] == "pooled" and not u["mixed"]
                }
                base = {
                    u["seed"]: u["test"]
                    for u in units
                    if u["arch"] == arch and u["kind"] == "consortium" and u["H"] == h and u["mixed"] == mixed
                }
                kept = {
                    u["seed"]: u["test"]
                    for u in keep
                    if u["arch"] == arch and u["H"] == h and u["mixed"] == mixed and u["k"] == 0 and u["small"] == -1
                }
                seeds = sorted(set(pooled) & set(base) & set(kept))
                if not seeds:
                    continue
                r = [cost(base[s], pooled[s]) for s in seeds]
                k = [cost(kept[s], pooled[s]) for s in seeds]
                d = [b - a for a, b in zip(r, k)]
                out["keepopt"][f"{arch}|{'mixed' if mixed else 'het'}|H{h}"] = {
                    "reset": ms(r),
                    "keep": ms(k),
                    "diff": ms(d),
                    "seeds": seeds,
                }
                f = lambda x: f"{100 * x[0]:+.1f}% ± {100 * x[1]:.1f} (n={x[2]})"
                print(
                    f"| {arch} | {'mixed' if mixed else 'heterogeneous'} | {h} | {f(ms(r))} | {f(ms(k))} | {f(ms(d))} |"
                )
    with open(json_out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
