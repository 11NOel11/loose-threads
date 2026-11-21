"""Score the pre-registered predictions (docs/PREREGISTRATION.md and the proposal's P1-P3) from unit results.

    python -m loose_threads.score runs/main [arch ...]
Every number is computed per seed first; "mean ± sd" is over seeds. "n" is the number of seeds found.
"""

import glob
import json
import os
import statistics
import sys

H_VALUES = (10, 50, 200, 500)


def load(run_dir):
    out = []
    for path in glob.glob(os.path.join(run_dir, "results", "*.json")):
        with open(path) as f:
            r = json.load(f)
        a = r["args"]
        out.append(
            {
                "kind": a["kind"],
                "arch": a["arch"],
                "seed": a["seed"],
                "party": a["party"],
                "H": a["H"] if a["kind"] == "consortium" else None,
                "k": a["k"],
                "small": a["small"] if a["small"] is not None else -1,
                "mixed": bool(a["mixed"]),
                "test": r["test"],
                "canary": r.get("canary"),
                "insider": r.get("insider"),
            }
        )
    return out


def pick(units, **want):
    return [u for u in units if all(u[k] == v for k, v in want.items())]


def by_seed(units, **want):
    return {u["seed"]: u for u in pick(units, **want)}


def ms(xs, pct=False):
    if not xs:
        return "n=0"
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else float("nan")
    return f"{100 * m:+.1f}% ± {100 * sd:.1f} (n={len(xs)})" if pct else f"{m:.2f} ± {sd:.2f} (n={len(xs)})"


def local_loss(units, arch, seed, party, small=-1):
    u = by_seed(units, kind="local", arch=arch, party=party, k=0, small=small if party == small else -1).get(seed)
    return None if u is None else u["test"][party]


def gap_vs(units, arch, H, ref, small=-1, mixed=False):
    """Per seed: list over parties of (consortium - ref) / ref. ref is 'pooled' or 'local'."""
    out = {}
    pooled = by_seed(units, kind="pooled", arch=arch, k=0, small=small, mixed=False)
    for seed, c in by_seed(units, kind="consortium", arch=arch, H=H, k=0, small=small, mixed=mixed).items():
        if ref == "pooled":
            if seed not in pooled:
                continue
            refs = pooled[seed]["test"]
        else:
            refs = [local_loss(units, arch, seed, i, small) for i in range(len(c["test"]))]
            if None in refs:
                continue
        out[seed] = [t / r - 1 for t, r in zip(c["test"], refs)]
    return out


def report(units, arch):
    P = print
    P(f"\n## {arch}")
    mean_vs_pooled = {H: {s: statistics.mean(v) for s, v in gap_vs(units, arch, H, "pooled").items()} for H in H_VALUES}
    mixed_vs_pooled = {
        H: {s: statistics.mean(v) for s, v in gap_vs(units, arch, H, "pooled", mixed=True).items()} for H in H_VALUES
    }
    P("mean over parties of (consortium - pooled)/pooled, heterogeneous | mixed | difference (same seed)")
    for H in H_VALUES:
        het, mix = mean_vs_pooled[H], mixed_vs_pooled[H]
        diff = [het[s] - mix[s] for s in het if s in mix]
        P(f"  H={H:<4} {ms(list(het.values()), True):>26} | {ms(list(mix.values()), True):>26} | {ms(diff, True)}")
    P(
        "per party, (consortium - pooled)/pooled at H=500:",
        [ms([v[i] for v in gap_vs(units, arch, 500, "pooled").values()], True) for i in range(3)],
    )
    P(
        "R4 per party, (consortium - local)/local at H=10:",
        [ms([v[i] for v in gap_vs(units, arch, 10, "local").values()], True) for i in range(3)],
    )
    P("R5 small party (2), (consortium - local on its tenth)/local:")
    for H in H_VALUES:
        P(f"  H={H:<4}", ms([v[2] for v in gap_vs(units, arch, H, "local", small=2).values()], True))
    P(
        "P2 small setting, per party (consortium - pooled-small)/pooled-small at H=500:",
        [ms([v[i] for v in gap_vs(units, arch, 500, "pooled", small=2).values()], True) for i in range(3)],
    )

    def exposure(kind, k, H=None):
        return {
            s: u["canary"]["exposure"]
            for s, u in by_seed(
                units,
                kind=kind,
                arch=arch,
                k=k,
                H=H,
                small=-1,
                mixed=False,
                **({"party": 0} if kind == "local" else {}),
            ).items()
        }

    def exact(kind, k, H=None):
        us = by_seed(
            units, kind=kind, arch=arch, k=k, H=H, small=-1, mixed=False, **({"party": 0} if kind == "local" else {})
        ).values()
        return f"{sum(u['canary']['extracted'] for u in us)}/{len(us)}"

    P("canary exposure (bits) and exact recoveries, k = 0 | 10 | 100")
    rows = [("local", None), ("pooled", None)] + [("consortium", H) for H in H_VALUES]
    for kind, H in rows:
        cells = [f"{ms(list(exposure(kind, k, H).values()))} {exact(kind, k, H)}" for k in (0, 10, 100)]
        P(f"  {kind if H is None else 'H=' + str(H):<8}", " | ".join(cells))
    loc = exposure("local", 10)
    P("L1 per seed, local k=10 minus consortium k=10 (bits):")
    for H in H_VALUES:
        con = exposure("consortium", 10, H)
        P(f"  H={H:<4}", ms([loc[s] - con[s] for s in con if s in loc]))
    e10, e500 = exposure("consortium", 10, 10), exposure("consortium", 10, 500)
    P("L3 per seed, k=10 exposure at H=500 minus H=10:", ms([e500[s] - e10[s] for s in e500 if s in e10]))
    P("insider: each other member's view (its own last update removed) minus the merge, exposure in bits")
    for H in H_VALUES:
        cells = []
        for k in (10, 100):
            units_k = by_seed(units, kind="consortium", arch=arch, k=k, H=H, small=-1, mixed=False).values()
            gain = [v["exposure"] - u["canary"]["exposure"] for u in units_k for v in (u["insider"] or [])]
            cells.append(f"k={k}: {ms(gain)}")
        P(f"  H={H:<4}", " | ".join(cells))
    k0 = [u["canary"]["exposure"] for u in pick(units, arch=arch, k=0) if u["canary"]]
    P(f"L4 max k=0 exposure over {len(k0)} units: {max(k0):.2f} bits" if k0 else "L4 no k=0 canaries")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    units = load(argv[0])
    for arch in argv[1:] or sorted({u["arch"] for u in units if u["arch"] != "ngram"}):
        report(units, arch)


if __name__ == "__main__":
    main()
