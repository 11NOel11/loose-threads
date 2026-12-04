"""Write site/data.js for the project page from raw run files only (no typed numbers).

    uv run python scripts/site/make_site_data.py runs/s0/results runs runs/followup/reports/equal_fit.json \
        runs/gen/rollouts.jsonl site/data.js

Inputs are the same files the report figures read:
- S0 per-step update norms (train.py --log-update), transformer, H=10, lr 0.00785, 3 seeds x 3 parties (fig_teaser.py);
- S1/S2 unit JSONs under <root>/s1/results and <root>/s2/results (fig_gap.py; same cost definition);
- equal_fit.json from loose_threads/equal_fit.py (fig_equal_fit.py);
- rollouts.jsonl from the generation study (seed-0 samples, default reset arm).
Rounding is half-up (decimal), so the page and the report print the same digits.
"""

import glob
import json
import os
import statistics as st
import sys
from decimal import ROUND_HALF_UP, Decimal

S0, ROOT, EQF, ROLL, OUT = sys.argv[1:6]


def rnd(x, d=1):
    return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)) + 0.0


# 1. update sizes around merges (fig_teaser.py)
def norms(tag):
    rows = []
    for s in range(3):
        with open(f"{S0}/consortium-tf-s{s}-k0-H10-lr0.00785{tag}-lu.json") as f:
            rows += json.load(f)["update_norm"]
    return [st.mean(c) for c in zip(*rows)]


reset, keep = norms(""), norms("-keepopt")
ratio = st.mean(reset[i] / st.mean(reset[i + 4 : i + 10]) for i in range(10, 3000, 10))
LO, HI = 1990, 2060
# per-party update sizes, seed 0 (party order python, gutenberg, legal, as in data.load_parties)
with open(f"{S0}/consortium-tf-s0-k0-H10-lr0.00785-lu.json") as f:
    threads = [[rnd(x, 3) for x in u[LO:HI]] for u in json.load(f)["update_norm"]]
# the whole run as cloth: rounds 11-300 (the teaser's range) x 10 steps, mean of 3 seeds x 3 parties; each round
# divided by the kept-Adam mean of the same round (as the teaser does), since update sizes shrink ~1000x over training
cloth = {"reset": [], "keep": []}
for i in range(100, 3000, 10):
    km = st.mean(keep[i : i + 10])
    cloth["reset"].append([rnd(x / km, 3) for x in reset[i : i + 10]])
    cloth["keep"].append([rnd(x / km, 3) for x in keep[i : i + 10]])
saw = {"step0": LO + 1, "reset": [rnd(x, 3) for x in reset[LO:HI]], "keep": [rnd(x, 3) for x in keep[LO:HI]]}

# 2. the gap to pooled, one change at a time (fig_gap.py)
U = []
for sub in ("s1", "s2"):
    for p in glob.glob(os.path.join(ROOT, sub, "results", "*.json")):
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


def cell(lab, H, mixed, name, lr=None, kind="fix"):
    g = grp("consortium", H, mixed, name)
    lr = best(g) if lr is None else lr
    v = [100 * st.mean((c - p) / p for c, p in zip(g[lr][s]["test"], ref[s]["test"])) for s in sorted(g[lr])]
    return {"label": lab, "mean": rnd(st.mean(v)), "sd": rnd(st.stdev(v)), "lr": lr, "kind": kind}


stairs = {
    "10": [
        cell("reset, the pooled model's learning rate", 10, False, "reset", 0.00785, "base"),
        cell("reset, its own best learning rate", 10, False, "reset"),
        cell("reset + 10-step warm-up after each merge", 10, False, "rewarm10"),
        cell("keep each party's Adam state", 10, False, "keep"),
        cell("average the Adam state with the weights", 10, False, "avg"),
        cell("same, every party holds the same mixed text", 10, True, "avg", kind="ref"),
    ],
    "500": [
        cell("reset, its own best learning rate", 500, False, "reset", kind="base"),
        cell("keep each party's Adam state", 500, False, "keep"),
        cell("average the Adam state (one rate)", 500, False, "avg"),
        cell("same, every party holds the same mixed text (one rate)", 500, True, "avg", kind="ref"),
    ],
}

# 3. leakage at equal fit (fig_equal_fit.py), k=10, final merge
with open(EQF) as f:
    rows = json.load(f)
leak = []
for a in ("lstm", "tf"):
    for h in (10, 50, 200, 500):
        d = {"arch": a, "H": h}
        for ctl in ("pullback", "early_stop"):
            xs = [
                p[f"{ctl}_exposure_gap"]
                for r in rows
                if r["arch"] == a and r["k"] == 10
                for p in r["points"]
                if p["kind"] == "consortium"
                and p["H"] == h
                and p["view"] == "merged"
                and p["step"] == 3000
                and p.get(f"{ctl}_exposure_gap") is not None
            ]
            d[ctl] = {"mean": rnd(st.mean(xs)), "sd": rnd(st.stdev(xs)), "n": len(xs)}
        leak.append(d)

# 4. samples: the first sample of each id is the Python prompt (then books, then court opinions); seeds 0-2
with open(ROLL) as f:
    R = {r["id"]: r["samples"] for r in map(json.loads, f)}
ids = {
    "pooled": "pooled-tf-s{}-k0-lr0.00785",
    "merged every 10 steps": "consortium-tf-s{}-k0-H10-lr0.00785",
    "merged every 500 steps": "consortium-tf-s{}-k0-H500-lr0.00785",
}
samples = {k: [R[v.format(s)][0][:220] for s in range(3)] for k, v in ids.items()}
# share of the 15 samples per seed that the Python party's own 5-gram model scores highest, over 3 seeds (45)
with open(os.path.join(os.path.dirname(ROLL), "generation_study.json")) as f:
    G = [g for g in json.load(f) if g["arch"] == "tf" and g["party"] == "python" and g["seed"] is not None]
units = {"pooled": "pooled", "merged every 10 steps": "H=10", "merged every 500 steps": "H=500"}
style = {k: round(100 * st.mean(g["own_style"] for g in G if g["units"] == u)) for k, u in units.items()}
# the same share as a count of the 45 samples (15 per seed)
stitches = {k: round(sum(15 * g["own_style"] for g in G if g["units"] == u)) for k, u in units.items()}
assert all(sum(g["units"] == u for g in G) == 3 for u in units.values())

D = {
    "ratio": rnd(ratio),
    "saw": saw,
    "stairs": stairs,
    "leak": leak,
    "samples": samples,
    "style": style,
    "stitches": stitches,
    "threads": threads,
    "cloth": cloth,
}
with open(OUT, "w") as f:
    f.write("// generated by scripts/site/make_site_data.py from raw run files; do not edit\nconst DATA = ")
    json.dump(D, f, separators=(",", ":"))
    f.write(";\n")
print("ratio", D["ratio"])
for H, xs in stairs.items():
    for c in xs:
        print(H, c["label"], c["mean"], c["sd"], c["lr"])
for d in leak:
    print(d)
print("style", style, "stitches", stitches)
