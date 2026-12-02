"""Score S1 (fair learning rates) and S2 (averaged state, keep-v + ramp, warm-up need, small party) against their
pre-registrations (docs/PREREGISTRATION.md, sections S1 and S2).

    python -m loose_threads.score_s1s2 runs > score_s1s2.txt

Loss of a unit = mean over the 3 parties of its per-party loss. Cost = mean over parties of (c - p) / p on test, p the
pooled model of the same seed and architecture. Best lr of an arm = lowest 3-seed mean validation loss.
"""

import glob
import json
import os
import statistics as st
import sys

root = sys.argv[1]  # holds s1/, s2/ and main/, each with results/


def load(sub):
    out = []
    for p in glob.glob(os.path.join(root, sub, "results", "*.json")):
        with open(p) as f:
            r = json.load(f)
        a = r["args"]
        a["small"] = -1 if a["small"] is None else a["small"]
        out.append(r)
    return out


s1, s2, main = load("s1"), load("s2"), load("main")


def arm(a):
    if a.get("avg_opt"):
        return "avg"
    if a.get("keep_only"):
        return f"keep-{a['keep_only']}" + (f"+rewarm{a['rewarm']}" if a.get("rewarm") else "")
    if a.get("keep_opt"):
        return "keep"
    if a.get("rewarm"):
        return f"rewarm{a['rewarm']}"
    return "reset"


def ms(xs):
    return f"{st.mean(xs):.1f} ± {st.stdev(xs):.1f}" if len(xs) > 1 else f"{xs[0]:.1f}"


def group(units, **kw):
    """{lr: {seed: unit}} for units matching kw (arm matched via arm())."""
    want_arm = kw.pop("arm", None)
    g = {}
    for r in units:
        a = r["args"]
        if any(a.get(k) != v for k, v in kw.items()):
            continue
        if want_arm is not None and arm(a) != want_arm:
            continue
        g.setdefault(a["lr"], {})[a["seed"]] = r
    return g


def best_lr(g):
    return min(g, key=lambda lr: st.mean(st.mean(r["val"]) for r in g[lr].values()))


def cost(c, p):
    return 100 * st.mean((x - y) / y for x, y in zip(c["test"], p["test"]))


P = print
# pooled references from S1 (same code as the consortium units)
pool = {arch: group(s1, kind="pooled", arch=arch) for arch in ("tf", "lstm")}
pbest = {arch: best_lr(g) for arch, g in pool.items()}
P("## S1\n")
for arch in ("tf", "lstm"):
    g = pool[arch]
    P(
        f"pooled {arch}: best lr by val {pbest[arch]:g}; mean test loss per lr:",
        ", ".join(f"{lr:g}={st.mean(st.mean(r['test']) for r in g[lr].values()):.4f}" for lr in sorted(g)),
    )
ref = {arch: pool[arch][pbest[arch]] for arch in pool}


def table(units, arch, H, mixed, arms, refd):
    res = {}
    for name in arms:
        g = group(units, kind="consortium", arch=arch, H=H, mixed=mixed, arm=name, small=-1)
        if not g:
            continue
        b = best_lr(g)
        per_lr = {lr: [cost(r, refd[s]) for s, r in g[lr].items()] for lr in sorted(g)}
        res[name] = (b, per_lr)
        P(
            f"  {name:10s} best lr {b:g}: cost {ms(per_lr[b])}  | by lr: "
            + ", ".join(f"{lr:g}:{st.mean(v):.1f}" for lr, v in per_lr.items())
        )
    return res


P("\ntf het H=10 (cost vs pooled tf at its best lr, %):")
het10 = table(s1, "tf", 10, False, ["reset", "keep", "rewarm10"], ref["tf"])
P("tf mixed H=10:")
mix10 = table(s1, "tf", 10, True, ["reset", "keep", "rewarm10"], ref["tf"])
P("lstm het H=10:")
lstm10 = table(s1, "lstm", 10, False, ["reset", "keep"], ref["lstm"])
P("tf het H=500:")
het500 = table(s1, "tf", 500, False, ["reset", "keep"], ref["tf"])


def m(res, name):
    b, per = res[name]
    return st.mean(per[b])


P("\nVerdicts")
r, k, w = m(het10, "reset"), m(het10, "keep"), m(het10, "rewarm10")
P(
    f"A1 reset 8-11: {r:.1f} {'PASS' if 8 <= r <= 11 else 'FAIL'}; keep 3-5: {k:.1f} {'PASS' if 3 <= k <= 5 else 'FAIL'};"
    f" rewarm10 4-7: {w:.1f} {'PASS' if 4 <= w <= 7 else 'FAIL'}"
)
kv = [st.mean(v) for lr, v in het10["keep"][1].items() if lr >= 0.00483]
P(
    f"A2 keep moves {max(kv) - min(kv):.1f} points over lr>=0.00483 (<2: {'PASS' if max(kv) - min(kv) < 2 else 'FAIL'});"
    f" reset best lr {het10['reset'][0]:g} (<=0.00483: {'PASS' if het10['reset'][0] <= 0.00483 else 'FAIL'})"
)
mr, mk = m(mix10, "reset"), m(mix10, "keep")
P(f"A3 mixed reset-keep {mr - mk:.1f} (<=6) and keep {mk:.1f} (<=3): {'PASS' if mr - mk <= 6 and mk <= 3 else 'FAIL'}")
lr_, lk = m(lstm10, "reset"), m(lstm10, "keep")
P(
    f"A4 lstm |reset-keep| {abs(lr_ - lk):.1f} (<=2), reset {lr_:.1f}, keep {lk:.1f} (<4):"
    f" {'PASS' if abs(lr_ - lk) <= 2 and lr_ < 4 and lk < 4 else 'FAIL'}"
)
gt = pool["tf"]
lb = st.mean(st.mean(r["test"]) for r in gt[pbest["tf"]].values())
l0 = st.mean(st.mean(r["test"]) for r in gt[0.00785].values())
P(
    f"A5 pooled tf best-lr test {lb:.4f} vs 0.00785 {l0:.4f}: {100 * (l0 - lb) / lb:.2f}% (<1%: {'PASS' if abs(l0 - lb) / lb < 0.01 else 'FAIL'})"
)
lo = min(min(st.mean(v) for v in het500[n][1].values()) for n in ("reset", "keep"))
P(f"A6 H=500 lowest cost over any lr {lo:.1f} (>=20: {'PASS' if lo >= 20 else 'FAIL'})")

P("\n## S2\n")
P("avg-opt (cost vs pooled tf at its S1 best lr):")
P("tf het H=10:")
avg_het = table(s2, "tf", 10, False, ["avg"], ref["tf"])
P("tf mixed H=10:")
avg_mix = table(s2, "tf", 10, True, ["avg"], ref["tf"])
P("tf het H=500:")
avg_h500 = table(s2, "tf", 500, False, ["avg"], ref["tf"])
P("tf mixed H=500:")
avg_m500 = table(s2, "tf", 500, True, ["avg"], ref["tf"])
P("keep-v + rewarm10, het H=10:")
kv10 = table(s2, "tf", 10, False, ["keep-v+rewarm10"], ref["tf"])

P("\nVerdicts")
b1v = m(avg_mix, "avg")  # lr picked by validation, the S1 rule
b1m = min(st.mean(v) for v in avg_mix["avg"][1].values())  # lowest test cost, for reference
P(
    f"C1 mixed avg-opt at its val-best lr {b1v:.1f} (<=1.5: {'PASS' if b1v <= 1.5 else 'FAIL'}; >3 is the stated fail);"
    f" lowest test cost over the 4 lrs {b1m:.1f}"
)
for lr in sorted(avg_het["avg"][1]):
    kk = het10["keep"][1].get(lr)
    if kk:
        a_ = st.mean(avg_het["avg"][1][lr])
        P(f"C1 het at lr {lr:g}: avg {a_:.1f} vs keep {st.mean(kk):.1f} -> {'PASS' if a_ <= st.mean(kk) else 'FAIL'}")
a500 = st.mean(avg_h500["avg"][1][0.00785])
k500 = st.mean(het500["keep"][1][0.00785])
P(
    f"C2 H=500 het avg {a500:.1f} vs keep (S1, same lr) {k500:.1f}: diff {a500 - k500:+.1f} (within 2: {'PASS' if abs(a500 - k500) <= 2 else 'FAIL'})"
)
kvr = st.mean(kv10["keep-v+rewarm10"][1][0.00785])
rw = st.mean(het10["rewarm10"][1][0.00785])
P(
    f"C3 keep-v+rewarm10 {kvr:.1f} vs rewarm10 (S1, lr 0.00785) {rw:.1f}: diff {kvr - rw:+.1f} (within 1.5: {'PASS' if abs(kvr - rw) <= 1.5 else 'FAIL'})"
)

# B4 warm-up need: pooled --warmup 0 vs default warm-up, same lr, by seed
P("\nC4 warm-up need = test(no warm-up)/test(warm-up 100) - 1, % (3 seeds):")
need = {}
for arch in ("tf", "tf-bpe", "lstm"):
    w0 = group(s2, kind="pooled", arch=arch, warmup=0)
    w100 = group(s1, kind="pooled", arch=arch) if arch != "tf-bpe" else group(s2, kind="pooled", arch=arch, warmup=100)
    if arch == "tf-bpe":  # 0.00785 with default warm-up comes from the main grid
        w100 = {**w100, **group(main, kind="pooled", arch=arch, k=0, small=-1, mixed=False)}
    row = {}
    for lr in sorted(w0):
        if lr in w100:
            row[lr] = [
                100 * (st.mean(w0[lr][s]["test"]) / st.mean(w100[lr][s]["test"]) - 1) for s in w0[lr] if s in w100[lr]
            ]
    need[arch] = row
    P(f"  {arch}: " + ", ".join(f"lr {lr:g}: {ms(v)}" for lr, v in row.items()))
tun = {"tf": pbest["tf"], "lstm": pbest["lstm"], "tf-bpe": 0.00785}
nv = {a: st.mean(need[a][tun[a]]) if tun[a] in need[a] else None for a in need}
P(f"  at tuned lr: {nv}")
ok = nv["tf"] is not None and nv["tf"] >= 5 and nv["lstm"] is not None and nv["lstm"] <= 1
order = None not in nv.values() and nv["lstm"] < nv["tf-bpe"] < nv["tf"]
P(f"C4 tf>=5 and lstm<=1: {'PASS' if ok else 'FAIL'}; order lstm<tf-bpe<tf: {'PASS' if order else 'FAIL'}")

# B5 small party
loc = group(main, kind="local", arch="tf", party=2, k=0, small=2)
lo = loc[next(iter(loc))]
res_main = group(main, kind="consortium", arch="tf", H=10, k=0, small=2, mixed=False)
res_main = res_main[next(iter(res_main))]
P("\nC5 small party (legal at a tenth), H=10, gain = (consortium - local on its tenth)/local on the legal party, %:")
gains = {"reset (main grid)": [100 * (res_main[s]["test"][2] - lo[s]["test"][2]) / lo[s]["test"][2] for s in res_main]}
for name in ("keep", "avg"):
    g = group(s2, kind="consortium", arch="tf", H=10, small=2, arm=name)[0.00785]
    gains[name] = [100 * (g[s]["test"][2] - lo[s]["test"][2]) / lo[s]["test"][2] for s in g]
for n, v in gains.items():
    P(f"  {n}: {ms(v)}")
r5 = st.mean(gains["reset (main grid)"])
P(
    f"C5 keep and avg at least as large a gain as reset: {'PASS' if all(st.mean(gains[n]) <= r5 for n in ('keep', 'avg')) else 'FAIL'}"
)
