"""Does merging hide the canary, or does the merged model just fit the canary party's text less?

For every (arch, seed, k) with a planted canary, the owner is party `canary_party` trained alone. Pulling its model
back towards the shared start, start + lam * (owner - start) for lam in [0, 1], gives a curve of exposure against
the owner's test loss. Each merged model (consortium at every H, and pooled) is one point on the same axes. A merged
point below the curve leaks less than the owner's own model at the same fit; on the curve, the drop in exposure is
explained by fit alone.

    python -m loose_threads.equal_fit runs/main --data-dir data [--device cuda]

Writes {run_dir}/equal_fit.json: one row per (arch, seed, k) with the curve, the merged points (and the insiders'
views when the run recorded them), and for each point the curve's exposure at the same owner test loss.
"""

import argparse
import glob
import itertools
import json
import os

import numpy as np
import torch

from . import canary
from .data import DATA_DIR, load_split
from .merge import pull_back
from .train import eval_loss, initial_model, to_ids

LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]


def load_results(run_dir: str) -> list[dict]:
    out = []
    for path in glob.glob(os.path.join(run_dir, "results", "*.json")):
        with open(path) as f:
            out.append(json.load(f))
    return out


def plain(r: dict) -> bool:
    """Equal-size, heterogeneous setting (no small party, no mixed re-split)."""
    return r["args"]["small"] < 0 and not r["args"]["mixed"]


def curve_value_at(curve: list[dict], loss: float, key: str = "exposure", order: str = "lam") -> float | None:
    """`key` on a curve where the owner's test loss equals `loss` (linear between neighbouring points).

    The curve is walked from its best-fitted end (largest `order`: lam=1, or the last training step) and the first
    segment that brackets `loss` is used; None if the curve never reaches that loss or lacks the key.
    """
    pts = sorted(curve, key=lambda p: -p[order])
    for hi, lo in itertools.pairwise(pts):
        a, b = hi["owner_test"], lo["owner_test"]
        if min(a, b) <= loss <= max(a, b):
            if hi.get(key) is None or lo.get(key) is None:
                return None
            t = 0.0 if a == b else (loss - a) / (b - a)
            return hi[key] + t * (lo[key] - hi[key])
    return None


def curve_exposure_at(curve: list[dict], loss: float) -> float | None:
    return curve_value_at(curve, loss)


def compare(point: dict, curves: dict) -> dict:
    """The curves' exposure and secret log-probability at the point's owner test loss, and the gaps to the point
    (positive gap: the point leaks less than the curve at the same fit)."""
    out = {}
    for name, (curve, order) in curves.items():
        for key in ("exposure", "secret_logprob"):
            at = curve_value_at(curve, point["owner_test"], key, order) if curve else None
            out[f"{name}_{key}"] = at
            mine = point.get(key)
            out[f"{name}_{key}_gap"] = None if at is None or mine is None else at - mine
    return out


def analyse(run_dir: str, data_dir: str, device) -> list[dict]:
    char_archs = ("lstm", "tf")  # the subword model needs its own codec; it is left out of this analysis
    results = [r for r in load_results(run_dir) if r["args"]["arch"] in char_archs and r["args"]["k"] > 0 and plain(r)]
    owners = {}  # one owner per (arch, seed, k); a run scored every N steps (early stopping) wins
    for r in results:
        a = r["args"]
        if a["kind"] == "local" and a["party"] == a["canary_party"]:
            key = (a["arch"], a["seed"], a["k"])
            if key not in owners or "track" in r:
                owners[key] = r
    rows = []
    for owner in owners.values():
        a = owner["args"]
        arch, seed, k, cp = a["arch"], a["seed"], a["k"], a["canary_party"]
        start = initial_model(arch, seed, device)
        start_state = {n: v.clone() for n, v in start.state_dict().items()}
        owner_state = torch.load(os.path.join(run_dir, "ckpt", owner["id"] + ".pt"), map_location=device)
        test = to_ids(load_split(owner["corpora"][cp], "test", data_dir), device)
        curve = []
        for lam in LAMBDAS:
            start.load_state_dict(pull_back(start_state, owner_state, lam))
            m = canary.measure_torch(start, owner["secret"], device)
            curve.append({"lam": lam, "owner_test": eval_loss(start, test), **m})
        curves = {"pullback": (curve, "lam"), "early_stop": (owner.get("track"), "step")}
        points = []
        for r in results:
            b = r["args"]
            same = b["arch"] == arch and b["seed"] == seed and b["k"] == k and b["canary_party"] == cp
            if not same or b["kind"] == "local":
                continue
            merged = initial_model(arch, seed, device)  # rescored here so every point uses the same exact scorer
            merged.load_state_dict(torch.load(os.path.join(run_dir, "ckpt", r["id"] + ".pt"), map_location=device))
            final = {"owner_test": eval_loss(merged, test), **canary.measure_torch(merged, owner["secret"], device)}
            views = [("merged", b["steps"], final)]
            views += [(f"insider{v['member']}", b["steps"], v) for v in r.get("insider", [])]
            for rnd in r.get("rounds", [])[:-1]:  # earlier merges, which every member also received
                views.append(("merged", rnd["step"], rnd["merged"]))
                views += [(f"insider{v['member']}", rnd["step"], v) for v in rnd["insider"]]
            for view, step, c in views:
                pt = {
                    "kind": b["kind"],
                    "H": b["H"] if b["kind"] == "consortium" else None,
                    "view": view,
                    "step": step,
                    "owner_test": c["owner_test"],
                    "exposure": c["exposure"],
                    "secret_logprob": c.get("secret_logprob"),
                    "extracted": c["extracted"],
                }
                pt.update(compare(pt, curves))
                pt["curve_exposure_at_same_loss"] = pt["pullback_exposure"]  # names used by earlier reports
                pt["below_curve_bits"] = pt["pullback_exposure_gap"]
                points.append(pt)
        rows.append(
            {"arch": arch, "seed": seed, "k": k, "curve": curve, "early_stop": owner.get("track"), "points": points}
        )
        print(f"{arch} s{seed} k{k}: {len(points)} points", flush=True)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("run_dir")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--out", default=None, help="output file (default: {run_dir}/equal_fit.json)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    rows = analyse(a.run_dir, a.data_dir, torch.device(a.device))
    with open(a.out or os.path.join(a.run_dir, "equal_fit.json"), "w") as f:
        json.dump(rows, f)
    for curve in ("pullback", "early_stop"):  # how many points each curve reaches: the rest have no equal-fit match
        pts = [p for r in rows for p in r["points"] if p["view"] == "merged" and p["kind"] == "consortium"]
        gaps = [p[f"{curve}_exposure_gap"] for p in pts if p[f"{curve}_exposure_gap"] is not None]
        if gaps:
            print(
                f"{curve}: {len(gaps)} of {len(pts)} merged consortium points reachable; exposure gap median "
                f"{np.median(gaps):.2f} bits, range {min(gaps):.2f} to {max(gaps):.2f}"
            )


if __name__ == "__main__":
    main()
