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


def curve_exposure_at(curve: list[dict], loss: float) -> float | None:
    """Exposure on the pull-back curve where the owner's test loss equals `loss` (linear between curve points).

    The curve is walked from lam=1 towards lam=0 and the first segment that brackets `loss` is used; None if the
    curve never reaches that loss.
    """
    pts = sorted(curve, key=lambda p: -p["lam"])
    for hi, lo in itertools.pairwise(pts):
        a, b = hi["owner_test"], lo["owner_test"]
        if min(a, b) <= loss <= max(a, b):
            t = 0.0 if a == b else (loss - a) / (b - a)
            return hi["exposure"] + t * (lo["exposure"] - hi["exposure"])
    return None


def analyse(run_dir: str, data_dir: str, device) -> list[dict]:
    char_archs = ("lstm", "tf")  # the subword model needs its own codec; it is left out of this analysis
    results = [r for r in load_results(run_dir) if r["args"]["arch"] in char_archs and r["args"]["k"] > 0 and plain(r)]
    rows = []
    for owner in (r for r in results if r["args"]["kind"] == "local"):
        a = owner["args"]
        if a["party"] != a["canary_party"]:
            continue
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
        points = []
        for r in results:
            b = r["args"]
            same = b["arch"] == arch and b["seed"] == seed and b["k"] == k and b["canary_party"] == cp
            if not same or b["kind"] == "local":
                continue
            merged = initial_model(arch, seed, device)  # rescored here so every point uses the same exact scorer
            merged.load_state_dict(torch.load(os.path.join(run_dir, "ckpt", r["id"] + ".pt"), map_location=device))
            views = [("merged", eval_loss(merged, test), canary.measure_torch(merged, owner["secret"], device))]
            views += [(f"insider{v['member']}", v["owner_test"], v) for v in r.get("insider", [])]
            for view, loss, c in views:
                at = curve_exposure_at(curve, loss)
                points.append(
                    {
                        "kind": b["kind"],
                        "H": b["H"] if b["kind"] == "consortium" else None,
                        "view": view,
                        "owner_test": loss,
                        "exposure": c["exposure"],
                        "extracted": c["extracted"],
                        "curve_exposure_at_same_loss": at,
                        "below_curve_bits": None if at is None else at - c["exposure"],
                    }
                )
        rows.append({"arch": arch, "seed": seed, "k": k, "curve": curve, "points": points})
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
    gaps = [pt["below_curve_bits"] for r in rows for pt in r["points"] if pt["below_curve_bits"] is not None]
    if gaps:
        print(
            f"{len(gaps)} points; bits below the curve: median {np.median(gaps):.2f}, range {min(gaps):.2f} to {max(gaps):.2f}"
        )


if __name__ == "__main__":
    main()
