"""Weight arithmetic for consortium training.

Every party starts a round from the same shared weights. A party's update (its delta) is its weights after local
training minus the shared start. A merge adds a weighted average of the deltas to the start.

Two views of the same numbers matter for privacy:
- pull_back: the owner's own model moved part of the way back to the start. Comparing a merged model with the owner's
  model pulled back to the same fit separates "merging protects" from "merging just fits less".
- remove_own: what a member can compute from the merged model and its own weights alone. With two parties this is the
  other party's model exactly.

All functions take and return state dicts (parameter name -> tensor). Floating-point tensors are computed and
returned in float32, so small updates are not rounded away (bfloat16 keeps only 8 significant bits). Other tensors
(integer or boolean buffers) must be identical across inputs and are copied unchanged.
"""

import torch

StateDict = dict[str, torch.Tensor]


def _check_compatible(reference: StateDict, other: StateDict) -> None:
    if reference.keys() != other.keys():
        missing, extra = reference.keys() - other.keys(), other.keys() - reference.keys()
        raise ValueError(f"state dicts differ: missing {sorted(missing)}, extra {sorted(extra)}")
    for name, tensor in reference.items():
        if tensor.shape != other[name].shape:
            raise ValueError(f"shape mismatch for {name}: {tuple(tensor.shape)} vs {tuple(other[name].shape)}")
        if not tensor.is_floating_point() and not torch.equal(tensor, other[name]):
            raise ValueError(f"non-float tensor {name} differs; it cannot be averaged")


def delta(start: StateDict, end: StateDict) -> StateDict:
    """end - start for every floating-point tensor (non-float tensors are left out)."""
    _check_compatible(start, end)
    return {k: end[k].float() - start[k].float() for k in start if start[k].is_floating_point()}


def add(start: StateDict, update: StateDict, scale: float = 1.0) -> StateDict:
    """start + scale * update; non-float tensors are copied from start."""
    return {k: start[k].float() + scale * update[k] if k in update else start[k].clone() for k in start}


def merge(start: StateDict, ends: list[StateDict], weights: list[float] | None = None) -> StateDict:
    """FedAvg-style merge: start + sum_i w_i (end_i - start), with the weights scaled to sum to 1.

    weights=None gives every party the same weight. Passing data sizes gives size-weighted averaging.
    """
    if not ends:
        raise ValueError("need at least one party")
    weights = [1.0] * len(ends) if weights is None else list(weights)
    if len(weights) != len(ends):
        raise ValueError(f"{len(ends)} parties but {len(weights)} weights")
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    total = sum(weights)
    deltas = [delta(start, end) for end in ends]
    averaged = {k: sum((w / total) * d[k] for w, d in zip(weights, deltas)) for k in deltas[0]}
    return add(start, averaged)


def pull_back(start: StateDict, end: StateDict, lam: float) -> StateDict:
    """start + lam * (end - start): lam=0 is the start, lam=1 is the owner's model."""
    return add(start, delta(start, end), scale=lam)


def remove_own(start: StateDict, merged: StateDict, own_end: StateDict, own_weight: float) -> StateDict:
    """The merge of the other parties, as one member can compute it from what it holds.

    merged = start + w_i d_i + sum_{j != i} w_j d_j, so the others' share is (merged - start) - w_i d_i. Dividing by
    (1 - w_i) rescales their weights to sum to 1. own_weight is this member's normalised weight (1/K for equal
    weights). For K = 2 the result is the other party's model exactly.
    """
    if not 0 <= own_weight < 1:
        raise ValueError("own_weight must be in [0, 1)")
    total, own = delta(start, merged), delta(start, own_end)
    others = {k: (total[k] - own_weight * own[k]) / (1 - own_weight) for k in total}
    return add(start, others)
