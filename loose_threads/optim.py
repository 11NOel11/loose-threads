"""Adam with a separate step count for each moment, so a party can keep one moment across merges and reset the other.

torch's AdamW keeps one step count for both moments, so dropping only one of them would leave the bias correction of
the dropped one wrong. Here m and v each have their own count: forget("m") zeroes m and its count, forget("v") zeroes
v and its count, and the bias corrections stay exact. With nothing forgotten it takes the same steps as torch's
AdamW with weight_decay=0 (tests/test_optim.py).
"""

import torch


class SplitAdam(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                s = self.state[p]
                if not s:
                    s.update(m=torch.zeros_like(p), v=torch.zeros_like(p), tm=0, tv=0)
                s["tm"] += 1
                s["tv"] += 1
                s["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                s["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                denom = (s["v"] / (1 - b2 ** s["tv"])).sqrt_().add_(group["eps"])
                p.addcdiv_(s["m"], denom, value=-group["lr"] / (1 - b1 ** s["tm"]))

    def forget(self, moment: str):
        """Zero one moment ("m" or "v") and its step count in every parameter."""
        for s in self.state.values():
            s[moment].zero_()
            s["t" + moment] = 0


def average_states(opts: list[SplitAdam], weights: list[float]) -> None:
    """Replace every optimizer's moments by their weighted average over the optimizers (weights sum to 1), parameter
    by parameter. The optimizers must drive the same parameters and have taken the same number of steps, so the
    step counts already agree and the bias corrections stay exact."""
    for p in opts[0].state:
        states = [o.state[p] for o in opts]
        if len({(s["tm"], s["tv"]) for s in states}) != 1:
            raise ValueError("optimizers have taken different numbers of steps")
        for key in ("m", "v"):
            mean = sum(w * s[key] for w, s in zip(weights, states))
            for s in states:
                s[key].copy_(mean)
