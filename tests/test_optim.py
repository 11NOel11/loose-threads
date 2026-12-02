import pytest
import torch

from loose_threads.optim import SplitAdam


def steps(opt, p, grads):
    out = []
    for g in grads:
        p.grad = g.clone()
        opt.step()
        out.append(p.detach().clone())
    return out


def test_matches_torch_adamw_without_weight_decay():
    torch.manual_seed(0)
    grads = [torch.randn(5) for _ in range(20)]
    a, b = torch.zeros(5, requires_grad=True), torch.zeros(5, requires_grad=True)
    ours = steps(SplitAdam([a], lr=0.01), a, grads)
    ref = steps(torch.optim.AdamW([b], lr=0.01, weight_decay=0.0), b, grads)
    for x, y in zip(ours, ref):
        assert torch.allclose(x, y, atol=1e-7)


def test_forgetting_both_moments_is_a_fresh_optimizer():
    torch.manual_seed(1)
    grads = [torch.randn(5) for _ in range(6)]
    a, b = torch.zeros(5, requires_grad=True), torch.zeros(5, requires_grad=True)
    opt = SplitAdam([a], lr=0.01)
    steps(opt, a, grads[:3])
    opt.forget("m")
    opt.forget("v")
    with torch.no_grad():
        b.copy_(a)
    start = a.detach().clone()
    assert torch.allclose(
        steps(opt, a, grads[3:])[-1] - start, steps(SplitAdam([b], lr=0.01), b, grads[3:])[-1] - start
    )


def test_forget_one_moment_keeps_the_other():
    p = torch.zeros(3, requires_grad=True)
    opt = SplitAdam([p], lr=0.1)
    steps(opt, p, [torch.tensor([1.0, -2.0, 3.0])] * 4)
    s = opt.state[p]
    m, v = s["m"].clone(), s["v"].clone()
    opt.forget("v")
    assert s["tv"] == 0 and s["tm"] == 4 and torch.equal(s["m"], m) and not s["v"].any()
    opt.forget("m")
    assert s["tm"] == 0 and not s["m"].any() and v.any()


def test_first_step_after_a_full_reset_is_lr_times_sign():
    # the mechanism in the report: bias correction makes m_hat = g and v_hat = g^2, so every weight moves by ~lr
    p = torch.zeros(4, requires_grad=True)
    (moved,) = steps(SplitAdam([p], lr=0.01), p, [torch.tensor([1e-3, -5.0, 2.0, -1e-2])])
    assert moved.tolist() == pytest.approx([-0.01, 0.01, -0.01, 0.01], rel=1e-3)


def test_average_states_takes_the_weighted_mean_of_both_moments():
    from loose_threads.optim import average_states

    torch.manual_seed(3)
    p = torch.zeros(4, requires_grad=True)
    opts = [SplitAdam([p], lr=0.01) for _ in range(2)]
    for o in opts:
        steps(o, p, [torch.randn(4) for _ in range(3)])
    m = [o.state[p]["m"].clone() for o in opts]
    v = [o.state[p]["v"].clone() for o in opts]
    average_states(opts, [0.25, 0.75])
    for o in opts:
        assert torch.allclose(o.state[p]["m"], 0.25 * m[0] + 0.75 * m[1])
        assert torch.allclose(o.state[p]["v"], 0.25 * v[0] + 0.75 * v[1])
        assert (o.state[p]["tm"], o.state[p]["tv"]) == (3, 3)
    opts[0].state[p]["m"].add_(1.0)  # each optimizer owns its tensors: changing one leaves the other alone
    assert not torch.allclose(opts[0].state[p]["m"], opts[1].state[p]["m"])


def test_average_states_refuses_optimizers_with_different_step_counts():
    from loose_threads.optim import average_states

    p = torch.zeros(4, requires_grad=True)
    opts = [SplitAdam([p], lr=0.01) for _ in range(2)]
    steps(opts[0], p, [torch.ones(4)] * 2)
    steps(opts[1], p, [torch.ones(4)] * 3)
    with pytest.raises(ValueError, match="different numbers of steps"):
        average_states(opts, [0.5, 0.5])
