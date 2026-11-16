import pytest
import torch

from loose_threads.merge import add, delta, merge, pull_back, remove_own


def make_state(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "w": torch.randn(4, 3, generator=g),
        "b": torch.randn(3, generator=g),
        "mask": torch.tensor([True, False, True]),  # a non-float buffer, like a causal mask
    }


def close(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.allclose(a[k].float(), b[k].float(), atol=1e-6) for k in a)


def test_equal_merge_is_the_mean():
    start, ends = make_state(0), [make_state(s) for s in (1, 2, 3)]
    merged = merge(start, ends)
    assert torch.allclose(merged["w"], sum(e["w"] for e in ends) / 3, atol=1e-6)
    assert torch.equal(merged["mask"], start["mask"])


def test_weights_are_normalised():
    start, a, b = make_state(0), make_state(1), make_state(2)
    expected = add(start, {k: (2 * delta(start, a)[k] + delta(start, b)[k]) / 3 for k in ("w", "b")})
    assert close(merge(start, [a, b], weights=[2, 1]), expected)
    assert close(merge(start, [a, b], weights=[20, 10]), expected)


def test_merging_identical_parties_changes_nothing():
    start, end = make_state(0), make_state(1)
    assert close(merge(start, [end, end, end]), end)


def test_pull_back_endpoints_and_midpoint():
    start, end = make_state(0), make_state(1)
    assert close(pull_back(start, end, 0.0), start)
    assert close(pull_back(start, end, 1.0), end)
    assert torch.allclose(pull_back(start, end, 0.5)["w"], (start["w"] + end["w"]) / 2, atol=1e-6)


def test_remove_own_recovers_the_other_parties():
    start, ends = make_state(0), [make_state(s) for s in (1, 2, 3)]
    merged = merge(start, ends)
    assert close(remove_own(start, merged, ends[1], own_weight=1 / 3), merge(start, [ends[0], ends[2]]))


def test_with_two_parties_a_member_sees_the_other_model_exactly():
    start, a, b = make_state(0), make_state(1), make_state(2)
    assert close(remove_own(start, merge(start, [a, b]), b, own_weight=0.5), a)


def test_small_updates_survive_in_float32():
    start = {"w": torch.ones(8, dtype=torch.bfloat16)}
    end = {"w": torch.ones(8, dtype=torch.float32) + 1e-4}  # below bfloat16 resolution near 1.0
    merged = merge(start, [end, end])
    assert merged["w"].dtype == torch.float32
    assert torch.allclose(merged["w"] - 1, torch.full((8,), 1e-4), atol=1e-6)


def test_incompatible_states_are_rejected():
    start = make_state(0)
    with pytest.raises(ValueError, match="missing"):
        merge(start, [{"w": start["w"]}])
    other = make_state(1)
    other["mask"] = torch.tensor([False, False, True])
    with pytest.raises(ValueError, match="non-float"):
        merge(start, [other])
    with pytest.raises(ValueError, match="weights"):
        merge(start, [make_state(1)], weights=[1, 2])
