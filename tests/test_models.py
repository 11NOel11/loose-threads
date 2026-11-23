import re

import pytest
import torch
import torch.nn.functional as F

from loose_threads.models import LSTM, SEQ, VOCAB, Transformer, build


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("arch", ["lstm", "tf"])
def test_forward_and_loss_on_tiny_inputs(arch):
    # Same interface for both (#14, #15): integer ids (batch, time) in, logits (batch, time, vocab) out.
    torch.manual_seed(0)
    model = build(arch)
    x = torch.randint(0, VOCAB, (3, 17))
    logits = model(x)
    assert logits.shape == (3, 17, VOCAB) and torch.isfinite(logits).all()
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
    assert 0 < loss.item() < 2 * torch.log(torch.tensor(float(VOCAB))).item()  # untrained: same order as ln(128)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("arch", ["lstm", "tf"])
def test_a_few_steps_fit_a_tiny_text(arch):
    torch.manual_seed(0)
    model = build(arch)
    x = torch.tensor([[ord(c) for c in "abcabcabcabcabcabc"]])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(30):
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


@pytest.mark.parametrize("cls", [LSTM, Transformer])
def test_parameter_count_matches_the_docstring(cls):
    stated = float(re.search(r"about ([\d.]+)M parameters", cls.__doc__).group(1))
    assert round(n_params(cls()) / 1e6, 2) == stated
    assert abs(n_params(build("lstm")) - n_params(build("tf"))) / n_params(build("lstm")) < 0.15  # roughly equal


@pytest.mark.parametrize("arch", ["lstm", "tf"])
def test_a_position_cannot_see_later_characters(arch):
    torch.manual_seed(0)
    model = build(arch).eval()
    x = torch.randint(0, VOCAB, (2, 40))
    y = x.clone()
    y[:, 25:] = torch.randint(0, VOCAB, (2, 15))  # change only positions 25 and later
    with torch.no_grad():
        a, b = model(x), model(y)
    assert torch.allclose(a[:, :25], b[:, :25], atol=1e-5)
    assert not torch.allclose(a[:, 25:], b[:, 25:])


def test_transformer_handles_the_full_window_and_shorter_inputs():
    model = build("tf").eval()
    with torch.no_grad():
        full = model(torch.zeros(1, SEQ, dtype=torch.long))
        short = model(torch.zeros(1, 10, dtype=torch.long))
    assert full.shape == (1, SEQ, VOCAB) and torch.allclose(full[:, :10], short, atol=1e-5)


def test_subword_vocabulary_and_unknown_arch():
    assert build("tf-bpe", vocab=300)(torch.zeros(1, 5, dtype=torch.long)).shape == (1, 5, 300)
    with pytest.raises(ValueError):
        build("gru")
