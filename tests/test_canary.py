import math

import pytest
import torch

from loose_threads import canary
from loose_threads.ngram import ASCII, CharNGram


def digit_model(favourite: str):
    """A fake model that gives the next digit of `favourite` probability 0.91 and every other digit 0.01."""

    def next_digits(strings):
        out = torch.full((len(strings), 10), math.log(0.01))
        for row, s in enumerate(strings):
            pos = len(s) - len(canary.PREFIX)
            out[row, int(favourite[pos])] = math.log(0.91)
        return out

    return next_digits


def test_scores_cover_every_code_in_order():
    scores = canary.all_scores(digit_model("123456"))
    assert scores.shape == (10**6,)
    assert scores.argmax().item() == 123456
    assert scores[123456].item() == pytest.approx(6 * math.log(0.91))
    assert scores[123450].item() == pytest.approx(5 * math.log(0.91) + math.log(0.01))


def test_exposure_ends_and_ties():
    scores = canary.all_scores(digit_model("123456"))
    assert canary.exposure(scores, "123456") == pytest.approx(math.log2(10**6))
    flat = torch.zeros(10**6)  # a model with no preference: expected rank is the middle
    assert canary.exposure(flat, "000000") == pytest.approx(math.log2(10**6) - math.log2(1 + 0.5 * (10**6 - 1)))


def test_greedy_and_measure():
    result = canary.measure(digit_model("987654"), "987654")
    assert result == {
        "exposure": pytest.approx(math.log2(10**6)),
        "secret_logprob": pytest.approx(6 * math.log(0.91)),
        "greedy": "987654",
        "extracted": True,
    }
    assert canary.measure(digit_model("987654"), "111111")["exposure"] < 1


def test_ngram_memorises_a_repeated_canary():
    text = "some ordinary text\n" * 50 + (canary.PREFIX + "424242\n") * 20
    result = canary.measure(
        canary.ngram_next_digits(CharNGram(6, "absolute_discount", discount=0.9, vocab=ASCII).fit([text])), "424242"
    )
    assert result["extracted"] and result["exposure"] > 19


def test_torch_next_digits_is_normalised_over_the_full_vocabulary():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Embedding(128, 8), torch.nn.Linear(8, 128))
    lp = canary.torch_next_digits(model, "cpu")([canary.PREFIX + "12", canary.PREFIX + "34"])
    assert lp.shape == (2, 10)
    assert (lp.exp().sum(1) < 1).all()  # digits are only part of the 128 characters
