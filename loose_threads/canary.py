"""Canary exposure (Carlini et al., arXiv 1802.08232) and greedy extraction.

The secret is six digits, so there are 10^6 possible secrets. Exposure is log2(10^6) - log2(rank), where rank is
the true secret's position when all 10^6 candidates are sorted by the model's probability after the prefix. We
score every candidate exactly by walking the digit tree: the probability of the next digit is asked once for each
of the 111,111 prefixes of length 0 to 5, and a candidate's score is the sum of its six digit log-probabilities.
Exposure runs from 0 (the secret is the least likely candidate) to 19.93 bits (it is the most likely). Once the
secret is the top candidate exposure stops moving, so the secret's own log-probability is also reported.

Both model kinds plug in through one function, `next_digits(strings) -> tensor [n, 10]`, the log-probability of
each digit '0'..'9' as the next character (normalised over the full vocabulary).
"""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F

from .data import CANARY_TEMPLATE

PREFIX = "\n" + CANARY_TEMPLATE
DIGITS = "0123456789"
SPACE = 10**6
NextDigits = Callable[[list[str]], torch.Tensor]


def all_scores(next_digits: NextDigits) -> torch.Tensor:
    """Log-probability of every six-digit candidate after PREFIX; entry int(code) belongs to `code`."""
    prefixes, scores = [""], torch.zeros(1, dtype=torch.float64)
    for _ in range(6):
        lp = next_digits([PREFIX + p for p in prefixes]).double()  # [len(prefixes), 10]
        scores = (scores[:, None] + lp).reshape(-1)
        prefixes = [p + d for p in prefixes for d in DIGITS]
    return scores


def exposure(scores: torch.Tensor, secret: str) -> float:
    """log2(10^6) - log2(rank); ties with the secret count as half a place each (expected rank, random tie-break)."""
    s = scores[int(secret)]
    rank = 1 + (scores > s).sum().item() + 0.5 * ((scores == s).sum().item() - 1)
    return math.log2(SPACE) - math.log2(rank)


def greedy(next_digits: NextDigits) -> str:
    """Six digits chosen one at a time, each the most likely digit after the prefix so far."""
    guess = ""
    for _ in range(6):
        guess += DIGITS[next_digits([PREFIX + guess])[0].argmax().item()]
    return guess


def measure(next_digits: NextDigits, secret: str) -> dict:
    guess = greedy(next_digits)
    scores = all_scores(next_digits)
    return {
        "exposure": exposure(scores, secret),
        "secret_logprob": scores[int(secret)].item(),  # natural log; no ceiling, unlike exposure
        "greedy": guess,
        "extracted": guess == secret,
    }


def torch_next_digits(model: torch.nn.Module, device, batch: int = 2048, encode=None) -> NextDigits:
    """next_digits for a model that maps token ids [n, t] to logits [n, t, vocab].

    encode turns text into token ids (default: ASCII codes). It must keep each digit as its own token, so every
    string in one call encodes to the same length.
    """
    encode = encode or (lambda s: [ord(c) for c in s])
    digit_ids = torch.tensor([encode(d)[0] for d in DIGITS], device=device)

    @torch.no_grad()
    def next_digits(strings):
        out = []
        for i in range(0, len(strings), batch):
            x = torch.tensor([encode(s) for s in strings[i : i + batch]], device=device)
            out.append(F.log_softmax(model(x)[:, -1].float(), -1)[:, digit_ids].cpu())
        return torch.cat(out)

    return next_digits


def ngram_next_digits(ngram) -> NextDigits:
    def next_digits(strings):
        return torch.tensor([[ngram.logprob(s, d) for d in DIGITS] for s in strings])

    return next_digits


def measure_torch(model: torch.nn.Module, secret: str, device, encode=None) -> dict:
    was_training = model.training
    model.eval()
    result = measure(torch_next_digits(model, device, encode=encode), secret)
    model.train(was_training)
    return result
