"""The three character-level models from the proposal: an n-gram, an LSTM and a small transformer.

Inputs are ASCII codes (vocabulary 128). The two neural models have about 2M parameters each.
"""

import math
from collections import Counter, defaultdict

import torch
from torch import nn

VOCAB = 128
SEQ = 128  # training window, in characters


class LSTM(nn.Module):
    """2-layer LSTM, embedding 128, hidden 384 (about 2.04M parameters)."""

    def __init__(self, vocab: int = VOCAB):
        super().__init__()
        self.embed = nn.Embedding(vocab, 128)
        self.rnn = nn.LSTM(128, 384, 2, batch_first=True)
        self.head = nn.Linear(384, vocab)

    def forward(self, x):
        return self.head(self.rnn(self.embed(x))[0])


class Transformer(nn.Module):
    """Pre-norm causal transformer: width 192, 4 heads, 4 layers, learned positions (about 1.85M parameters)."""

    def __init__(self, seq: int = SEQ, vocab: int = VOCAB):
        super().__init__()
        self.embed = nn.Embedding(vocab, 192)
        self.pos = nn.Embedding(seq, 192)
        layer = nn.TransformerEncoderLayer(192, 4, 768, 0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.head = nn.Linear(192, vocab)
        self.register_buffer("mask", torch.triu(torch.ones(seq, seq, dtype=torch.bool), 1))

    def forward(self, x):
        t = x.shape[1]
        h = self.embed(x) + self.pos(torch.arange(t, device=x.device))
        return self.head(self.blocks(h, mask=self.mask[:t, :t]))


def build(arch: str, vocab: int = VOCAB) -> nn.Module:
    """'tf-bpe' is the transformer over the shared subword vocabulary (bpe.py); its window is SEQ tokens."""
    if arch == "lstm":
        return LSTM(vocab)
    if arch in ("tf", "tf-bpe"):
        return Transformer(vocab=vocab)
    raise ValueError(f"unknown arch {arch!r}")


class NGram:
    """Order-n character model with add-k smoothing.

    Merging adds counts, which is exact: the merged model equals one fitted on all the texts together.
    """

    def __init__(self, order: int = 5, k: float = 0.01):
        self.order, self.k = order, k
        self.counts = defaultdict(Counter)
        self.totals = Counter()

    def fit(self, text: str) -> "NGram":
        n = self.order
        for i in range(n, len(text)):
            ctx = text[i - n : i]
            self.counts[ctx][text[i]] += 1
            self.totals[ctx] += 1
        return self

    def logprob(self, ctx: str, ch: str) -> float:
        ctx = ctx[-self.order :]
        cnt = self.counts.get(ctx)
        hit = cnt[ch] if cnt else 0
        return math.log((hit + self.k) / (self.totals[ctx] + self.k * VOCAB))

    def loss(self, text: str) -> float:
        """Mean negative log-likelihood, in nats per character."""
        n = self.order
        return -sum(self.logprob(text[i - n : i], text[i]) for i in range(n, len(text))) / max(1, len(text) - n)

    @staticmethod
    def merge(models: list["NGram"]) -> "NGram":
        out = NGram(models[0].order, models[0].k)
        for m in models:
            for ctx, cnt in m.counts.items():
                out.counts[ctx].update(cnt)
            out.totals.update(m.totals)
        return out
