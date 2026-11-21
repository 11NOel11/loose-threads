"""The two neural character-level models: an LSTM and a small transformer (the n-gram is in ngram.py).

Inputs are ASCII codes (vocabulary 128). The two neural models have about 2M parameters each.
"""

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
