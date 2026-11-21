"""A small shared subword vocabulary (byte-pair encoding) for the transformer, and the character codec it replaces.

The vocabulary starts from the 128 ASCII characters (each keeps its own id) and adds the most frequent merges of
adjacent tokens. Merges happen only inside runs of letters, so digits, spaces, newlines and punctuation stay single
characters: a six-digit secret is always six tokens, and the exact exposure scorer works unchanged. The vocabulary
is fitted once on the three parties' training text without canaries (shared by all parties, as issue #4 describes)
and saved next to the data:

    python -m loose_threads.bpe --merges 384 [--data-dir data]     # writes data/bpe.json

Losses of the subword model are reported per character (total nats / characters predicted), so they compare
directly with the character models.
"""

import argparse
import itertools
import json
import os
import re
from collections import Counter

import torch

from .data import DATA_DIR, load_split

PIECES = re.compile(r"[A-Za-z]+|[^A-Za-z]")


class Chars:
    """Every ASCII character is one token."""

    vocab = 128

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)

    def char_lengths(self) -> torch.Tensor:
        return torch.ones(self.vocab)


class BPE:
    def __init__(self, merges: list[tuple[str, str]]):
        self.merges = [tuple(m) for m in merges]
        self.tokens = [chr(i) for i in range(128)] + [a + b for a, b in self.merges]
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.rank = {m: r for r, m in enumerate(self.merges)}
        self.vocab = len(self.tokens)
        self._cache: dict[str, list[int]] = {}

    def _word(self, word: str) -> list[int]:
        if word not in self._cache:
            parts = list(word)
            while len(parts) > 1:
                pairs = [
                    (self.rank.get((a, b), len(self.rank)), i) for i, (a, b) in enumerate(itertools.pairwise(parts))
                ]
                r, i = min(pairs)
                if r == len(self.rank):
                    break
                parts[i : i + 2] = [parts[i] + parts[i + 1]]
            self._cache[word] = [self.ids[p] for p in parts]
        return self._cache[word]

    def encode(self, text: str) -> list[int]:
        return [i for piece in PIECES.findall(text) for i in self._word(piece)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.tokens[i] for i in ids)

    def char_lengths(self) -> torch.Tensor:
        return torch.tensor([float(len(t)) for t in self.tokens])

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"merges": self.merges}, f)

    @staticmethod
    def load(path: str) -> "BPE":
        with open(path) as f:
            return BPE(json.load(f)["merges"])


def fit(text: str, n_merges: int) -> BPE:
    """Greedy byte-pair encoding over the letter runs of `text`."""
    words = Counter(p for p in PIECES.findall(text) if p.isalpha() and len(p) > 1)
    split = {w: list(w) for w in words}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, n in words.items():
            parts = split[w]
            for pair in itertools.pairwise(parts):
                pairs[pair] += n
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))
        merges.append(best)
        for w, parts in split.items():
            i, out = 0, []
            while i < len(parts):
                if i + 1 < len(parts) and (parts[i], parts[i + 1]) == best:
                    out.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            split[w] = out
    return BPE(merges)


def codec_for(arch: str, data_dir: str = DATA_DIR):
    """The character codec, or the shared subword vocabulary for arch 'tf-bpe'."""
    if arch != "tf-bpe":
        return Chars()
    path = os.path.join(data_dir, "bpe.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run `python -m loose_threads.bpe` first")
    return BPE.load(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--merges", type=int, default=384)
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--corpora", default="python,gutenberg,legal")
    a = p.parse_args(argv)
    text = "\n".join(load_split(c, "train", a.data_dir) for c in a.corpora.split(","))
    bpe = fit(text, a.merges)
    bpe.save(os.path.join(a.data_dir, "bpe.json"))
    ids = bpe.encode(text)
    print(f"vocabulary {bpe.vocab} tokens; {len(text) / len(ids):.2f} characters per token on the training text")


if __name__ == "__main__":
    main()
