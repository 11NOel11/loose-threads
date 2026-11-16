"""Character n-gram language model: the classical baseline, trained from counts.

The model predicts each character from the `order - 1` characters before it. Each document is scored on its own:
its first characters see a context padded with a start symbol, so documents never borrow context from each other.

Two smoothing methods, both giving a proper distribution over the vocabulary for every context:
- "add_k": add `k` to every count of the full-order context (Lidstone; k = 1 is Laplace).
- "absolute_discount": interpolated absolute discounting. Subtract `discount` from every seen count and give the
  freed mass to the next-shorter context, recursively, down to a uniform distribution over the vocabulary.

The vocabulary is the training characters plus one unknown symbol, so text with unseen characters gets a finite loss.
Loss is in nats per character (natural log), the same unit as the neural models. Fitting is deterministic.
"""

import math
from collections import defaultdict
from collections.abc import Iterable

SMOOTHINGS = ("add_k", "absolute_discount")
BOS = "\x02"  # pads the context at the start of each document; never predicted
UNK = "\x00"  # stands in for characters not seen in training


class CharNGram:
    """Character n-gram model. Call `fit` on training documents, then `prob`, `distribution` or `loss`."""

    def __init__(self, order: int, smoothing: str = "add_k", k: float = 1.0, discount: float = 0.75):
        if order < 1:
            raise ValueError(f"order must be at least 1, got {order}")
        if smoothing not in SMOOTHINGS:
            raise ValueError(f"smoothing must be one of {SMOOTHINGS}, got {smoothing!r}")
        if smoothing == "add_k" and k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if smoothing == "absolute_discount" and not 0 < discount <= 1:
            raise ValueError(f"discount must be in (0, 1], got {discount}")
        self.order, self.smoothing, self.k, self.discount = order, smoothing, k, discount
        self.vocab: list[str] = []
        self._known: frozenset[str] = frozenset()
        # Per context length m (0 .. order-1): n-gram counts keyed by context + next char, and per-context totals and
        # number of distinct next chars. add_k only needs the full-order level, so it only stores that one.
        self._ngrams: list[dict[str, int]] = []
        self._totals: list[dict[str, int]] = []
        self._types: list[dict[str, int]] = []

    def fit(self, documents: Iterable[str]) -> "CharNGram":
        lengths = range(self.order) if self.smoothing == "absolute_discount" else [self.order - 1]
        ngrams = [defaultdict(int) for _ in range(self.order)]
        chars: set[str] = set()
        for doc in documents:
            if BOS in doc or UNK in doc:
                raise ValueError("documents must not contain the reserved characters \\x00 or \\x02")
            chars.update(doc)
            padded = BOS * (self.order - 1) + doc
            for i in range(self.order - 1, len(padded)):
                for m in lengths:
                    ngrams[m][padded[i - m : i + 1]] += 1
        if not chars:
            raise ValueError("no training text")
        self.vocab = sorted(chars) + [UNK]
        self._known = frozenset(self.vocab)
        self._ngrams = [dict(level) for level in ngrams]
        self._totals, self._types = [], []
        for level in self._ngrams:
            totals, types = defaultdict(int), defaultdict(int)
            for gram, count in level.items():
                totals[gram[:-1]] += count
                types[gram[:-1]] += 1
            self._totals.append(dict(totals))
            self._types.append(dict(types))
        return self

    def prob(self, context: str, char: str) -> float:
        """Probability of `char` given the characters before it (only the last `order - 1` are used)."""
        if not self.vocab:
            raise RuntimeError("call fit first")
        known = self._known
        char = char if char in known else UNK
        context = "".join(c if c in known or c == BOS else UNK for c in context)
        context = (BOS * (self.order - 1) + context)[len(context) :] if self.order > 1 else ""
        if self.smoothing == "add_k":
            m = self.order - 1
            count = self._ngrams[m].get(context + char, 0)
            total = self._totals[m].get(context, 0)
            return (count + self.k) / (total + self.k * len(self.vocab))
        p = 1.0 / len(self.vocab)
        for m in range(self.order):  # shortest context first; each level interpolates with the one below
            ctx = context[len(context) - m :] if m else ""
            total = self._totals[m].get(ctx, 0)
            if total == 0:
                continue  # unseen context: all mass goes to the shorter context
            count = self._ngrams[m].get(ctx + char, 0)
            p = max(count - self.discount, 0) / total + self.discount * self._types[m][ctx] / total * p
        return p

    def distribution(self, context: str) -> dict[str, float]:
        """Probability of every vocabulary character (UNK included) after `context`. Sums to one."""
        return {c: self.prob(context, c) for c in self.vocab}

    def loss(self, documents: Iterable[str]) -> float:
        """Mean negative log-likelihood in nats per character over all characters of all documents."""
        total, n = 0.0, 0
        for doc in documents:
            for i, char in enumerate(doc):
                total -= math.log(self.prob(doc[max(0, i - self.order + 1) : i], char))
                n += 1
        if n == 0:
            raise ValueError("no text to score")
        return total / n
