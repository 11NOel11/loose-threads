"""Character n-gram language model: the classical baseline, trained from counts.

The model predicts each character from the `order - 1` characters before it. Each document is scored on its own:
its first characters see a context padded with a start symbol, so documents never borrow context from each other.
`fit` and `loss` take a list of documents; a whole text that is one document is passed as `[text]`.

Two smoothing methods, both giving a proper distribution over the vocabulary for every context:
- "add_k": add `k` to every count of the full-order context (Lidstone; k = 1 is Laplace).
- "absolute_discount": interpolated absolute discounting. Subtract `discount` from every seen count and give the
  freed mass to the next-shorter context, recursively, down to a uniform distribution over the vocabulary.

Vocabulary: pass `vocab` (for example the 128 ASCII characters the neural models use) so losses are comparable across
models; text outside it is then an error. Without it, the vocabulary is the training characters plus one unknown
symbol, so text with unseen characters still gets a finite loss.

`CharNGram.merge` adds the counts of several fitted models, which is exact: the result equals one model fitted on all
their documents together. That is how the consortium runs merge n-gram parties.

Loss is in nats per character (natural log), the same unit as the neural models. Fitting is deterministic.
"""

import math
from collections import defaultdict
from collections.abc import Iterable

SMOOTHINGS = ("add_k", "absolute_discount")
# Private-use characters, so they never clash with real text or with an ASCII vocabulary.
BOS = ""  # pads the context at the start of each document; never predicted
UNK = ""  # stands in for characters not seen in training (only without a fixed vocabulary)
ASCII = [chr(i) for i in range(128)]


def _documents(documents: Iterable[str], what: str) -> Iterable[str]:
    # A bare string would be iterated character by character, each character silently becoming its own document.
    if isinstance(documents, str):
        raise TypeError(f"{what} takes a list of documents; pass [text] for a single text")
    return documents


class CharNGram:
    """Character n-gram model. Call `fit` on training documents, then `prob`, `logprob`, `distribution` or `loss`."""

    def __init__(
        self,
        order: int,
        smoothing: str = "add_k",
        k: float = 1.0,
        discount: float = 0.75,
        vocab: Iterable[str] | None = None,
    ):
        if order < 1:
            raise ValueError(f"order must be at least 1, got {order}")
        if smoothing not in SMOOTHINGS:
            raise ValueError(f"smoothing must be one of {SMOOTHINGS}, got {smoothing!r}")
        if smoothing == "add_k" and k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if smoothing == "absolute_discount" and not 0 < discount <= 1:
            raise ValueError(f"discount must be in (0, 1], got {discount}")
        self.order, self.smoothing, self.k, self.discount = order, smoothing, k, discount
        self.fixed_vocab: tuple[str, ...] | None = None
        if vocab is not None:
            self.fixed_vocab = tuple(sorted(set(vocab)))
            if not self.fixed_vocab or any(len(c) != 1 or c in (BOS, UNK) for c in self.fixed_vocab):
                raise ValueError("vocab must be single characters, not empty, without the reserved symbols")
        self.vocab: list[str] = []
        self._known: frozenset[str] = frozenset()
        self._chars: set[str] = set()  # characters seen in training
        # Per context length m (0 .. order-1): n-gram counts keyed by context + next char, and per-context totals and
        # number of distinct next chars. add_k only needs the full-order level, so it only fills that one.
        self._ngrams: list[dict[str, int]] = []
        self._totals: list[dict[str, int]] = []
        self._types: list[dict[str, int]] = []

    def _settings(self) -> tuple:
        return self.order, self.smoothing, self.k, self.discount, self.fixed_vocab

    def fit(self, documents: Iterable[str]) -> "CharNGram":
        lengths = range(self.order) if self.smoothing == "absolute_discount" else [self.order - 1]
        ngrams = [defaultdict(int) for _ in range(self.order)]
        chars: set[str] = set()
        for doc in _documents(documents, "fit"):
            chars.update(doc)
            padded = BOS * (self.order - 1) + doc
            for i in range(self.order - 1, len(padded)):
                for m in lengths:
                    ngrams[m][padded[i - m : i + 1]] += 1
        if not chars:
            raise ValueError("no training text")
        if BOS in chars or UNK in chars:
            raise ValueError("documents must not contain the reserved characters U+E000 or U+E001")
        if self.fixed_vocab is not None and not chars <= set(self.fixed_vocab):
            raise ValueError(
                f"training text has characters outside vocab: {sorted(chars - set(self.fixed_vocab))[:10]}"
            )
        self._chars = chars
        self._ngrams = [dict(level) for level in ngrams]
        self._finish()
        return self

    def _finish(self) -> None:
        self.vocab = list(self.fixed_vocab) if self.fixed_vocab is not None else sorted(self._chars) + [UNK]
        self._known = frozenset(self.vocab)
        self._totals, self._types = [], []
        for level in self._ngrams:
            totals, types = defaultdict(int), defaultdict(int)
            for gram, count in level.items():
                totals[gram[:-1]] += count
                types[gram[:-1]] += 1
            self._totals.append(dict(totals))
            self._types.append(dict(types))

    @staticmethod
    def merge(models: list["CharNGram"]) -> "CharNGram":
        """One model with the summed counts of `models` (same settings, all fitted): exactly a fit on all their text."""
        if not models:
            raise ValueError("nothing to merge")
        first = models[0]
        if any(m._settings() != first._settings() for m in models):
            raise ValueError("models to merge must have the same order, smoothing, k, discount and vocab")
        if any(not m.vocab for m in models):
            raise RuntimeError("fit every model before merging")
        out = CharNGram(first.order, first.smoothing, first.k, first.discount, first.fixed_vocab)
        ngrams = [defaultdict(int) for _ in range(first.order)]
        for m in models:
            out._chars |= m._chars
            for level, counts in zip(ngrams, m._ngrams):
                for gram, count in counts.items():
                    level[gram] += count
        out._ngrams = [dict(level) for level in ngrams]
        out._finish()
        return out

    def _symbol(self, char: str) -> str:
        if char in self._known:
            return char
        if self.fixed_vocab is not None:
            raise ValueError(f"character {char!r} is not in the vocabulary")
        return UNK

    def prob(self, context: str, char: str) -> float:
        """Probability of `char` given the characters before it (only the last `order - 1` are used)."""
        if not self.vocab:
            raise RuntimeError("call fit first")
        char = self._symbol(char)
        context = context[len(context) - self.order + 1 :] if self.order > 1 else ""
        context = BOS * (self.order - 1 - len(context)) + "".join(map(self._symbol, context))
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

    def logprob(self, context: str, char: str) -> float:
        """Natural log of `prob`."""
        return math.log(self.prob(context, char))

    def distribution(self, context: str) -> dict[str, float]:
        """Probability of every vocabulary character (UNK included, if used) after `context`. Sums to one."""
        return {c: self.prob(context, c) for c in self.vocab}

    def loss(self, documents: Iterable[str]) -> float:
        """Mean negative log-likelihood in nats per character over all characters of all documents."""
        total, n = 0.0, 0
        for doc in _documents(documents, "loss"):
            for i, char in enumerate(doc):
                total -= self.logprob(doc[max(0, i - self.order + 1) : i], char)
                n += 1
        if n == 0:
            raise ValueError("no text to score")
        return total / n
