"""Describe the three party texts: size, character make-up, and how much they overlap.

    python -m loose_threads.describe [--data-dir data] > docs/data_description.md

Overlap is measured two ways: the Jensen-Shannon divergence between two parties' character distributions (0 bits
means identical, 1 bit means no character in common), and the share of one party's distinct 5-character strings
in its test text that also occur in another party's training text.
"""

import argparse
import json
import math
import os
from collections import Counter

from .data import DATA_DIR, SPLITS, load_split
from .train import DEFAULT_CORPORA

CLASSES = {
    "letters": str.isalpha,
    "digits": str.isdigit,
    "spaces": lambda c: c == " ",
    "newlines": lambda c: c == "\n",
    "other": lambda c: not (c.isalnum() or c in " \n"),
}


def char_dist(text: str) -> dict[str, float]:
    counts = Counter(text)
    return {c: n / len(text) for c, n in counts.items()}


def entropy_bits(dist: dict[str, float]) -> float:
    return -sum(p * math.log2(p) for p in dist.values())


def js_divergence(p: dict[str, float], q: dict[str, float]) -> float:
    m = {c: 0.5 * (p.get(c, 0) + q.get(c, 0)) for c in set(p) | set(q)}
    return 0.5 * sum(p[c] * math.log2(p[c] / m[c]) for c in p) + 0.5 * sum(q[c] * math.log2(q[c] / m[c]) for c in q)


def ngrams(text: str, n: int = 5) -> set[str]:
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def describe(corpora: list[str], data_dir: str) -> str:
    texts = {c: {part: load_split(c, part, data_dir) for part in SPLITS} for c in corpora}
    prov_path = os.path.join(data_dir, "PROVENANCE.json")
    prov = {}
    if os.path.exists(prov_path):
        with open(prov_path) as f:
            prov = json.load(f)
    lines = ["## Size and characters (training text)", ""]
    lines.append("| party | train / val / test chars | documents | " + " | ".join(CLASSES) + " | distinct | entropy |")
    lines.append("|---|---|---|" + "---|" * len(CLASSES) + "---|---|")
    dists = {}
    for c in corpora:
        train = texts[c]["train"]
        dists[c] = char_dist(train)
        sizes = " / ".join(f"{len(texts[c][part]):,}" for part in SPLITS)
        docs = prov.get(c, {}).get("docs_used", "?")
        shares = " | ".join(f"{100 * sum(map(f, train)) / len(train):.1f}%" for f in CLASSES.values())
        lines.append(f"| {c} | {sizes} | {docs} | {shares} | {len(dists[c])} | {entropy_bits(dists[c]):.2f} bits |")
    lines += ["", "## Overlap between parties", ""]
    lines.append("Jensen-Shannon divergence of character distributions (bits; 0 = identical):")
    lines.append("")
    lines.append("| | " + " | ".join(corpora) + " |")
    lines.append("|---|" + "---|" * len(corpora))
    for a in corpora:
        lines.append(f"| {a} | " + " | ".join(f"{js_divergence(dists[a], dists[b]):.3f}" for b in corpora) + " |")
    lines += ["", "Share of a party's distinct test 5-grams (row) found in a party's training text (column):", ""]
    lines.append("| | " + " | ".join(corpora) + " |")
    lines.append("|---|" + "---|" * len(corpora))
    train_grams = {c: ngrams(texts[c]["train"]) for c in corpora}
    for a in corpora:
        test_grams = ngrams(texts[a]["test"])
        row = [f"{100 * len(test_grams & train_grams[b]) / len(test_grams):.1f}%" for b in corpora]
        lines.append(f"| {a} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--corpora", default=DEFAULT_CORPORA)
    a = p.parse_args(argv)
    print(describe(a.corpora.split(","), a.data_dir))


if __name__ == "__main__":
    main()
