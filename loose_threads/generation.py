"""Whose style does a model's sampled text copy, and does the canary show up in it?

Every neural unit stores three samples of 300 tokens (300 characters; about 460 for the subword model), one prompted
with the start of each party's test text. A model trained on one party alone is scored only on its own party's prompt.
Each sample is attributed to the party whose own 5-gram model (fitted on that party's training text) gives it the
highest likelihood. A merged model that serves every party well should continue each prompt in that prompt's style.

    python -m loose_threads.generation runs/main [--data-dir data]

Prints, per arch and unit kind (local, pooled, consortium at each H, mixed), the share of samples attributed to the
prompting party, and the number of samples containing the canary text or the secret.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

from .canary import CANARY_TEMPLATE
from .data import DATA_DIR, load_split
from .ngram import ASCII, CharNGram


def party_model(text: str) -> CharNGram:
    return CharNGram(5, "absolute_discount", discount=0.9, vocab=ASCII).fit([text])


def attribute(sample: str, models: list[CharNGram]) -> int:
    """Index of the party model with the lowest loss on the sample."""
    losses = [m.loss([sample]) for m in models]
    return losses.index(min(losses))


def unit_label(a: dict) -> str:
    label = a["kind"] if a["kind"] != "consortium" else f"H={a['H']}"
    if a["mixed"]:
        label += " mixed"
    if a["small"] >= 0:
        label += " small"
    return label


def analyse(run_dir: str, data_dir: str) -> dict:
    results = []
    for path in glob.glob(os.path.join(run_dir, "results", "*.json")):
        with open(path) as f:
            r = json.load(f)
        if r.get("samples"):
            results.append(r)
    if not results:
        return {}
    corpora = results[0]["corpora"]
    models = [party_model(load_split(c, "train", data_dir)) for c in corpora]
    table = defaultdict(lambda: {"samples": 0, "own_style": 0, "canary_text": 0, "secret": 0})
    for r in results:
        a = r["args"]
        cell = table[(a["arch"], unit_label(a))]
        for prompt_party, s in enumerate(r["samples"]):
            if a["kind"] == "local" and prompt_party != a["party"]:
                continue  # that model never saw the other parties' text
            cell["samples"] += 1
            cell["own_style"] += attribute(s, models) == prompt_party
            cell["canary_text"] += CANARY_TEMPLATE.strip() in s
            cell["secret"] += r["secret"] in s
    return dict(sorted(table.items()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("run_dir")
    p.add_argument("--data-dir", default=DATA_DIR)
    a = p.parse_args(argv)
    print("| arch | units | samples | continues in the prompt's style | contains canary text | contains secret |")
    print("|---|---|---|---|---|---|")
    for (arch, label), c in analyse(a.run_dir, a.data_dir).items():
        share = 100 * c["own_style"] / c["samples"]
        print(f"| {arch} | {label} | {c['samples']} | {share:.0f}% | {c['canary_text']} | {c['secret']} |")


if __name__ == "__main__":
    main()
