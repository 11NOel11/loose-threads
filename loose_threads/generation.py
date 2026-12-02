"""Whose style does a model's sampled text copy, and does the canary show up in it?

Every neural unit stores three samples of 300 tokens (300 characters; about 460 for the subword model), one prompted
with the start of each party's test text. A model trained on one party alone is scored only on its own party's prompt.
Each sample is attributed to the party whose own 5-gram model (fitted on that party's training text) gives it the
highest likelihood. A merged model that serves every party well should continue each prompt in that prompt's style.

    python -m loose_threads.generation runs/main [--data-dir data]

Prints, per arch and unit kind (local, pooled, consortium at each H, mixed), the share of samples attributed to the
prompting party, and the number of samples containing the canary text or the secret.

    python -m loose_threads.generation runs/main --study [--prefixes 5 --samples 3 --length 300] [--json out.json]

The study samples afresh from each unit's checkpoint: for every party it prompts with --prefixes held-out prefixes
(64 characters from the start of evenly spaced lines of the party's test text) and draws --samples continuations of
--length characters for each (sampling at temperature 0.8, not greedy decoding; a subword model samples --length
tokens, which is at least as many characters, and is cut to --length characters so every arch is compared on the same
amount of text). A model trained on one party alone is prompted with its own party's text only. Per arch, unit kind
and party it reports, averaged over seeds:
- char JS: Jensen-Shannon divergence (bits) between the samples' character distribution and the party's whole test
  text's (the same reference for every row: a short reference would push the divergence up by itself);
- 3-gram JS: the same for character 3-grams, which is sensitive to order;
- distinct 4-grams: the share of the samples' 4-grams that are distinct (diversity; repetitive text scores low);
- longest overlap: the longest stretch of a sample that occurs verbatim in the party's training text (memorisation),
  mean and max over samples;
- own style: the share of samples attributed to the prompting party, as above.
A "real text" row per party scores as many real chunks of held-out text, of the same length, as each model row has
samples (--prefixes x --samples, from evenly spaced lines), as the reference for each measure: what a model that
writes exactly like the party would score with that many samples.
"""

import argparse
import glob
import json
import os
import statistics
from collections import Counter, defaultdict

from .canary import CANARY_TEMPLATE
from .data import DATA_DIR, load_split
from .describe import char_dist, js_divergence
from .ngram import ASCII, CharNGram

PREFIX_CHARS = 64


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


def ngram_dist(texts: list[str], n: int) -> dict[str, float]:
    counts = Counter(t[i : i + n] for t in texts for i in range(len(t) - n + 1))
    total = sum(counts.values())
    return {g: c / total for g, c in counts.items()}


def distinct_share(texts: list[str], n: int = 4) -> float:
    grams = [t[i : i + n] for t in texts for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def longest_overlap(sample: str, train: str) -> int:
    """Length of the longest substring of `sample` that occurs in `train`. If a stretch of length L occurs, so does
    one of length L - 1, so the length is found by binary search."""

    def occurs(length: int) -> bool:
        return any(sample[i : i + length] in train for i in range(len(sample) - length + 1))

    lo, hi = 0, len(sample)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if occurs(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def prefixes(text: str, n: int, length: int) -> list[tuple[str, str]]:
    """n (prefix, true continuation) pairs from the starts of evenly spaced lines of held-out text."""
    pairs = []
    for j in range(n):
        pos = j * len(text) // n
        newline = text.find("\n", pos) if j else -1
        start = newline + 1 if newline >= 0 else pos
        pairs.append((text[start : start + PREFIX_CHARS], text[start + PREFIX_CHARS : start + PREFIX_CHARS + length]))
    return pairs


def measures(samples: list[str], real: str, train: str, models: list[CharNGram], party: int) -> dict:
    overlaps = [longest_overlap(s, train) for s in samples]
    return {
        "samples": len(samples),
        "char_js": js_divergence(char_dist("".join(samples)), char_dist(real)),
        "ngram_js": js_divergence(ngram_dist(samples, 3), ngram_dist([real], 3)),
        "distinct_4": distinct_share(samples),
        "overlap_mean": statistics.mean(overlaps),
        "overlap_max": max(overlaps),
        "own_style": sum(attribute(s, models) == party for s in samples) / len(samples),
    }


def study(run_dir: str, data_dir: str, n_prefixes: int, n_samples: int, length: int, device="cpu") -> list[dict]:
    """One row per (unit, party) sampled from the checkpoints, plus a real-text row per party."""
    import torch

    from .bpe import codec_for
    from .train import initial_model, sample

    results = []
    for path in sorted(glob.glob(os.path.join(run_dir, "results", "*.json"))):
        with open(path) as f:
            r = json.load(f)
        # canary units (k > 0) trained on text with the planted secret: keep them out so every row is a k=0 model
        a = r["args"]
        if a["arch"] != "ngram" and a["k"] == 0 and os.path.exists(os.path.join(run_dir, "ckpt", r["id"] + ".pt")):
            results.append(r)
    if not results:
        return []
    corpora = results[0]["corpora"]
    train_texts = [load_split(c, "train", data_dir) for c in corpora]
    tests = [load_split(c, "test", data_dir) for c in corpora]
    models = [party_model(t) for t in train_texts]
    pairs = [prefixes(t, n_prefixes, length) for t in tests]
    rows = []
    for p, name in enumerate(corpora):
        # as many real chunks as a model row has samples, so both are scored with the same amount of text
        conts = [cont for _, cont in prefixes(tests[p], n_prefixes * n_samples, length)]
        rows.append(
            {
                "arch": "real text",
                "units": "",
                "seed": None,
                "party": name,
                **measures(conts, tests[p], train_texts[p], models, p),
            }
        )
    for r in results:
        a = r["args"]
        codec = codec_for(a["arch"], data_dir)
        model = initial_model(a["arch"], a["seed"], device, codec.vocab)
        ckpt = os.path.join(run_dir, "ckpt", r["id"] + ".pt")
        model.load_state_dict(torch.load(ckpt, map_location=device))
        for p, name in enumerate(corpora):
            if a["kind"] == "local" and p != a["party"]:
                continue  # that model never saw the other parties' text
            samples = [
                sample(model, prefix, length, 1000 * a["seed"] + 10 * j + s, device, codec=codec)[:length]
                for j, (prefix, _) in enumerate(pairs[p])
                for s in range(n_samples)
            ]
            rows.append(
                {
                    "arch": a["arch"],
                    "units": unit_label(a),
                    "seed": a["seed"],
                    "party": name,
                    **measures(samples, tests[p], train_texts[p], models, p),
                }
            )
    return rows


STUDY_COLUMNS = ("char_js", "ngram_js", "distinct_4", "overlap_mean", "overlap_max", "own_style")


def study_table(rows: list[dict]) -> str:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["arch"] != "real text", r["arch"], r["units"], r["party"])].append(r)
    lines = [
        (
            "| arch | units | party | samples | char JS (bits) | 3-gram JS (bits) | distinct 4-grams | longest overlap "
            "with training text (mean / max chars) | own style |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (_, arch, units, party), rs in sorted(groups.items()):
        m = {c: statistics.mean(r[c] for r in rs) for c in STUDY_COLUMNS}
        n = sum(r["samples"] for r in rs)
        lines.append(
            f"| {arch} | {units} | {party} | {n} | {m['char_js']:.3f} | {m['ngram_js']:.3f} | {m['distinct_4']:.2f} "
            f"| {m['overlap_mean']:.1f} / {max(r['overlap_max'] for r in rs)} | {100 * m['own_style']:.0f}% |"
        )
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("run_dir")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--study", action="store_true", help="sample afresh from the checkpoints and measure the samples")
    p.add_argument("--prefixes", type=int, default=5, help="held-out prefixes per party (--study)")
    p.add_argument("--samples", type=int, default=3, help="sampled continuations per prefix (--study)")
    p.add_argument("--length", type=int, default=300, help="tokens per continuation (--study)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", help="also write the study's rows here (--study)")
    a = p.parse_args(argv)
    if a.study:
        rows = study(a.run_dir, a.data_dir, a.prefixes, a.samples, a.length, a.device)
        if a.json:
            os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
            with open(a.json, "w") as f:
                json.dump(rows, f, indent=1)
        print(study_table(rows))
        return
    print("| arch | units | samples | continues in the prompt's style | contains canary text | contains secret |")
    print("|---|---|---|---|---|---|")
    for (arch, label), c in analyse(a.run_dir, a.data_dir).items():
        share = 100 * c["own_style"] / c["samples"]
        print(f"| {arch} | {label} | {c['samples']} | {share:.0f}% | {c['canary_text']} | {c['secret']} |")


if __name__ == "__main__":
    main()
