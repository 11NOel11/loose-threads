"""Choose the n-gram model's order and smoothing on validation text (#25).

Every setting is fitted on each party's training text and scored on its validation text, with the shared ASCII
vocabulary so the numbers are comparable with the neural models. Test text is never read. The chosen setting is the
one with the lowest validation loss averaged over the parties, so every party gets the same baseline.

    python -m loose_threads.tune_ngram                 # all three parties, from data/
    python -m loose_threads.tune_ngram --out tuning.csv

Reads data/{party}.{train,val}.txt as written by scripts/fetch_data.py. Each split is scored as one document,
the way the pipeline passes it.
"""

import argparse
import csv
import os
import sys
import time

from .ngram import ASCII, CharNGram

PARTIES = ("python", "gutenberg", "legal")
ORDERS = (3, 4, 5, 6, 7, 8)
# Each smoothing's parameter values. Counts do not depend on them, so each (party, order, smoothing) is fitted once.
GRID = {"add_k": ("k", (0.001, 0.01, 0.1, 1.0)), "absolute_discount": ("discount", (0.5, 0.75, 0.9, 1.0))}
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def tune(texts: dict[str, tuple[str, str]], orders=ORDERS, grid=GRID) -> list[dict]:
    """Validation loss for every party and setting. `texts` maps party -> (train text, validation text)."""
    rows = []
    for party, (train, val) in texts.items():
        for order in orders:
            for smoothing, (param, values) in grid.items():
                model = CharNGram(order, smoothing, vocab=ASCII).fit([train])
                for value in values:
                    setattr(model, param, value)  # only used when scoring, so no refit is needed
                    loss = model.loss([val])
                    rows.append(
                        {
                            "party": party,
                            "order": order,
                            "smoothing": smoothing,
                            "param": param,
                            "value": value,
                            "val_loss": loss,
                        }
                    )
    return rows


def choose(rows: list[dict]) -> dict:
    """The setting with the lowest validation loss averaged over parties, with that mean and each party's loss."""
    parties = sorted({r["party"] for r in rows})
    by_setting: dict[tuple, dict[str, float]] = {}
    for r in rows:
        by_setting.setdefault((r["order"], r["smoothing"], r["param"], r["value"]), {})[r["party"]] = r["val_loss"]
    complete = {s: losses for s, losses in by_setting.items() if len(losses) == len(parties)}
    best = min(complete, key=lambda s: (sum(complete[s].values()) / len(parties), s))
    order, smoothing, param, value = best
    mean = sum(complete[best].values()) / len(parties)
    return {
        "order": order,
        "smoothing": smoothing,
        "param": param,
        "value": value,
        "mean_val_loss": mean,
        "per_party": complete[best],
    }


def markdown(rows: list[dict]) -> str:
    """A table for the issue: one row per order, one column per smoothing setting, mean validation loss over parties.

    Every cell must have a row for every party. A missing row raises ValueError rather than printing a mean over
    fewer parties (or skipping the cell), because a table with a quietly wrong or missing number would reach the
    report looking complete.
    """
    parties = sorted({r["party"] for r in rows})
    orders = sorted({r["order"] for r in rows})
    columns = sorted({(r["smoothing"], r["param"], r["value"]) for r in rows})
    total: dict[tuple, float] = {}
    seen: dict[tuple, set[str]] = {}
    for r in rows:
        key = (r["order"], r["smoothing"], r["param"], r["value"])
        total[key] = total.get(key, 0.0) + r["val_loss"]
        seen.setdefault(key, set()).add(r["party"])
    for order in orders:
        for c in columns:
            missing = sorted(set(parties) - seen.get((order, *c), set()))
            if missing:
                raise ValueError(f"no validation loss for {', '.join(missing)} at order {order}, {c[0]} {c[1]}={c[2]}")
    mean = {key: value / len(parties) for key, value in total.items()}
    head = "| order | " + " | ".join(f"{'add-k' if s == 'add_k' else 'abs'} {p}={v}" for s, p, v in columns) + " |"
    lines = [head, "|" + "---|" * (len(columns) + 1)]
    for order in orders:
        lines.append(f"| {order} | " + " | ".join(f"{mean[(order, *c)]:.3f}" for c in columns) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--parties", nargs="+", default=list(PARTIES))
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--out", help="also write every row to this CSV file")
    a = p.parse_args(argv)
    texts = {}
    for party in a.parties:
        parts = []
        for split in ("train", "val"):
            with open(os.path.join(a.data_dir, f"{party}.{split}.txt"), encoding="utf-8") as f:
                parts.append(f.read())
        texts[party] = tuple(parts)
    start = time.time()
    rows = tune(texts)
    if a.out:
        with open(a.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Mean validation loss (nats/char) over {', '.join(sorted(texts))}:\n")
    print(markdown(rows))
    best = choose(rows)
    per_party = ", ".join(f"{k} {v:.3f}" for k, v in sorted(best["per_party"].items()))
    print(
        f"\nChosen: order {best['order']}, {best['smoothing']} {best['param']}={best['value']}: "
        f"mean {best['mean_val_loss']:.3f} ({per_party}). {time.time() - start:.0f} s.",
        file=sys.stdout,
    )


if __name__ == "__main__":
    main()
