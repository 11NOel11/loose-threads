"""Where does merging cost the most: which party, which kinds of character, which positions in a line?

For every seed, the consortium at each H (equal sizes, different texts, no canary) is compared with the pooled
model on each party's test text. Every predicted character is grouped by its class (letter, digit, space, newline,
other) and by its position in its line (first character, 2-5, 6-20, after 20), and the table gives the mean extra
loss of the consortium over the pooled model in each group, in nats per character, as mean and sd over seeds.

    python -m loose_threads.errors runs/main [--data-dir data] [--device cuda]
"""

import argparse
import glob
import json
import os
import statistics
from collections import defaultdict

import torch
import torch.nn.functional as F

from .data import DATA_DIR, load_split
from .models import SEQ
from .train import initial_model, to_ids

CLASS_NAMES = ["letter", "digit", "space", "newline", "other"]
POSITION_NAMES = ["1st", "2-5", "6-20", ">20"]


def char_class(c: str) -> int:
    return 0 if c.isalpha() else 1 if c.isdigit() else 2 if c == " " else 3 if c == "\n" else 4


def line_position(i: int, text: str, last_newline: list[int]) -> int:
    col = i - last_newline[i]  # 1 for the first character of a line
    return 0 if col == 1 else 1 if col <= 5 else 2 if col <= 20 else 3


@torch.no_grad()
def char_losses(model, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Loss of every predicted character (non-overlapping windows, as in train.eval_loss) and its index."""
    model.eval()
    starts = list(range(0, len(data) - SEQ - 1, SEQ))
    losses, index = [], []
    for i in range(0, len(starts), 256):
        s = torch.tensor(starts[i : i + 256], device=data.device)
        offs = torch.arange(SEQ, device=data.device)
        x, y = data[s[:, None] + offs], data[s[:, None] + offs + 1]
        logits = model(x)
        losses.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").cpu())
        index.append((s[:, None] + offs + 1).reshape(-1).cpu())
    return torch.cat(losses), torch.cat(index)


def groups(text: str, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    last, seen = [], -1
    for i, c in enumerate(text):
        last.append(seen)
        if c == "\n":
            seen = i
    cls = torch.tensor([char_class(text[i]) for i in index.tolist()])
    pos = torch.tensor([line_position(i, text, last) for i in index.tolist()])
    return cls, pos


def analyse(run_dir: str, data_dir: str, device) -> dict:
    results = []
    for path in glob.glob(os.path.join(run_dir, "results", "*.json")):
        with open(path) as f:
            r = json.load(f)
        a = r["args"]
        if a["arch"] in ("lstm", "tf") and a["k"] == 0 and a["small"] < 0 and not a["mixed"] and a["kind"] != "local":
            results.append(r)
    corpora = results[0]["corpora"]
    texts = [load_split(c, "test", data_dir) for c in corpora]
    data = [to_ids(t, device) for t in texts]
    meta = [groups(t, char_losses(initial_model("lstm", 0, device), d)[1]) for t, d in zip(texts, data)]
    per_unit = {}
    for r in results:
        a = r["args"]
        model = initial_model(a["arch"], a["seed"], device)
        model.load_state_dict(torch.load(os.path.join(run_dir, "ckpt", r["id"] + ".pt"), map_location=device))
        per_unit[(a["arch"], a["seed"], a["kind"], a["H"] if a["kind"] == "consortium" else None)] = [
            char_losses(model, d)[0] for d in data
        ]
    table = defaultdict(list)  # (arch, H, party, axis, group) -> per-seed extra loss
    for (arch, seed, kind, H), losses in per_unit.items():
        pooled = per_unit.get((arch, seed, "pooled", None))
        if kind != "consortium" or pooled is None:
            continue
        for p, (cls, pos) in enumerate(meta):
            extra = losses[p] - pooled[p]
            for axis, labels, names in (("class", cls, CLASS_NAMES), ("position", pos, POSITION_NAMES)):
                for g, name in enumerate(names):
                    mask = labels == g
                    if mask.any():
                        table[(arch, H, corpora[p], axis, name)].append(extra[mask].mean().item())
    return dict(table)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("run_dir")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    table = analyse(a.run_dir, a.data_dir, torch.device(a.device))
    print("| arch | H | party | by | group | extra loss vs pooled (nats/char) |")
    print("|---|---|---|---|---|---|")
    for (arch, H, party, axis, name), xs in sorted(table.items(), key=lambda kv: tuple(map(str, kv[0]))):
        sd = statistics.stdev(xs) if len(xs) > 1 else float("nan")
        print(f"| {arch} | {H} | {party} | {axis} | {name} | {statistics.mean(xs):+.3f} ± {sd:.3f} (n={len(xs)}) |")


if __name__ == "__main__":
    main()
