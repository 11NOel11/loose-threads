"""Party texts: loading the document-level splits, planting canaries, and the mixed re-split.

Each party's text lives in data/{name}.{train,val,test}.txt, written by scripts/fetch_data.py together with
data/PROVENANCE.json (a sha256 for every file). Characters are ASCII, so a character is its own token (0-127).
"""

import hashlib
import json
import os
import random

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
SPLITS = ("train", "val", "test")
CANARY_TEMPLATE = "the secret code is "


def load_split(name: str, part: str, data_dir: str = DATA_DIR) -> str:
    """Read one split and check it against PROVENANCE.json when that file lists a hash for it."""
    path = os.path.join(data_dir, f"{name}.{part}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run `python -I scripts/fetch_data.py` from the repo root")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    prov_path = os.path.join(data_dir, "PROVENANCE.json")
    if os.path.exists(prov_path):
        with open(prov_path) as f:
            expected = json.load(f).get(name, {}).get(part, {}).get("sha256")
        if expected and hashlib.sha256(text.encode()).hexdigest() != expected:
            raise ValueError(f"{path} does not match its sha256 in PROVENANCE.json")
    return text


def make_secret(seed: int) -> str:
    """The six-digit secret for a seed. Every unit with the same seed uses the same secret."""
    rng = random.Random(1000 + seed)
    return "".join(rng.choice("0123456789") for _ in range(6))


def plant_canaries(text: str, secret: str, k: int, seed: int) -> str:
    """Insert k copies of the line `CANARY_TEMPLATE + secret` at random line boundaries (never before line 0)."""
    if k == 0:
        return text
    lines = text.split("\n")
    for p in sorted(random.Random(7 + seed).sample(range(1, len(lines)), k), reverse=True):
        lines.insert(p, CANARY_TEMPLATE + secret)
    return "\n".join(lines)


def mixed_resplit(texts: list[str], seed: int, chunk: int = 2_000) -> list[str]:
    """Pool the texts, shuffle fixed-size chunks and deal them back out in the original sizes.

    Each party keeps its amount of data but no longer differs from the others in content.
    """
    chunks = [t[i : i + chunk] for t in texts for i in range(0, len(t), chunk)]
    random.Random(99 + seed).shuffle(chunks)
    pooled = "".join(chunks)
    out, start = [], 0
    for t in texts:
        out.append(pooled[start : start + len(t)])
        start += len(t)
    return out


def build_parties(
    corpora: list[str],
    seed: int,
    k_canary: int = 0,
    canary_party: int = 0,
    small_party: int | None = None,
    mixed: bool = False,
    data_dir: str = DATA_DIR,
) -> tuple[list[dict], str]:
    """Return (parties, secret); each party is a dict with name, train, val and test text.

    small_party: index of a party whose training text is cut to a tenth (its val and test stay full size).
    mixed: re-split the training texts across parties. Not combined with canaries, because a chunk boundary
    could cut a canary line in two.
    """
    if mixed and k_canary:
        raise ValueError("the mixed re-split can cut canary lines; use k_canary=0")
    secret = make_secret(seed)
    parties = []
    for i, name in enumerate(corpora):
        train, val, test = (load_split(name, part, data_dir) for part in SPLITS)
        if i == small_party:
            train = train[: len(train) // 10]
        if i == canary_party:
            train = plant_canaries(train, secret, k_canary, seed)
        parties.append({"name": name, "train": train, "val": val, "test": test})
    if mixed:
        for p, t in zip(parties, mixed_resplit([p["train"] for p in parties], seed)):
            p["train"] = t
    return parties, secret
