"""Check the party texts before anything is trained on them (#21), and write the note for the issue.

    python -m loose_threads.check_data [--data-dir data] > check.md

For every party and split: documents and characters, and whether the file matches its sha256 in PROVENANCE.json.
For every party: distinct documents (books, court opinions, source files) and their licence labels. Then the problems
it looks for, each listed under "Flags" if found:
- a file that is missing, or whose characters or sha256 differ from PROVENANCE.json;
- licence boilerplate left in the text ("Project Gutenberg", "*** START OF", "*** END OF");
- characters outside ASCII (the models' vocabulary is the 128 ASCII characters);
- the canary prefix already in the raw text (it must only appear where it is planted);
- a document listed twice, or listed under a split other than the one its position gives;
- a validation or test split far from its planned share (one document in 20, so about 5% of the characters each):
  under half or over double that, which happens when a few long documents land in one split.
Files are read directly, not through load_split, so a checksum mismatch is reported instead of stopping the check.
"""

import argparse
import hashlib
import json
import os
import re

from .data import CANARY_TEMPLATE, DATA_DIR, SPLITS

DEFAULT_CORPORA = "python,gutenberg,legal"
PLANNED_SHARE = 1 / 20  # one document in 20 goes to each of val and test
BOILERPLATE = re.compile(r"project gutenberg|\*\*\*\s*(start|end) of", re.IGNORECASE)


def split_of(index: int) -> str:
    """The split fetch_data.py assigns to the document at this position."""
    return "test" if index % 20 == 0 else "val" if index % 20 == 1 else "train"


def check(corpora: list[str], data_dir: str) -> tuple[str, list[str]]:
    """The note as markdown, and the list of flags (empty when everything is as expected)."""
    prov_path = os.path.join(data_dir, "PROVENANCE.json")
    prov = {}
    flags = []
    if os.path.exists(prov_path):
        with open(prov_path) as f:
            prov = json.load(f)
    else:
        flags.append("PROVENANCE.json is missing: no checksums or document lists to check against")
    lines = ["## Splits", "", "| party | split | documents | characters | sha256 |", "|---|---|---|---|---|"]
    summary = ["", "## Documents", "", "| party | distinct documents | licence labels |", "|---|---|---|"]
    for c in corpora:
        p = prov.get(c, {})
        sizes = {}
        for part in SPLITS:
            path = os.path.join(data_dir, f"{c}.{part}.txt")
            entry = p.get(part, {})
            if not os.path.exists(path):
                flags.append(f"{c}.{part}: file missing")
                lines.append(f"| {c} | {part} | {entry.get('docs', '?')} | missing | - |")
                continue
            with open(path, encoding="utf-8") as f:
                text = f.read()
            sizes[part] = len(text)
            digest = hashlib.sha256(text.encode()).hexdigest()
            if "sha256" not in entry:
                status = "not listed"
            elif digest == entry["sha256"]:
                status = "matches"
            else:
                status = "**differs**"
                flags.append(f"{c}.{part}: sha256 differs from PROVENANCE.json")
            if "chars" in entry and entry["chars"] != len(text):
                flags.append(f"{c}.{part}: {len(text):,} characters, PROVENANCE.json says {entry['chars']:,}")
            if not text:
                flags.append(f"{c}.{part}: empty")
            hits = BOILERPLATE.findall(text)
            if hits:
                flags.append(f"{c}.{part}: {len(hits)} licence boilerplate match(es), e.g. {hits[0]!r}")
            non_ascii = sorted({ch for ch in text if ord(ch) > 127})
            if non_ascii:
                flags.append(f"{c}.{part}: {len(non_ascii)} non-ASCII character(s), e.g. {non_ascii[:5]}")
            if CANARY_TEMPLATE.strip() in text.lower():
                flags.append(f"{c}.{part}: the canary prefix {CANARY_TEMPLATE.strip()!r} is already in the raw text")
            lines.append(f"| {c} | {part} | {entry.get('docs', '?')} | {len(text):,} | {status} |")
        total = sum(sizes.values())
        for part in ("val", "test"):
            share = sizes.get(part, 0) / total if total else 0
            if part in sizes and not PLANNED_SHARE / 2 <= share <= PLANNED_SHARE * 2:
                flags.append(f"{c}.{part}: {100 * share:.1f}% of the party's characters (planned about 5%)")
        docs = p.get("docs", [])
        ids = [d.get("id") for d in docs]
        if len(set(ids)) != len(ids):
            flags.append(f"{c}: {len(ids) - len(set(ids))} document id(s) listed more than once")
        misplaced = [d.get("id") for i, d in enumerate(docs) if d.get("split", split_of(i)) != split_of(i)]
        if misplaced:
            flags.append(f"{c}: {len(misplaced)} document(s) listed under the wrong split, e.g. {misplaced[0]}")
        for part in SPLITS:
            listed = sum(split_of(i) == part for i in range(len(docs)))
            if docs and "docs" in p.get(part, {}) and listed != p[part]["docs"]:
                flags.append(f"{c}.{part}: {listed} documents in the list, {p[part]['docs']} in the split's count")
        labels = ", ".join(f"{k}: {v}" for k, v in sorted(p.get("licence_labels", {}).items(), key=str)) or "?"
        summary.append(f"| {c} | {len(set(ids)) if docs else '?'} | {labels} |")
    lines += summary
    lines += ["", "## Flags", ""] + ([f"- {f}" for f in flags] or ["- none"])
    return "\n".join(lines), flags


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--corpora", default=DEFAULT_CORPORA)
    a = p.parse_args(argv)
    note, _ = check(a.corpora.split(","), a.data_dir)
    print(note)


if __name__ == "__main__":
    main()
