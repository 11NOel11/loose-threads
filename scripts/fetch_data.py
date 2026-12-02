"""Build the three party corpora (about 2M ASCII characters each) and record their provenance.

- gutenberg: Project Gutenberg books from the Common Pile, licence boilerplate stripped, at most PER_DOC
  characters from each book so that no single book dominates.
- legal: US court opinions from the Common Pile (Caselaw Access Project), every STRIDE-th opinion from a
  longer stretch of the shard so that the slice spans several reporter volumes.
- python: Python standard-library source, frozen to files that are kept in the repository
  (data/python.{train,val,test}.txt). The standard library's file list differs between builds of the same Python
  version (a Linux conda build and a macOS build of 3.11.15 give different files), so rebuilding it would not give
  the same text everywhere. By default this script keeps the frozen files and checks their sha256 values;
  --rebuild-python builds the party from the running interpreter instead.

Documents, not character ranges, are assigned to splits: document i goes to test if i % 20 == 0, to val if
i % 20 == 1, otherwise to train. So no document is cut across splits and test spans many documents.

Writes data/{name}.{train,val,test}.txt for each party and data/PROVENANCE.json (sha256 of every file). Run from the repo root on a compute node:
    python -I scripts/fetch_data.py
"""

import hashlib
import json
import os
import random
import re
import sys
import sysconfig
import urllib.request
import zlib

NCHARS = 2_000_000
SOURCES = {
    "gutenberg": "https://huggingface.co/datasets/common-pile/project_gutenberg/resolve/main/v0/documents/00000_pg.jsonl.gz",
    "legal": "https://huggingface.co/datasets/common-pile/caselaw_access_project/resolve/main/cap_00000.jsonl.gz",
}
FETCH_BYTES = {"gutenberg": 60_000_000, "legal": 40_000_000}  # compressed bytes read from the start of each shard
PER_DOC = 15_000  # gutenberg: characters kept per book (about 130 books in 2M characters)
MIN_DOC = 20_000  # gutenberg: skip very short texts
STRIDE = 8  # legal: keep every STRIDE-th opinion
START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.IGNORECASE)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", re.IGNORECASE)


def ascii_only(text):
    return "".join(c for c in text if ord(c) < 128)


def strip_gutenberg(text):
    """Keep the text between the START and END markers when they exist; drop remaining licence lines."""
    m = START.search(text)
    if m:
        text = text[m.end() :]
    m = END.search(text)
    if m:
        text = text[: m.start()]
    return "\n".join(ln for ln in text.split("\n") if "project gutenberg" not in ln.lower())


def stream_records(url, nbytes):
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}", "User-Agent": "ai2210-coursework"})
    raw = urllib.request.urlopen(req, timeout=300).read()
    text = zlib.decompressobj(31).decompress(raw).decode("utf-8", errors="ignore")
    for line in text.split("\n")[:-1]:  # the last line may be cut off by the byte range
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def build_gutenberg():
    out, docs, n = [], [], 0
    for r in stream_records(SOURCES["gutenberg"], FETCH_BYTES["gutenberg"]):
        t = ascii_only(strip_gutenberg(r["text"])).strip()
        if len(t) < MIN_DOC:
            continue
        start = (len(t) - PER_DOC) // 2 if len(t) > PER_DOC else 0  # middle of the book, away from front matter
        piece = t[start : start + PER_DOC]
        out.append(piece)
        n += len(piece) + 1
        docs.append({"id": r.get("id"), "license": (r.get("metadata") or {}).get("license"), "chars": len(piece)})
        if n >= NCHARS:
            break
    return out, docs


def build_legal():
    out, docs, n = [], [], 0
    for i, r in enumerate(stream_records(SOURCES["legal"], FETCH_BYTES["legal"])):
        if i % STRIDE:
            continue
        t = ascii_only(r["text"]).strip()
        out.append(t)
        n += len(t) + 1
        docs.append({"id": r.get("id"), "license": (r.get("metadata") or {}).get("license"), "chars": len(t)})
        if n >= NCHARS:
            break
    return out, docs


def build_python():
    root = sysconfig.get_paths()["stdlib"]
    files = sorted(
        os.path.join(d, f)
        for d, _, fs in os.walk(root)
        for f in fs
        if f.endswith(".py") and "site-packages" not in d and "test" not in d
    )
    random.Random(0).shuffle(files)
    out, docs, n = [], [], 0
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                t = ascii_only(fh.read())
        except (UnicodeDecodeError, OSError):
            continue
        out.append(t)
        n += len(t)
        docs.append({"id": os.path.relpath(f, root), "license": "PSF-2.0", "chars": len(t)})
        if n >= NCHARS:
            break
    return out, docs


def frozen_python(old):
    """The python entry of an existing PROVENANCE.json, after checking the frozen files against its sha256 values.
    None if there is no entry or a file is missing (then the party is built from the running interpreter)."""
    entry = (old or {}).get("python")
    paths = {part: f"data/python.{part}.txt" for part in ("train", "val", "test")}
    if not entry or not all(os.path.exists(p) for p in paths.values()):
        return None
    for part, path in paths.items():
        with open(path, "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        if got != entry[part]["sha256"]:
            sys.exit(
                f"{path} does not match data/PROVENANCE.json (sha256 {got[:12]}, expected "
                f"{entry[part]['sha256'][:12]}). Restore it with git, or pass --rebuild-python."
            )
    return entry


def summary(docs):
    licences = {}
    for d in docs:
        licences[d["license"]] = licences.get(d["license"], 0) + 1
    return {"docs_used": len(docs), "licence_labels": licences, "docs": docs}


def split_name(i):
    return "test" if i % 20 == 0 else "val" if i % 20 == 1 else "train"


def main(argv=None):
    rebuild_python = "--rebuild-python" in (sys.argv[1:] if argv is None else argv)
    os.makedirs("data", exist_ok=True)
    old = None
    if os.path.exists("data/PROVENANCE.json"):
        with open("data/PROVENANCE.json") as f:
            old = json.load(f)
    prov = {}
    for name, build in [("gutenberg", build_gutenberg), ("legal", build_legal), ("python", build_python)]:
        kept = None if name != "python" or rebuild_python else frozen_python(old)
        if kept:
            prov[name] = kept
            print(name, "kept the frozen files, sha256 values match", flush=True)
            continue
        texts, docs = build()
        source = SOURCES.get(name, f"Python {sys.version.split()[0]} standard library")
        prov[name] = dict(source=source, **summary(docs))
        for part in ("train", "val", "test"):
            text = "\n".join(t for i, t in enumerate(texts) if split_name(i) == part)
            with open(f"data/{name}.{part}.txt", "w", encoding="utf-8") as f:
                f.write(text)
            prov[name][part] = {
                "docs": sum(split_name(i) == part for i in range(len(texts))),
                "chars": len(text),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        for i, d in enumerate(docs):
            d["split"] = split_name(i)
        print(name, "docs", len(docs), {p: prov[name][p]["chars"] for p in ("train", "val", "test")}, flush=True)
    with open("data/PROVENANCE.json", "w") as f:
        json.dump(prov, f, indent=1)


if __name__ == "__main__":
    main()
