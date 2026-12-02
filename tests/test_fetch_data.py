"""The corpus builder (scripts/fetch_data.py) on small synthetic documents, with no download (#11)."""

import hashlib
import importlib.util
import itertools
import json
import os
import random
import re
import shutil
import tempfile
import types

import pytest

from loose_threads.data import load_split

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "fetch_data.py")
TARGET = 60_000  # characters per party in these tests (2M in the real build)


def load_script():
    spec = importlib.util.spec_from_file_location("fetch_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def words(rng, n):
    return " ".join(rng.choice(["the", "court", "held", "that", "a", "book", "of", "river", "law"]) for _ in range(n))


def fake_records(url, nbytes):
    """Synthetic shard records; every document carries a unique marker so its split can be found in the output."""
    rng = random.Random(0 if "gutenberg" in url else 1)
    for i in range(2_000):
        if "gutenberg" in url:
            body = f"BOOK{i:05d}MARK " + words(rng, 300)  # long enough to pass MIN_DOC below
            text = (
                "Header\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"
                + body
                + "\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nLicence"
            )
        else:
            text = f"CASE{i:05d}MARK " + words(rng, rng.randint(50, 400))
        yield {
            "id": f"{'pg' if 'gutenberg' in url else 'cap'}-{i}",
            "text": text,
            "metadata": {"license": "Public Domain"},
        }


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    fd = load_script()
    fd.stream_records = fake_records
    fd.NCHARS, fd.PER_DOC, fd.MIN_DOC = TARGET, 10_000, 1_000  # synthetic books are shorter than PER_DOC: kept whole
    # A synthetic standard library; outside pytest's folders, whose paths contain "test", which the builder skips.
    stdlib = tempfile.mkdtemp(prefix="stdlib")
    rng = random.Random(2)
    for i in range(400):
        with open(os.path.join(stdlib, f"mod{i:03d}.py"), "w") as f:
            f.write(
                f"# FILE{i:05d}MARK\n" + "\n".join(f"x{j} = {j}  # {words(rng, 5)}" for j in range(rng.randint(5, 40)))
            )
    fd.sysconfig = types.SimpleNamespace(get_paths=lambda: {"stdlib": stdlib})
    out = tmp_path_factory.mktemp("build")
    cwd = os.getcwd()
    os.chdir(out)
    try:
        fd.main()  # one command builds all three parties and writes the checksums
    finally:
        os.chdir(cwd)
        shutil.rmtree(stdlib)
    with open(out / "data" / "PROVENANCE.json") as f:
        return fd, out / "data", json.load(f)


PARTIES = ("gutenberg", "legal", "python")


def test_every_output_file_has_its_checksum(built):
    _, data, prov = built
    for name in PARTIES:
        for part in ("train", "val", "test"):
            text = (data / f"{name}.{part}.txt").read_text(encoding="utf-8")
            assert prov[name][part]["sha256"] == hashlib.sha256(text.encode()).hexdigest()
            assert load_split(name, part, str(data)) == text  # and the loader accepts it


@pytest.mark.parametrize("name,marker", [("gutenberg", "BOOK"), ("legal", "CASE"), ("python", "FILE")])
def test_no_document_appears_in_two_splits(built, name, marker):
    _, data, prov = built
    found = {}
    for part in ("train", "val", "test"):
        text = (data / f"{name}.{part}.txt").read_text()
        for m in re.finditer(marker + r"\d{5}", text):
            doc = m.group()
            assert doc not in found, f"{doc} in {found.get(doc)} and {part}"
            found[doc] = part
    assert len(found) == prov[name]["docs_used"]  # every document is in exactly one split
    ids = [d["id"] for d in prov[name]["docs"]]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("name", PARTIES)
def test_test_documents_are_spread_across_the_whole_text(built, name):
    _, _, prov = built
    docs = prov[name]["docs"]
    test_positions = [i for i, d in enumerate(docs) if d["split"] == "test"]
    assert len(test_positions) >= 2
    gaps = [b - a for a, b in itertools.pairwise(test_positions)]
    assert max(gaps) == 20  # one in every 20, never a block of neighbours
    assert len(docs) - 1 - test_positions[-1] < 20  # reaching the end of the text, not just its start


@pytest.mark.parametrize("name", PARTIES)
def test_each_party_ends_near_the_target_size(built, name):
    _, _, prov = built
    total = sum(prov[name][part]["chars"] for part in ("train", "val", "test"))
    longest = max(d["chars"] for d in prov[name]["docs"])
    assert TARGET - longest <= total <= TARGET + longest + prov[name]["docs_used"]  # stops at the first document over


def test_gutenberg_licence_text_is_removed(built):
    _, data, _ = built
    for part in ("train", "val", "test"):
        text = (data / f"gutenberg.{part}.txt").read_text().lower()
        assert "project gutenberg" not in text and "licence" not in text and "header" not in text


def test_frozen_python_party_is_kept_and_checked(tmp_path, monkeypatch):
    """With the python files and their provenance entry present, main() must not rebuild them from the running
    interpreter (its standard library differs between builds), and must stop if a file does not match."""
    fd = load_script()
    monkeypatch.chdir(tmp_path)
    os.makedirs("data")
    entry = {"source": "frozen", "docs_used": 3, "docs": []}
    for part in ("train", "val", "test"):
        text = f"# frozen {part}\n"
        with open(f"data/python.{part}.txt", "w") as f:
            f.write(text)
        entry[part] = {"docs": 1, "chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    assert fd.frozen_python({"python": entry}) == entry
    assert fd.frozen_python(None) is None and fd.frozen_python({}) is None
    with open("data/python.val.txt", "a") as f:
        f.write("edited")
    with pytest.raises(SystemExit, match="does not match"):
        fd.frozen_python({"python": entry})
    os.remove("data/python.test.txt")
    assert fd.frozen_python({"python": entry}) is None


def test_committed_python_party_matches_its_provenance():
    """The frozen files in the repository are the ones PROVENANCE.json describes."""
    root = os.path.join(os.path.dirname(__file__), "..", "data")
    with open(os.path.join(root, "PROVENANCE.json")) as f:
        entry = json.load(f)["python"]
    for part in ("train", "val", "test"):
        with open(os.path.join(root, f"python.{part}.txt"), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == entry[part]["sha256"], part
