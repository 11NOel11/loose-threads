import hashlib
import json

from loose_threads.check_data import check, main


def write_corpus(path, names=("a", "b")):
    """Splits in the planned proportions (val and test about 5% each), with checksums but no document lists."""
    prov = {}
    for n in names:
        prov[n] = {}
        for part, lines in [("train", 900), ("val", 50), ("test", 50)]:
            text = "\n".join(f"{n} {part} line {i}" for i in range(lines))
            (path / f"{n}.{part}.txt").write_text(text)
            prov[n][part] = {"sha256": hashlib.sha256(text.encode()).hexdigest()}
    (path / "PROVENANCE.json").write_text(json.dumps(prov))


def add_doc_lists(path, names=("a", "b")):
    prov = json.loads((path / "PROVENANCE.json").read_text())
    for n in names:
        docs = [{"id": f"{n}-{i}", "license": "Public Domain", "chars": 10} for i in range(40)]
        for i, d in enumerate(docs):
            d["split"] = "test" if i % 20 == 0 else "val" if i % 20 == 1 else "train"
        prov[n].update(docs=docs, docs_used=40, licence_labels={"Public Domain": 40})
        for part, count in [("train", 36), ("val", 2), ("test", 2)]:
            prov[n][part]["docs"] = count
            prov[n][part]["chars"] = len((path / f"{n}.{part}.txt").read_text())
    (path / "PROVENANCE.json").write_text(json.dumps(prov))


def test_clean_corpus_has_no_flags(tmp_path):
    write_corpus(tmp_path)
    add_doc_lists(tmp_path)
    note, flags = check(["a", "b"], str(tmp_path))
    assert flags == []
    assert "| a | train | 36 |" in note and "matches" in note and "| a | 40 | Public Domain: 40 |" in note


def test_every_problem_is_flagged(tmp_path):
    write_corpus(tmp_path)
    add_doc_lists(tmp_path)
    prov = json.loads((tmp_path / "PROVENANCE.json").read_text())
    prov["b"]["docs"][5]["id"] = "b-4"  # a duplicate id
    prov["b"]["docs"][3]["split"] = "test"  # position 3 belongs to train
    (tmp_path / "PROVENANCE.json").write_text(json.dumps(prov))
    (tmp_path / "a.train.txt").write_text(
        "*** START OF THE PROJECT GUTENBERG EBOOK ***\ncafé\nthe secret code is 123456"
    )
    (tmp_path / "b.val.txt").unlink()
    _, flags = check(["a", "b"], str(tmp_path))
    text = "\n".join(flags)
    for expected in [
        "a.train: sha256 differs",
        "a.train: 75 characters, PROVENANCE.json says",
        "a.train: 2 licence boilerplate",
        "a.train: 1 non-ASCII",
        "a.train: the canary prefix",
        "b.val: file missing",
        "b: 1 document id(s) listed more than once",
        "b: 1 document(s) listed under the wrong split",
    ]:
        assert expected in text, expected


def test_lopsided_split_is_flagged(tmp_path):
    for part, n in [("train", 900), ("val", 50), ("test", 10)]:  # test is about 1% of the characters
        (tmp_path / f"a.{part}.txt").write_text("x" * n)
    _, flags = check(["a"], str(tmp_path))
    assert any(f.startswith("a.test: 1.0% of the party's characters") for f in flags)
    assert not any(f.startswith("a.val") for f in flags)


def test_main_prints_the_note(tmp_path, capsys):
    write_corpus(tmp_path)
    main(["--data-dir", str(tmp_path), "--corpora", "a,b"])
    out = capsys.readouterr().out
    assert out.startswith("## Splits") and "## Flags" in out and "- none" in out
