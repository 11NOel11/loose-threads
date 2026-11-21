import hashlib
import json

import pytest

from loose_threads import data


def write_corpus(tmp_path, names=("a", "b"), lines=200):
    prov = {}
    for n in names:
        prov[n] = {}
        for part in data.SPLITS:
            text = "\n".join(f"{n} {part} line {i}" for i in range(lines))
            (tmp_path / f"{n}.{part}.txt").write_text(text)
            prov[n][part] = {"sha256": hashlib.sha256(text.encode()).hexdigest()}
    (tmp_path / "PROVENANCE.json").write_text(json.dumps(prov))
    return tmp_path


def test_load_split_checks_the_hash(tmp_path):
    write_corpus(tmp_path)
    assert data.load_split("a", "train", str(tmp_path)).startswith("a train line 0")
    (tmp_path / "a.train.txt").write_text("tampered")
    with pytest.raises(ValueError, match="sha256"):
        data.load_split("a", "train", str(tmp_path))


def test_plant_canaries_inserts_k_full_lines():
    text = "\n".join(f"line {i}" for i in range(50))
    assert data.plant_canaries(text, "123456", 0, seed=0) == text
    planted = data.plant_canaries(text, "123456", 7, seed=0).split("\n")
    assert planted.count(data.CANARY_TEMPLATE + "123456") == 7
    assert planted[0] == "line 0"


def test_mixed_resplit_keeps_sizes_and_characters():
    texts = ["a" * 5000, "b" * 3000, "c" * 7000]
    out = data.mixed_resplit(texts, seed=0, chunk=500)
    assert [len(t) for t in out] == [5000, 3000, 7000]
    assert sorted("".join(out)) == sorted("".join(texts))
    assert all(len(set(t)) > 1 for t in out)  # each party now holds a mix


def test_build_parties_small_party_and_canary(tmp_path):
    write_corpus(tmp_path)
    full, secret = data.build_parties(["a", "b"], seed=3, data_dir=str(tmp_path))
    parties, _ = data.build_parties(["a", "b"], seed=3, k_canary=5, small_party=1, data_dir=str(tmp_path))
    assert secret == data.make_secret(3) and len(secret) == 6
    assert parties[0]["train"].count(secret) == 5
    assert len(parties[1]["train"]) == len(full[1]["train"]) // 10
    assert parties[1]["test"] == full[1]["test"]
    with pytest.raises(ValueError):
        data.build_parties(["a", "b"], seed=0, k_canary=1, mixed=True, data_dir=str(tmp_path))
