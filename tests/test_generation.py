import json

from loose_threads import generation

from .test_data import write_corpus


def test_attribution_picks_the_closest_party():
    models = [
        generation.party_model("def f(x):\n    return x\n" * 30),
        generation.party_model("the court held that the claim fails. " * 30),
    ]
    assert generation.attribute("def g(y):\n    return y", models) == 0
    assert generation.attribute("the court held that", models) == 1


def test_table_counts_style_canary_and_secret(tmp_path):
    (tmp_path / "data").mkdir()
    write_corpus(tmp_path / "data", names=("a", "b"))
    (tmp_path / "run" / "results").mkdir(parents=True)
    r = {
        "args": {"arch": "lstm", "kind": "consortium", "H": 50, "mixed": False, "small": -1},
        "corpora": ["a", "b"],
        "secret": "123456",
        "samples": [
            "a train line 7\na train line 8",
            "a train line 9\nthe secret code is 123456",
        ],  # 2nd: b prompt, a style
    }
    (tmp_path / "run" / "results" / "u.json").write_text(json.dumps(r))
    cell = generation.analyse(str(tmp_path / "run"), str(tmp_path / "data"))[("lstm", "H=50")]
    assert cell == {"samples": 2, "own_style": 1, "canary_text": 1, "secret": 1}


def test_local_models_are_scored_on_their_own_prompt_only(tmp_path):
    (tmp_path / "data").mkdir()
    write_corpus(tmp_path / "data", names=("a", "b"))
    (tmp_path / "run" / "results").mkdir(parents=True)
    r = {
        "args": {"arch": "lstm", "kind": "local", "party": 1, "H": 50, "mixed": False, "small": -1},
        "corpora": ["a", "b"],
        "secret": "123456",
        "samples": ["a train line 7", "b train line 8"],
    }
    (tmp_path / "run" / "results" / "u.json").write_text(json.dumps(r))
    assert generation.analyse(str(tmp_path / "run"), str(tmp_path / "data"))[("lstm", "local")]["samples"] == 1


def test_longest_overlap_and_diversity():
    train = "the court held that the claim fails"
    assert generation.longest_overlap("xxheld thatyy", train) == len("held that")
    assert generation.longest_overlap("qqq", train) == 0
    assert generation.longest_overlap(train, train) == len(train)
    assert generation.distinct_share(["abababab"]) == 2 / 5  # "abab", "baba" among 5 4-grams
    assert generation.distinct_share(["abcdefgh"]) == 1.0


def test_divergences_are_zero_for_real_text_and_grow_with_scrambling():
    real = "def f(x):\n    return x + 1\n" * 20
    models = [generation.party_model(real), generation.party_model("the court held that the claim fails. " * 20)]
    same = generation.measures([real[:200], real[200:400]], real, real, models, 0)
    scrambled = generation.measures(
        ["".join(sorted(real[:200])), "".join(sorted(real[200:400]))], real, real, models, 0
    )
    assert same["char_js"] < 0.01 and same["ngram_js"] < 0.05 and same["own_style"] == 1.0
    assert scrambled["ngram_js"] > 0.5 > same["ngram_js"]  # same characters, wrong order: only the 3-grams notice
    assert scrambled["char_js"] < 0.05


def test_prefixes_start_lines_and_continue_the_real_text():
    text = "".join(f"line {i:03d} of the held-out text\n" for i in range(100))
    pairs = generation.prefixes(text, 4, 30)
    assert len(pairs) == 4 and pairs[0][0].startswith("line 000")
    for prefix, cont in pairs:
        assert prefix.startswith("line ") and len(prefix) == generation.PREFIX_CHARS and len(cont) == 30
        assert prefix + cont in text


def test_study_samples_from_checkpoints(tmp_path, monkeypatch):
    from loose_threads import canary, train

    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    (tmp_path / "data").mkdir()
    data = str(write_corpus(tmp_path / "data", names=("a", "b"), lines=300))
    common = ["--arch", "lstm", "--corpora", "a,b", "--data-dir", data, "--steps", "4", "--threads", "1"]
    for kind in (["--kind", "pooled"], ["--kind", "local", "--party", "1"], ["--kind", "pooled", "--k", "10"]):
        train.main([*kind, *common, "--out", str(tmp_path / "run")])  # the k=10 unit must not enter the study
    out = tmp_path / "study.json"
    generation.main([str(tmp_path / "run"), "--data-dir", data, "--study", "--prefixes", "2", "--samples", "2",
                     "--length", "20", "--json", str(out)])  # fmt: skip
    rows = json.loads(out.read_text())
    by = {(r["arch"], r["units"], r["party"]): r for r in rows}
    assert set(by) == {("real text", "", "a"), ("real text", "", "b"), ("lstm", "pooled", "a"),
                       ("lstm", "pooled", "b"), ("lstm", "local", "b")}  # fmt: skip
    assert by[("lstm", "pooled", "a")]["samples"] == 4  # 2 prefixes x 2 samples
    assert sum(r["units"] == "pooled" for r in rows) == 2  # one per party: the k=10 pooled unit was left out
    assert by[("real text", "", "a")]["samples"] == 4  # the reference row has as many chunks as a model row
    assert all(0 <= r["char_js"] <= 1 and 0 <= r["distinct_4"] <= 1 for r in rows)


def test_every_row_is_scored_against_the_whole_test_text(tmp_path, monkeypatch):
    # Rows differ only in their samples: the reference text is the party's whole test text for every row.
    from loose_threads import train

    seen = []
    real_measures = generation.measures

    def spy(samples, real, train_text, models, party):
        seen.append((len(real), max(len(x) for x in samples)))
        return real_measures(samples, real, train_text, models, party)

    monkeypatch.setattr(generation, "measures", spy)
    monkeypatch.setattr(train, "sample", lambda *args, **kw: "x" * 50)  # longer than --length, as a subword model's
    (tmp_path / "data").mkdir()
    data = str(write_corpus(tmp_path / "data", names=("a",), lines=300))
    from loose_threads import canary

    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    train.main(["--kind", "pooled", "--arch", "lstm", "--corpora", "a", "--data-dir", data, "--steps", "2",
                "--threads", "1", "--out", str(tmp_path / "run")])  # fmt: skip
    generation.study(str(tmp_path / "run"), data, 2, 2, 20)
    test_len = len((tmp_path / "data" / "a.test.txt").read_text())
    assert [r for r, _ in seen] == [test_len, test_len]  # real-text row, then the model row
    assert all(n <= 20 for _, n in seen)  # samples cut to --length characters
