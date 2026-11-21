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
