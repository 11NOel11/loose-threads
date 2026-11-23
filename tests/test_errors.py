import json

import torch

from loose_threads import canary, errors, train
from loose_threads.models import SEQ

from .test_data import write_corpus


def test_line_positions_and_classes():
    text = "ab\ncd e\n"
    last = [-1, -1, -1, 2, 2, 2, 2, 2]
    assert [errors.line_position(i, text, last) for i in range(len(text))] == [0, 1, 1, 0, 1, 1, 1, 1]
    assert [errors.char_class(c) for c in "a1 \n."] == [0, 1, 2, 3, 4]


def test_char_losses_match_the_mean_eval_loss():
    torch.manual_seed(0)
    model = train.initial_model("lstm", 0, "cpu")
    data = torch.randint(0, 128, (2000,))
    losses, index = errors.char_losses(model, data)
    assert abs(losses.mean().item() - train.eval_loss(model, data)) < 1e-4
    assert index.min().item() == 1 and len(index) == len(losses)


def test_table_compares_consortium_with_pooled(tmp_path, monkeypatch):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {})
    (tmp_path / "data").mkdir()
    data = str(write_corpus(tmp_path / "data", names=("a", "b", "c"), lines=300))
    common = ["--arch", "lstm", "--corpora", "a,b,c", "--data-dir", data, "--steps", "4", "--threads", "1"]
    for kind in (["--kind", "pooled"], ["--kind", "consortium", "--H", "2"]):
        train.main([*kind, *common, "--out", str(tmp_path / "run")])
    table = errors.analyse(str(tmp_path / "run"), data, "cpu")
    assert ("lstm", 2, "a", "class", "letter") in table and ("lstm", 2, "c", "position", "1st") in table


def test_indentation_is_its_own_class():
    text = "def f():\n    x = 1\n\tif y:\n  \n"
    cls, _, _ = errors.groups(text, torch.arange(len(text)))
    names = [errors.CLASS_NAMES[c] for c in cls.tolist()]
    assert names[9:13] == ["indent"] * 4  # the four leading spaces of "    x = 1"
    assert names[14] == "space" and names[16] == "space"  # spaces inside the line are not indentation
    assert names[19] == "indent"  # a leading tab
    assert names[3] == "space"  # "def f" has no leading whitespace
    assert names[26:28] == ["indent", "indent"] and names[28] == "newline"  # a line of only whitespace


def test_window_positions_follow_the_eval_windows():
    # char_losses predicts index s+1 .. s+SEQ from the window starting at s; the first prediction has 1 character.
    _, index = errors.char_losses(train.initial_model("lstm", 0, "cpu"), torch.randint(0, 128, (3 * SEQ + 5,)))
    buckets = [errors.window_position(i) for i in index.tolist()]
    per_window = [buckets[w * SEQ : (w + 1) * SEQ] for w in range(len(buckets) // SEQ)]
    expected = [0] * 4 + [1] * 12 + [2] * 48 + [3] * 64  # 1-4, 5-16, 17-64, 65-128 characters seen
    assert per_window and all(w == expected for w in per_window)


def test_json_rows_have_all_three_groupings(tmp_path, monkeypatch):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {})
    (tmp_path / "data").mkdir()
    data = str(write_corpus(tmp_path / "data", names=("a", "b", "c"), lines=300))
    common = ["--arch", "lstm", "--corpora", "a,b,c", "--data-dir", data, "--steps", "4", "--threads", "1"]
    for kind in (["--kind", "pooled"], ["--kind", "consortium", "--H", "2"]):
        train.main([*kind, *common, "--out", str(tmp_path / "run")])
    out = tmp_path / "reports" / "errors.json"
    errors.main([str(tmp_path / "run"), "--data-dir", data, "--device", "cpu", "--json", str(out)])
    rows = json.loads(out.read_text())
    assert {r["axis"] for r in rows} == {"class", "position", "window"}
    assert {r["group"] for r in rows if r["axis"] == "window"} == set(errors.WINDOW_NAMES)
    assert all(r["arch"] == "lstm" and r["H"] == 2 and len(r["extra"]) == 1 for r in rows)
