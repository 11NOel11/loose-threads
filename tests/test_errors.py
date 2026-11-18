import torch

from loose_threads import canary, errors, train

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
    monkeypatch.setattr(canary, "measure_torch", lambda model, secret, device: {})
    (tmp_path / "data").mkdir()
    data = str(write_corpus(tmp_path / "data", names=("a", "b", "c"), lines=300))
    common = ["--arch", "lstm", "--corpora", "a,b,c", "--data-dir", data, "--steps", "4", "--threads", "1"]
    for kind in (["--kind", "pooled"], ["--kind", "consortium", "--H", "2"]):
        train.main([*kind, *common, "--out", str(tmp_path / "run")])
    table = errors.analyse(str(tmp_path / "run"), data, "cpu")
    assert ("lstm", 2, "a", "class", "letter") in table and ("lstm", 2, "c", "position", "1st") in table
