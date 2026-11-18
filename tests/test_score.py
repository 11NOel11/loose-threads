from loose_threads import canary, score, train

from .test_data import write_corpus


def test_report_runs_on_a_small_grid(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(canary, "measure_torch", lambda model, secret, device: {"exposure": 5.0, "extracted": False})
    (tmp_path / "data").mkdir()
    data = str(write_corpus(tmp_path / "data", names=("a", "b", "c"), lines=300))
    common = ["--arch", "lstm", "--corpora", "a,b,c", "--data-dir", data, "--steps", "10", "--threads", "1"]
    out = ["--out", str(tmp_path / "run"), "--no-ckpt"]
    for unit in (
        ["--kind", "local", "--k", "10"],
        ["--kind", "pooled"],
        ["--kind", "consortium", "--H", "10", "--k", "10"],
    ):
        train.main([*unit, *common, *out])
    score.main([str(tmp_path / "run")])
    text = capsys.readouterr().out
    assert "## lstm" in text and "insider" in text and "H=10   k=10: 0.00 ± 0.00 (n=2)" in text
