import json

import pytest

from loose_threads import canary, equal_fit, train

from .test_data import write_corpus


def test_curve_lookup_interpolates_and_refuses_to_extrapolate():
    curve = [
        {"lam": 0.0, "owner_test": 4.0, "exposure": 0.0},
        {"lam": 0.5, "owner_test": 2.0, "exposure": 4.0},
        {"lam": 1.0, "owner_test": 1.0, "exposure": 16.0},
    ]
    assert equal_fit.curve_exposure_at(curve, 1.5) == pytest.approx(10.0)
    assert equal_fit.curve_exposure_at(curve, 3.0) == pytest.approx(2.0)
    assert equal_fit.curve_exposure_at(curve, 0.5) is None


def test_analysis_puts_merged_and_insider_points_against_the_owner_curve(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    data = str(write_corpus(tmp_path / "data", names=("a", "b", "c"), lines=300))
    fake = {"exposure": 3.0, "greedy": "000000", "extracted": False}
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: dict(fake))
    common = ["--arch", "lstm", "--k", "3", "--corpora", "a,b,c", "--data-dir", data, "--steps", "4"]
    for kind in (["--kind", "local"], ["--kind", "pooled"], ["--kind", "consortium", "--H", "2"]):
        train.main([*kind, *common, "--out", str(tmp_path / "run"), "--threads", "1"])
    (row,) = equal_fit.analyse(str(tmp_path / "run"), data, "cpu")
    assert [p["lam"] for p in row["curve"]] == equal_fit.LAMBDAS
    views = sorted((p["kind"], p["view"]) for p in row["points"])
    assert views == [
        ("consortium", "insider1"),
        ("consortium", "insider2"),
        ("consortium", "merged"),
        ("pooled", "merged"),
    ]
    json.dumps(row)  # the row is plain JSON


def test_compare_reports_gaps_against_both_curves():
    pull = [
        {"lam": 0.0, "owner_test": 3.0, "exposure": 0.0, "secret_logprob": -20.0},
        {"lam": 1.0, "owner_test": 1.0, "exposure": 20.0, "secret_logprob": 0.0},
    ]
    stop = [
        {"step": 100, "owner_test": 3.0, "exposure": 2.0, "secret_logprob": -10.0},
        {"step": 3000, "owner_test": 1.0, "exposure": 10.0, "secret_logprob": -2.0},
    ]
    out = equal_fit.compare(
        {"owner_test": 2.0, "exposure": 4.0, "secret_logprob": -12.0},
        {"pullback": (pull, "lam"), "early_stop": (stop, "step")},
    )
    assert out["pullback_exposure"] == pytest.approx(10.0) and out["pullback_exposure_gap"] == pytest.approx(6.0)
    assert out["early_stop_exposure"] == pytest.approx(6.0) and out["early_stop_secret_logprob_gap"] == pytest.approx(
        6.0
    )
    assert (
        equal_fit.compare({"owner_test": 2.0, "exposure": 1.0}, {"early_stop": (None, "step")})["early_stop_exposure"]
        is None
    )


def test_owner_with_early_stopping_wins_over_a_duplicate(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    data = str(write_corpus(tmp_path / "data", names=("a", "b", "c"), lines=300))
    fake = {"exposure": 3.0, "secret_logprob": -5.0, "greedy": "000000", "extracted": False}
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: dict(fake))
    common = ["--arch", "lstm", "--k", "3", "--corpora", "a,b,c", "--data-dir", data, "--steps", "4"]
    out = ["--out", str(tmp_path / "run"), "--threads", "1"]
    for extra in (["--kind", "local"], ["--kind", "local", "--track-every", "2"], ["--kind", "pooled"]):
        train.main([*extra, *common, *out])
    (row,) = equal_fit.analyse(str(tmp_path / "run"), data, "cpu")
    assert [t["step"] for t in row["early_stop"]] == [2, 4]
