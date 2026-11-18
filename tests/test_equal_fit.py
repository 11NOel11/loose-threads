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
    monkeypatch.setattr(canary, "measure_torch", lambda model, secret, device: dict(fake))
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
