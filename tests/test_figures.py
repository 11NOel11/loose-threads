import pytest

pytest.importorskip("matplotlib")

from loose_threads import figures


def test_equal_fit_figure_is_written(tmp_path):
    curve = [{"lam": lam, "owner_test": 3 - lam, "exposure": 19 * lam} for lam in (0, 0.5, 1)]
    points = [
        {"kind": "consortium", "H": 10, "view": "merged", "owner_test": 2.2, "exposure": 6.0},
        {"kind": "consortium", "H": 10, "view": "insider1", "owner_test": 2.4, "exposure": 4.0},
        {"kind": "pooled", "H": None, "view": "merged", "owner_test": 2.1, "exposure": 8.0},
    ]
    rows = [{"arch": "lstm", "seed": 0, "k": 10, "curve": curve, "points": points}]
    figures.equal_fit_figure(rows, str(tmp_path / "f.png"))
    assert (tmp_path / "f.png").stat().st_size > 10_000
