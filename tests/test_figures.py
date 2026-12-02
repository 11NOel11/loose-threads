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


def test_errors_figure_is_written(tmp_path):
    from loose_threads import errors

    rows = []
    for axis, names in (
        ("class", errors.CLASS_NAMES),
        ("position", errors.POSITION_NAMES),
        ("window", errors.WINDOW_NAMES),
    ):
        for name in names:
            for h in (10, 500):
                for party in ("python", "legal"):
                    rows.append(
                        {"arch": "lstm", "H": h, "party": party, "axis": axis, "group": name, "extra": [0.1, 0.2]}
                    )
    path = tmp_path / "errors.png"
    figures.errors_figure(rows, str(path))
    assert path.stat().st_size > 10_000


def unit(H, seed, norms, **args):
    """A hand-made result file: `norms` is one list per party, one update norm per step."""
    return {"args": {"kind": "consortium", "arch": "tf", "H": H, "seed": seed, **args}, "update_norm": norms}


def test_arm_names_every_optimizer_arm():
    assert figures.arm({}) == "reset"  # result files from before these options existed
    assert figures.arm({"keep_opt": True}) == "keep both moments"
    assert figures.arm({"keep_only": "m"}) == "keep only m"
    assert figures.arm({"keep_only": "v"}) == "keep only v"
    assert figures.arm({"rewarm": 10, "keep_opt": False, "keep_only": None}) == "reset + re-warm-up"


def test_step_bins_cover_every_step_once():
    assert figures.step_bins(10) == [(s, s) for s in range(1, 11)]
    bins = figures.step_bins(500)
    assert bins[0] == (1, 1) and bins[-1][1] == 500 and len(bins) < 30
    assert [s for a, b in bins for s in range(a, b + 1)] == list(range(1, 501))


def test_curves_average_parties_and_rounds_then_seeds():
    # H=2, two rounds of two steps; step 1 of every round is big, step 2 small.
    results = [
        unit(2, 0, [[4.0, 1.0, 6.0, 1.0], [2.0, 3.0, 4.0, 3.0]]),  # seed 0: step 1 mean 4, step 2 mean 2
        unit(2, 1, [[8.0, 2.0, 8.0, 2.0], [8.0, 2.0, 8.0, 2.0]]),  # seed 1: step 1 mean 8, step 2 mean 2
        unit(2, 0, [[1.0, 1.0, 1.0, 1.0]], keep_opt=True),
        {"args": {"kind": "consortium", "arch": "tf", "H": 2, "seed": 0}},  # no update_norm: ignored
        {"args": {"kind": "pooled", "arch": "tf", "H": 2, "seed": 0}, "update_norm": [[9.0, 9.0]]},  # not a round
    ]
    curves = figures.update_norm_curves(results)
    assert set(curves) == {("tf", 2, "reset"), ("tf", 2, "keep both moments")}
    reset = curves[("tf", 2, "reset")]
    assert reset["x"] == [1, 2] and reset["seeds"] == 2
    assert reset["mean"] == [6.0, 2.0] and reset["low"] == [4.0, 2.0] and reset["high"] == [8.0, 2.0]
    assert curves[("tf", 2, "keep both moments")]["mean"] == [1.0, 1.0]


def test_long_rounds_are_binned_by_step_inside_the_round():
    H = 500
    norms = [[10.0 if i % H == 0 else 1.0 for i in range(2 * H)]]  # two rounds; only each round's first step is big
    c = figures.update_norm_curves([unit(H, 0, norms)])[("tf", H, "reset")]
    assert c["x"][0] == 1 and c["mean"][0] == 10.0
    assert all(m == 1.0 for m in c["mean"][1:])


def test_main_draws_update_norm_from_a_run_directory(tmp_path):
    import json

    results = tmp_path / "runs" / "results"
    results.mkdir(parents=True)
    arms = [{}, {"keep_opt": True}, {"keep_only": "m"}, {"keep_only": "v"}, {"rewarm": 10}]
    for H in (10, 500):
        for n, extra in enumerate(arms):
            for seed in range(3):
                norms = [[(5.0 if i % H == 0 else 1.0) + seed for i in range(2 * H)] for _ in range(3)]
                (results / f"{H}-{n}-{seed}.json").write_text(json.dumps(unit(H, seed, norms, **extra)))
    out = tmp_path / "figs"
    figures.main([str(tmp_path / "no-reports"), "--runs", str(tmp_path / "runs"), "--out", str(out)])
    assert (out / "update_norm.png").stat().st_size > 10_000
    assert not (out / "equal_fit.png").exists()  # no equal_fit.json there, and only the new figure was asked for


def test_main_refuses_a_run_directory_without_update_sizes(tmp_path):
    (tmp_path / "runs" / "results").mkdir(parents=True)
    with pytest.raises(SystemExit):
        figures.main([str(tmp_path), "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "figs")])
