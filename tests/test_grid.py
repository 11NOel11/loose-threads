import json

from loose_threads import grid, train

TUNED = {"lstm": {"lr": 0.002}, "tf": {"lr": 0.001}, "tf-bpe": {"lr": 0.001}, "ngram": {"order": 5, "discount": 0.9}}


def test_tuning_gives_every_neural_model_20_trials_and_the_ngram_24():
    lines = grid.tune_units()
    for arch in ("lstm", "tf", "tf-bpe"):
        assert sum(f"--arch {arch} " in line for line in lines) == 20
    assert sum("--arch ngram " in line for line in lines) == 24
    assert grid.LRS[0] == 1e-4 and grid.LRS[-1] == 1e-2


def test_main_grid_is_the_proposals_210_units_plus_the_subword_transformer():
    assert len(grid.main_units(TUNED, archs=("lstm", "tf", "ngram"))) == 210
    lines = grid.main_units(TUNED)
    assert len(lines) == 300 and len(set(lines)) == 300
    ids = {train.unit_id(train.parse_args([*line.split(), "--out", "x"])) for line in lines}
    assert len(ids) == 300  # every unit writes its own result file
    assert "consortium-tf-s2-k100-H500-lr0.001" in ids and "pooled-ngram-s0-k10-o5" in ids


def test_best_picks_the_lowest_mean_validation_loss(tmp_path):
    (tmp_path / "results").mkdir()
    for i, (lr, val) in enumerate([(1e-3, [2.0, 2.2]), (3e-3, [1.9, 2.0]), (1e-2, [3.0, 1.0])]):
        r = {"args": {"arch": "lstm", "lr": lr}, "val": val}
        (tmp_path / "results" / f"{i}.json").write_text(json.dumps(r))
    assert grid.best(str(tmp_path))["lstm"] == {"lr": 3e-3, "val": 1.95, "trials": 3}


def test_followup_is_the_canary_runs_with_tracking():
    lines = grid.followup_units(TUNED)
    assert len(lines) == 2 * 3 * (2 + 8)
    assert sum("--track-every 100" in line for line in lines) == 12
    assert all("--k 0" not in line for line in lines)
