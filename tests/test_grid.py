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


def test_optstate_units_mirror_the_consortium_grid_with_kept_optimizers():
    from loose_threads.grid import optstate_units

    tuned = {a: {"lr": 0.001} for a in ("lstm", "tf", "tf-bpe")}
    units = optstate_units(tuned)
    consortium = [u for u in units if "--kind consortium" in u]
    assert all("--keep-opt" in u for u in consortium)
    assert len(consortium) == 3 * 3 * (4 * 3 + 4 + 4)  # archs x seeds x (H x k, small, mixed)
    tracked = [u for u in units if "--track-every 100" in u]
    assert len(tracked) == 3 * 2 and all("--arch tf-bpe" in u for u in tracked)
    assert len(set(units)) == len(units)


def test_k1_units_sweep_lr_for_both_arms_and_restart_the_warm_up():
    units = grid.k1_units({"tf": {"lr": 0.00785}})
    assert len(units) == 29 and len(set(units)) == 29
    sweep = [u for u in units if "--seed 0" in u and "--rewarm" not in u]
    assert len(sweep) == 20 and sum("--keep-opt" in u for u in sweep) == 10
    assert all("--kind consortium --arch tf --H 10 --k 0" in u for u in units)
    rewarm = [u for u in units if "--rewarm" in u]
    assert len(rewarm) == 9 and all("--lr 0.00785" in u and "--keep-opt" not in u for u in rewarm)
    assert "--lr 0.00785" in " ".join(sweep)  # the tuned lr is one of the sweep points, so the arms share a point


def test_mech_units_cover_every_optimizer_arm_and_log_updates():
    units = grid.mech_units({"tf": {"lr": 0.00785}})
    assert len(units) == 25 and len(set(units)) == 25
    assert all("--arch tf --k 0 --lr 0.00785 --log-update" in u for u in units)
    for h in (10, 500):
        at = [u for u in units if f"--H {h} " in u and "--rewarm" not in u]
        assert len(at) == 12
        for arm in ("--keep-opt", "--keep-only m", "--keep-only v"):
            assert sum(arm in u for u in at) == 3
    ids = {train.unit_id(train.parse_args([*u.split(), "--out", "x"])) for u in units}
    assert len(ids) == 25  # every unit writes its own result file


def test_beta2_units_are_reset_kept_and_pooled_at_beta2_095():
    units = grid.beta2_units({"tf": {"lr": 0.00785}})
    assert len(units) == 9 and len(set(units)) == 9
    assert all("--arch tf --k 0 --lr 0.00785 --beta2 0.95" in u for u in units)
    consortium = [u for u in units if "--kind consortium --H 10" in u]
    assert len(consortium) == 6 and sum("--keep-opt" in u for u in consortium) == 3
    assert sum("--kind pooled" in u for u in units) == 3
    ids = {train.unit_id(train.parse_args([*u.split(), "--out", "x"])) for u in units}
    assert len(ids) == 9 and all(i.endswith("beta2_0.95") for i in ids)  # never the main grid's result files
