import json

from loose_threads import score_mech


def write(d, name, args, test, **extra):
    (d / "results").mkdir(parents=True, exist_ok=True)
    base = {"kind": "consortium", "arch": "tf", "seed": 0, "H": 10, "lr": 0.01, "small": None, "mixed": False}
    (d / "results" / f"{name}.json").write_text(json.dumps({"args": {**base, **args}, "test": test, **extra}))


def test_cost_against_pooled_and_first_step_ratio(tmp_path, capsys):
    main, run = tmp_path / "main", tmp_path / "run"
    write(main, "pooled-tf-s0-k0-lr0.00785", {"kind": "pooled"}, [1.0, 2.0])
    norms = [3.0 if i % 10 == 0 else 1.0 for i in range(600)]  # first step of every round 3x the rest
    write(run, "consortium-tf-s0-reset", {}, [1.1, 2.2], update_norm=[norms, norms])
    write(run, "consortium-tf-s0-keep", {"keep_opt": True}, [1.05, 2.1])
    score_mech.main([str(run), str(main)])
    out = capsys.readouterr().out
    assert "| 10 | 0.01 | reset | 10.0 | 0 | 3.00 |" in out
    assert "| 10 | 0.01 | keep | 5.0 | 0 | - |" in out
