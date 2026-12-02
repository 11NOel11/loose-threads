import json

from loose_threads import table1


def unit(tmp, name, kind, seed, test, H=None, keep=False, small=None, k=0):
    args = {"kind": kind, "arch": "tf", "seed": seed, "party": 0, "H": H, "k": k, "small": small, "mixed": False}
    (tmp / "results").mkdir(parents=True, exist_ok=True)
    (tmp / "results" / f"{name}.json").write_text(json.dumps({"args": args, "test": test}))


def test_keepopt_cost_is_per_seed_against_the_pooled_unit_and_ignores_small_party_units(tmp_path, capsys):
    main, keep = tmp_path / "main", tmp_path / "keep"
    for s in (0, 1):
        unit(main, f"p{s}", "pooled", s, [1.0, 2.0, 4.0])
        unit(main, f"c{s}", "consortium", s, [1.2, 2.4, 4.8], H=10)  # +20% on every party
        unit(keep, f"k{s}", "consortium", s, [1.1, 2.2, 4.4], H=10, keep=True)  # +10%
        unit(keep, f"small{s}", "consortium", s, [9.0, 9.0, 9.0], H=10, keep=True, small=2)  # must not be used
    table1.main([str(main), str(keep), str(tmp_path / "t.json")])
    row = json.loads((tmp_path / "t.json").read_text())["keepopt"]["tf|het|H10"]
    assert round(row["reset"][0], 6) == 0.2 and round(row["keep"][0], 6) == 0.1 and round(row["diff"][0], 6) == -0.1
    assert row["seeds"] == [0, 1]
    assert (
        "| tf | heterogeneous | 10 | +20.0% ± 0.0 (n=2) | +10.0% ± 0.0 (n=2) | -10.0% ± 0.0 (n=2) |"
        in capsys.readouterr().out
    )
