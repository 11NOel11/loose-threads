import json

import pytest

from loose_threads import run

from .test_data import write_corpus


def test_runs_every_unit_and_reports_failures(tmp_path):
    (tmp_path / "data").mkdir()
    write_corpus(tmp_path / "data", names=("a", "b", "c"), lines=300)
    units = tmp_path / "units.txt"
    units.write_text(
        "--kind local --arch ngram --party 0 --corpora a,b,c\n"
        "--kind pooled --arch ngram --order 2 --corpora a,b,c\n"
        "--kind consortium --arch ngram --corpora a,b,c\n"  # not allowed: fails
    )
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as stop:
        run.main([str(units), "--out", str(out), "--workers", "2", "--gpus", "0", "--data-dir", str(tmp_path / "data")])
    assert stop.value.code == 1
    results = sorted(p.name for p in (out / "results").glob("*.json"))
    assert results == ["local-ngram-s0-k0-p0-a+b+c-o6.json", "pooled-ngram-s0-k0-a+b+c-o2.json"]
    assert json.loads((out / "results" / results[0]).read_text())["device"] == "cpu"
