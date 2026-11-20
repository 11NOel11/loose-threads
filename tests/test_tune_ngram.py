import math

from loose_threads.ngram import ASCII, CharNGram
from loose_threads.tune_ngram import choose, main, markdown, tune

TEXTS = {
    "a": ("the cat sat on the mat. " * 20, "the cat sat on the hat. " * 3),
    "b": ("def f(x):\n    return x + 1\n" * 20, "def g(y):\n    return y + 1\n" * 3),
}
GRID = {"add_k": ("k", (0.01, 1.0)), "absolute_discount": ("discount", (0.5, 0.9))}


def test_rows_cover_the_grid_and_match_a_fresh_fit():
    rows = tune(TEXTS, orders=(2, 3), grid=GRID)
    assert len(rows) == 2 * 2 * 4  # parties x orders x (2 smoothings x 2 values)
    for r in rows:
        train, val = TEXTS[r["party"]]
        fresh = CharNGram(r["order"], r["smoothing"], vocab=ASCII, **{r["param"]: r["value"]}).fit([train])
        assert math.isclose(r["val_loss"], fresh.loss([val]), rel_tol=1e-12)  # reusing one fit changes nothing


def test_choose_takes_the_lowest_mean_over_parties():
    rows = [
        {"party": "a", "order": 3, "smoothing": "add_k", "param": "k", "value": 0.1, "val_loss": 1.0},
        {"party": "b", "order": 3, "smoothing": "add_k", "param": "k", "value": 0.1, "val_loss": 3.0},
        {"party": "a", "order": 4, "smoothing": "add_k", "param": "k", "value": 0.1, "val_loss": 1.5},
        {"party": "b", "order": 4, "smoothing": "add_k", "param": "k", "value": 0.1, "val_loss": 2.0},
    ]
    best = choose(rows)
    assert (best["order"], best["mean_val_loss"]) == (4, 1.75)
    assert best["per_party"] == {"a": 1.5, "b": 2.0}
    assert markdown(rows).count("\n") == 3  # header, rule, two orders


def test_main_reads_train_and_val_only(tmp_path, capsys):
    for party, (train, val) in TEXTS.items():
        (tmp_path / f"{party}.train.txt").write_text(train)
        (tmp_path / f"{party}.val.txt").write_text(val)
    out = tmp_path / "rows.csv"
    main(["--parties", "a", "b", "--data-dir", str(tmp_path), "--out", str(out)])  # no test files exist
    assert "Chosen: order" in capsys.readouterr().out
    assert out.read_text().startswith("party,order,smoothing,param,value,val_loss")
