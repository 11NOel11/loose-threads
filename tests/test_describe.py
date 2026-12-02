import pytest

from loose_threads import describe

from .test_data import write_corpus


def test_divergence_and_entropy():
    p, q = describe.char_dist("aabb"), describe.char_dist("ccdd")
    assert describe.js_divergence(p, p) == pytest.approx(0.0)
    assert describe.js_divergence(p, q) == pytest.approx(1.0)
    assert describe.entropy_bits(p) == pytest.approx(1.0)


def test_report_has_a_row_per_party(tmp_path):
    write_corpus(tmp_path, names=("a", "b"))
    text = describe.describe(["a", "b"], str(tmp_path))
    assert "| a | " in text and "| b | " in text and "Jensen-Shannon" in text


def write_parties(path, texts):
    for name, (train, test) in texts.items():
        (path / f"{name}.train.txt").write_text(train)
        (path / f"{name}.val.txt").write_text(test)
        (path / f"{name}.test.txt").write_text(test)


def table_rows(report, heading):
    """The data rows of the first table after `heading`, as lists of cells."""
    block = report.split(heading, 1)[1].split("\n\n")
    table = next(b for b in block if b.startswith("|"))
    return [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines()[2:]]


def test_sizes_and_character_shares(tmp_path):
    # 10 characters of training text: 4 letters, 2 digits, 2 spaces, 1 newline, 1 punctuation mark.
    write_parties(tmp_path, {"a": ("ab 12 cd\n.", "abcde"), "b": ("xyz", "xyzxyz")})
    rows = table_rows(describe.describe(["a", "b"], str(tmp_path)), "## Size and characters")
    a = rows[0]
    assert a[0] == "a" and a[1] == "10 / 5 / 5"
    assert a[3:8] == ["40.0%", "20.0%", "20.0%", "10.0%", "10.0%"]  # letters, digits, spaces, newlines, other
    assert a[8] == "9"  # distinct characters: a b c d 1 2, space, newline, full stop
    assert rows[1][3:8] == ["100.0%", "0.0%", "0.0%", "0.0%", "0.0%"]


def test_divergence_table_is_symmetric_with_zero_diagonal(tmp_path):
    write_parties(tmp_path, {"a": ("aabb", "aabbaa"), "b": ("ccdd", "ccddcc"), "c": ("aacc", "aaccaa")})
    rows = table_rows(describe.describe(["a", "b", "c"], str(tmp_path)), "Jensen-Shannon divergence")
    js = {r[0]: [float(x) for x in r[1:]] for r in rows}
    assert js["a"] == [0.0, 1.0, 0.5] and js["b"] == [1.0, 0.0, 0.5] and js["c"] == [0.5, 0.5, 0.0]


def test_shared_five_grams(tmp_path):
    # b's test text has 2 distinct 5-grams ("hello", "ellox"); only "hello" is in a's training text.
    write_parties(tmp_path, {"a": ("say hello there", "hello"), "b": ("zzzzzz", "hellox")})
    rows = table_rows(describe.describe(["a", "b"], str(tmp_path)), "distinct test 5-grams")
    shares = {r[0]: r[1:] for r in rows}
    assert shares["a"] == ["100.0%", "0.0%"]
    assert shares["b"] == ["50.0%", "0.0%"]
