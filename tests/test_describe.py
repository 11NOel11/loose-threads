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
