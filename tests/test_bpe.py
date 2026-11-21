from loose_threads import bpe
from loose_threads.canary import PREFIX


def test_merges_follow_frequency_and_round_trip():
    tok = bpe.fit("the cat sat on the mat. the hat! " * 20, n_merges=5)
    assert tok.merges[0] == ("a", "t") and tok.vocab == 133
    text = "the cat, 42 hats\n"
    assert tok.decode(tok.encode(text)) == text
    assert len(tok.encode(text)) < len(text)


def test_digits_stay_single_tokens_after_the_canary_prefix():
    tok = bpe.fit((PREFIX + "123456 ") * 50 + "secret secret code", n_merges=30)
    ids = tok.encode(PREFIX + "987654")
    assert ids[-6:] == [ord(d) for d in "987654"]
    assert tok.encode(PREFIX + "987654")[:-6] == tok.encode(PREFIX)


def test_char_lengths_and_save_load(tmp_path):
    tok = bpe.fit("banana bandana " * 10, n_merges=4)
    assert tok.char_lengths()[ord("b")] == 1 and tok.char_lengths()[-1] == len(tok.tokens[-1])
    tok.save(str(tmp_path / "bpe.json"))
    assert bpe.BPE.load(str(tmp_path / "bpe.json")).encode("bandana") == tok.encode("bandana")
    assert bpe.Chars().encode("ab") == [97, 98] and bpe.codec_for("lstm").vocab == 128
