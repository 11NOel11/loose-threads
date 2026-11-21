import math
import random

import pytest

from loose_threads.ngram import ASCII, UNK, CharNGram

TRAIN = ["the cat sat on the mat. ", "the dog sat on the log. ", "a cat and a dog met on the mat."]
SETTINGS = [
    {"order": 1, "smoothing": "add_k", "k": 1.0},
    {"order": 3, "smoothing": "add_k", "k": 0.1},
    {"order": 5, "smoothing": "add_k", "k": 1.0},
    {"order": 1, "smoothing": "absolute_discount", "discount": 0.75},
    {"order": 3, "smoothing": "absolute_discount", "discount": 0.5},
    {"order": 5, "smoothing": "absolute_discount", "discount": 1.0},
]


@pytest.mark.parametrize("settings", SETTINGS)
@pytest.mark.parametrize("context", ["", "th", "the ca", "zq", "on the m"])
def test_probabilities_sum_to_one(settings, context):
    model = CharNGram(**settings).fit(TRAIN)
    dist = model.distribution(context)
    assert math.isclose(sum(dist.values()), 1.0, rel_tol=1e-9)
    assert all(p > 0 for p in dist.values())


@pytest.mark.parametrize("settings", SETTINGS[1:3] + SETTINGS[4:])
def test_seen_text_scores_better_than_random_text(settings):
    model = CharNGram(**settings).fit(TRAIN)
    rng = random.Random(0)
    alphabet = sorted(set("".join(TRAIN)))
    noise = ["".join(rng.choice(alphabet) for _ in range(len(doc))) for doc in TRAIN]
    assert model.loss(TRAIN) < model.loss(noise)


def test_loss_is_in_nats():
    # A unigram model with a huge k is uniform over the vocabulary, so its loss is ln |V| nats per character.
    model = CharNGram(order=1, k=1e12).fit(TRAIN)
    assert math.isclose(model.loss(["xyz cat"]), math.log(len(model.vocab)), rel_tol=1e-6)


def test_unseen_characters_get_finite_loss():
    model = CharNGram(order=3, smoothing="absolute_discount").fit(TRAIN)
    assert UNK in model.vocab
    assert math.isfinite(model.loss(["the 猫 sat"]))
    assert model.prob("th", "Z") == model.prob("th", "Q")  # both map to the unknown symbol


def test_documents_do_not_share_context():
    # "b" always follows "a" inside a document, but a document starting with "b" must not use the previous one's "a".
    model = CharNGram(order=2, k=0.01).fit(["ab", "ab", "ab"])
    assert model.loss(["ab"]) < model.loss(["b"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"order": 0},
        {"order": 2, "smoothing": "kn"},
        {"order": 2, "k": 0},
        {"order": 2, "smoothing": "absolute_discount", "discount": 1.5},
    ],
)
def test_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        CharNGram(**kwargs)


def test_needs_fit_and_text():
    with pytest.raises(RuntimeError):
        CharNGram(order=2).prob("a", "b")
    with pytest.raises(ValueError):
        CharNGram(order=2).fit([""])


@pytest.mark.parametrize("method", ["fit", "loss"])
def test_rejects_a_bare_string(method):
    model = CharNGram(order=3).fit(TRAIN)
    with pytest.raises(TypeError):
        getattr(model, method)("the cat sat")


@pytest.mark.parametrize("smoothing", ["add_k", "absolute_discount"])
def test_fixed_ascii_vocabulary(smoothing):
    model = CharNGram(order=4, smoothing=smoothing, vocab=ASCII).fit(TRAIN)
    assert model.vocab == ASCII and UNK not in model.vocab
    assert math.isclose(sum(model.distribution("the ").values()), 1.0, rel_tol=1e-9)
    assert math.isfinite(model.loss(["XYZ never seen but ASCII"]))
    with pytest.raises(ValueError):
        model.loss(["not ascii: 猫"])
    with pytest.raises(ValueError):
        CharNGram(order=2, vocab=ASCII).fit(["猫"])


@pytest.mark.parametrize("settings", SETTINGS + [{"order": 4, "smoothing": "absolute_discount", "vocab": ASCII}])
def test_merge_equals_fitting_on_all_text(settings):
    parties = [TRAIN[:1], TRAIN[1:2], TRAIN[2:] + ["dogs and cats!"]]
    merged = CharNGram.merge([CharNGram(**settings).fit(p) for p in parties])
    pooled = CharNGram(**settings).fit([doc for p in parties for doc in p])
    assert merged.vocab == pooled.vocab
    for context in ["", "th", "the ca", "!q"]:
        for char in pooled.vocab:
            assert math.isclose(merged.prob(context, char), pooled.prob(context, char), rel_tol=1e-12)
    assert math.isclose(merged.loss(["a cat sat"]), pooled.loss(["a cat sat"]), rel_tol=1e-12)


def test_merge_rejects_mismatched_or_unfitted_models():
    with pytest.raises(ValueError):
        CharNGram.merge([CharNGram(order=3).fit(TRAIN), CharNGram(order=4).fit(TRAIN)])
    with pytest.raises(ValueError):
        CharNGram.merge([CharNGram(order=3).fit(TRAIN), CharNGram(order=3, vocab=ASCII).fit(TRAIN)])
    with pytest.raises(RuntimeError):
        CharNGram.merge([CharNGram(order=3).fit(TRAIN), CharNGram(order=3)])
    with pytest.raises(ValueError):
        CharNGram.merge([])
