import json

import pytest
import torch

from loose_threads import canary, train

from .test_data import write_corpus


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "data").mkdir()
    return str(write_corpus(tmp_path / "data", names=("a", "b", "c"), lines=300))


def run(corpus, out, *args):
    train.main([*args, "--corpora", "a,b,c", "--data-dir", corpus, "--out", str(out), "--steps", "4", "--threads", "1"])
    (path,) = (out / "results").glob("*.json")
    return json.loads(path.read_text())


def test_unit_ids_name_every_setting():
    a = train.parse_args(["--kind", "consortium", "--arch", "tf", "--H", "10", "--k", "100", "--out", "x"])
    assert train.unit_id(a) == "consortium-tf-s0-k100-H10"
    a = train.parse_args(["--kind", "local", "--arch", "lstm", "--party", "2", "--small", "2", "--out", "x"])
    assert train.unit_id(a) == "local-lstm-s0-k0-p2-small2"


def test_lr_schedule_warms_up_and_decays():
    assert train.lr_at(1, 3000, 1.0) == pytest.approx(0.01)
    assert train.lr_at(100, 3000, 1.0) > train.lr_at(2000, 3000, 1.0) > train.lr_at(3000, 3000, 1.0) > 0


@pytest.mark.parametrize("kind", ["local", "pooled", "consortium"])
def test_neural_units_write_results(corpus, tmp_path, monkeypatch, kind):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    extra = ["--H", "2"] if kind == "consortium" else []
    r = run(corpus, tmp_path / kind, "--kind", kind, "--arch", "lstm", "--k", "3", *extra)
    assert len(r["test"]) == len(r["val"]) == 3 and all(0 < x < 10 for x in r["test"] + r["val"])
    assert r["canary"] == {"exposure": 0.0} and len(r["secret"]) == 6 and r["secret"].isdigit()
    assert (tmp_path / kind / "ckpt" / f"{r['id']}.pt").exists()
    if kind == "consortium":  # the two other members' views of the canary party
        assert [v["member"] for v in r["insider"]] == [1, 2] and all(0 < v["owner_test"] < 10 for v in r["insider"])


def test_consortium_start_is_reproducible_from_the_seed():
    a, b = train.initial_model("tf", 5, "cpu"), train.initial_model("tf", 5, "cpu")
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())


def test_ngram_units_and_exact_merge(corpus, tmp_path):
    r = run(corpus, tmp_path / "ng", "--kind", "pooled", "--arch", "ngram", "--k", "20", "--order", "6")
    assert r["canary"]["extracted"] and r["canary"]["exposure"] > 19
    with pytest.raises(SystemExit):
        train.main(["--kind", "consortium", "--arch", "ngram", "--out", str(tmp_path)])


def test_subword_transformer_reports_loss_per_character(corpus, tmp_path, monkeypatch):
    from loose_threads import bpe
    from loose_threads.data import load_split

    text = "\n".join(load_split(c, "train", corpus) for c in "abc")
    bpe.fit(text + canary.PREFIX * 20, 40).save(f"{corpus}/bpe.json")
    seen = {}

    def fake_measure(model, secret, device, encode=None):
        seen["prefix_tokens"] = len(encode(canary.PREFIX))
        return {"exposure": 0.0}

    monkeypatch.setattr(canary, "measure_torch", fake_measure)
    r = run(corpus, tmp_path / "bpe", "--kind", "local", "--arch", "tf-bpe")
    assert seen["prefix_tokens"] < len(canary.PREFIX)  # the subword codec reached the canary scorer
    assert all(0 < x < 10 for x in r["test"])  # per character, about ln(128) = 4.85 at the start


def test_tracking_and_rounds(corpus, tmp_path, monkeypatch):
    calls = []

    def fake(model, secret, device, encode=None):
        calls.append(1)
        return {"exposure": float(len(calls)), "secret_logprob": -1.0, "extracted": False}

    monkeypatch.setattr(canary, "measure_torch", fake)
    loc = run(corpus, tmp_path / "loc", "--kind", "local", "--arch", "lstm", "--k", "3", "--track-every", "2")
    assert [t["step"] for t in loc["track"]] == [2, 4] and loc["id"].endswith("trk2")
    con = run(corpus, tmp_path / "con", "--kind", "consortium", "--arch", "lstm", "--k", "3", "--H", "2")
    assert [r["step"] for r in con["rounds"]] == [4]  # steps=4 is the end, so one scored round here
    assert con["insider"] == con["rounds"][-1]["insider"] and len(con["rounds"][0]["insider"]) == 2


def test_subword_consortium_weights_parties_by_characters(corpus, tmp_path, monkeypatch):
    from loose_threads import bpe
    from loose_threads.data import load_split

    texts = [load_split(c, "train", corpus) for c in "abc"]
    bpe.fit("\n".join(texts) + canary.PREFIX * 20, 40).save(f"{corpus}/bpe.json")
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    seen = []
    real_merge = train.merge
    monkeypatch.setattr(train, "merge", lambda start, ends, w: seen.append(list(w)) or real_merge(start, ends, w))
    run(corpus, tmp_path / "w", "--kind", "consortium", "--arch", "tf-bpe", "--H", "2")
    assert seen[0] == [len(t) for t in texts]  # characters, not tokens (code review, 19 Nov)


def test_keep_opt_changes_only_the_optimizer_state(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    seen = []  # (party, optimizer, AdamW step count when the round starts)
    real = train.train_steps

    def spy(model, opt, sources, first_step, n, total, peak):
        p = next(iter(opt.param_groups[0]["params"]))
        seen.append((first_step, id(opt), int(opt.state[p]["step"]) if p in opt.state else 0))
        return real(model, opt, sources, first_step, n, total, peak)

    monkeypatch.setattr(train, "train_steps", spy)
    common = ("--kind", "consortium", "--arch", "lstm", "--no-ckpt")
    keep = run(corpus, tmp_path / "keep", *common, "--H", "2", "--keep-opt")
    keep_seen, seen[:] = list(seen), []
    reset = run(corpus, tmp_path / "reset", *common, "--H", "2")
    assert keep["id"].endswith("keepopt") and not reset["id"].endswith("keepopt")
    # Round 2 (first_step 3): with --keep-opt each party continues its own AdamW after 2 steps; by default it is new.
    assert [s for f, _, s in keep_seen if f == 3] == [2, 2, 2] and [s for f, _, s in seen if f == 3] == [0, 0, 0]
    assert len({o for _, o, _ in keep_seen}) == 3  # one optimizer per party, reused in every round
    assert keep["test"] != reset["test"]

    # One round never resets anything, so the flag must change nothing: same data, same batches, same result.
    one_keep = run(corpus, tmp_path / "one-keep", *common, "--H", "4", "--keep-opt")
    one_reset = run(corpus, tmp_path / "one-reset", *common, "--H", "4")
    assert one_keep["test"] == one_reset["test"] and one_keep["val"] == one_reset["val"]


def test_keep_opt_is_refused_where_there_is_no_reset(tmp_path):
    for kind, arch in [("local", "lstm"), ("pooled", "lstm"), ("pooled", "ngram")]:
        with pytest.raises(SystemExit):
            train.main(["--kind", kind, "--arch", arch, "--keep-opt", "--out", str(tmp_path)])


def test_track_every_covers_pooled_and_consortium_units(corpus, tmp_path, monkeypatch):
    def fake(model, secret, device, encode=None):
        return {"exposure": 1.0, "secret_logprob": -1.0, "extracted": False}

    monkeypatch.setattr(canary, "measure_torch", fake)
    common = ("--arch", "lstm", "--k", "3", "--no-ckpt", "--track-every", "2")
    pooled = run(corpus, tmp_path / "pooled", "--kind", "pooled", *common)
    assert [t["step"] for t in pooled["track"]] == [2, 4] and all(0 < t["owner_test"] < 10 for t in pooled["track"])
    con = run(corpus, tmp_path / "con", "--kind", "consortium", "--H", "1", *common)
    assert [r["step"] for r in con["rounds"]] == [2, 4]  # every 2 steps, not only at 1000 and the end
    assert all(0 < r["merged"]["owner_test"] < 10 and len(r["insider"]) == 2 for r in con["rounds"])
    with pytest.raises(ValueError):  # merges exist only at round ends, so N must be a multiple of H
        run(corpus, tmp_path / "bad", "--kind", "consortium", "--H", "4", *common)


@pytest.mark.parametrize("kind", ["local", "pooled"])
def test_local_and_pooled_units_keep_one_optimizer_for_the_whole_run(corpus, tmp_path, monkeypatch, kind):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    seen = []  # (first step, optimizer, AdamW step count when the chunk starts)
    real = train.train_steps

    def spy(model, opt, sources, first_step, n, total, peak):
        p = next(iter(opt.param_groups[0]["params"]))
        seen.append((first_step, id(opt), int(opt.state[p]["step"]) if p in opt.state else 0))
        return real(model, opt, sources, first_step, n, total, peak)

    monkeypatch.setattr(train, "train_steps", spy)
    # --track-every 1 splits the 4 steps into 4 chunks, the most chances for a hidden reset.
    r = run(corpus, tmp_path / kind, "--kind", kind, "--arch", "lstm", "--no-ckpt", "--track-every", "1")
    assert [f for f, _, _ in seen] == [1, 2, 3, 4]
    assert len({o for _, o, _ in seen}) == 1  # one optimizer, never rebuilt
    assert [s for _, _, s in seen] == [0, 1, 2, 3]  # its state carries on: no hidden reset
    assert len(r["val"]) == len(r["test"]) == 3 and r["curve"][-1]["step"] == 4  # validation and test are logged
