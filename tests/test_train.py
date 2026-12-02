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

    def spy(model, opt, sources, first_step, n, total, peak, *rest):
        p = next(iter(opt.param_groups[0]["params"]))
        seen.append((first_step, id(opt), int(opt.state[p]["step"]) if p in opt.state else 0))
        return real(model, opt, sources, first_step, n, total, peak, *rest)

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


def test_rewarm_restarts_the_warm_up_in_every_round(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    lrs = []  # the lr of every optimizer step
    real_step = torch.optim.AdamW.step

    def spy(self, *args, **kw):
        lrs.append(self.param_groups[0]["lr"])
        return real_step(self, *args, **kw)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    common = ("--kind", "consortium", "--arch", "lstm", "--no-ckpt", "--H", "2")
    rw = run(corpus, tmp_path / "rw", *common, "--rewarm", "2")
    rw_lrs, lrs[:] = list(lrs), []
    base = run(corpus, tmp_path / "base", *common)
    assert rw["id"].endswith("rw2") and not base["id"].endswith("rw2")
    # 2 rounds x 3 parties x 2 steps; in every round the first step gets half the usual lr, the second the usual lr.
    assert len(rw_lrs) == len(lrs) == 12
    for i, (a, b) in enumerate(zip(rw_lrs, lrs)):
        assert a == pytest.approx(b * (0.5 if i % 2 == 0 else 1.0))


def test_rewarm_is_refused_where_it_means_nothing(tmp_path):
    for args in [("--kind", "pooled", "--arch", "lstm"), ("--kind", "consortium", "--arch", "lstm", "--H", "2")]:
        with pytest.raises(SystemExit):
            train.main([*args, "--rewarm", "4", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):  # a negative length would give a negative learning rate
        train.main(["--kind", "consortium", "--arch", "lstm", "--H", "10", "--rewarm", "-2", "--out", str(tmp_path)])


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


@pytest.mark.parametrize("moment", ["m", "v"])
def test_keep_only_one_moment_forgets_the_other_every_round(corpus, tmp_path, monkeypatch, moment):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    counts = []  # (tm, tv) of the first parameter when each step starts
    real_step = train.SplitAdam.step

    def spy(self):
        s = self.state[self.param_groups[0]["params"][0]]
        counts.append((s.get("tm", 0), s.get("tv", 0)))
        return real_step(self)

    monkeypatch.setattr(train.SplitAdam, "step", spy)
    r = run(corpus, tmp_path, "--kind", "consortium", "--arch", "lstm", "--no-ckpt", "--H", "2", "--keep-only", moment)
    assert r["id"].endswith(f"keep{moment}")
    # 2 rounds x 3 parties x 2 steps. A party's kept count goes 0, 1 then 2, 3; the forgotten one restarts at 0.
    kept, lost = (0, 1) if moment == "m" else (1, 0)
    party0 = [counts[0], counts[1], counts[6], counts[7]]
    assert [c[kept] for c in party0] == [0, 1, 2, 3]
    assert [c[lost] for c in party0] == [0, 1, 0, 1]


def test_log_update_records_one_norm_per_step_per_party(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    r = run(corpus, tmp_path, "--kind", "consortium", "--arch", "lstm", "--no-ckpt", "--H", "2", "--log-update")
    assert r["id"].endswith("lu") and len(r["update_norm"]) == 3
    assert all(len(u) == 4 and all(x > 0 for x in u) for u in r["update_norm"])


def test_keep_only_and_log_update_are_refused_where_they_mean_nothing(tmp_path):
    bad = [
        ("--kind", "pooled", "--arch", "lstm", "--keep-only", "v"),
        ("--kind", "local", "--arch", "lstm", "--log-update"),
        ("--kind", "consortium", "--arch", "lstm", "--keep-only", "v", "--keep-opt"),
    ]
    for args in bad:
        with pytest.raises(SystemExit):
            train.main([*args, "--out", str(tmp_path)])


def test_beta2_default_keeps_old_ids_and_appears_only_when_changed():
    args = ["--kind", "consortium", "--arch", "tf", "--H", "10", "--out", "x"]
    assert train.unit_id(train.parse_args(args)) == "consortium-tf-s0-k0-H10"  # results already on disk stay valid
    assert train.unit_id(train.parse_args([*args, "--beta2", "0.999"])) == "consortium-tf-s0-k0-H10"
    assert train.unit_id(train.parse_args([*args, "--beta2", "0.95"])) == "consortium-tf-s0-k0-H10-beta2_0.95"


@pytest.mark.parametrize("extra", [(), ("--keep-opt",), ("--keep-only", "m"), ("--avg-opt",)])
def test_beta2_reaches_the_optimizer(corpus, tmp_path, monkeypatch, extra):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    betas = []
    real = train.train_steps

    def spy(model, opt, *rest):
        betas.append(tuple(opt.param_groups[0]["betas"]))
        return real(model, opt, *rest)

    monkeypatch.setattr(train, "train_steps", spy)
    run(corpus, tmp_path, "--kind", "consortium", "--arch", "lstm", "--no-ckpt", "--H", "2", "--beta2", "0.95", *extra)
    assert betas and all(b == (0.9, 0.95) for b in betas)  # every party, every round


def test_beta2_default_changes_nothing(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    common = ("--kind", "consortium", "--arch", "lstm", "--no-ckpt", "--H", "2")
    old = run(corpus, tmp_path / "old", *common)
    explicit = run(corpus, tmp_path / "explicit", *common, "--beta2", "0.999")
    smaller = run(corpus, tmp_path / "smaller", *common, "--beta2", "0.95")
    assert old["test"] == explicit["test"] and old["id"] == explicit["id"]
    assert smaller["test"] != old["test"]


def test_beta2_is_refused_for_ngram_units_and_outside_0_1(tmp_path):
    bad = [
        ("--kind", "pooled", "--arch", "ngram", "--beta2", "0.95"),
        ("--kind", "consortium", "--arch", "lstm", "--beta2", "1.0"),
        ("--kind", "consortium", "--arch", "lstm", "--beta2", "0"),
    ]
    for args in bad:
        with pytest.raises(SystemExit):
            train.main([*args, "--out", str(tmp_path)])


def test_avg_opt_with_one_party_is_the_kept_optimizer(corpus, tmp_path, monkeypatch):
    """Averaging one party's Adam state with itself changes nothing, so the unit must match --keep-opt."""
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    out = {}
    for name, flag in [("avg", "--avg-opt"), ("keep", "--keep-opt")]:
        common = ["--kind", "consortium", "--arch", "lstm", "--no-ckpt", "--H", "2", "--steps", "6", "--threads", "1"]
        train.main([*common, flag, "--corpora", "a", "--data-dir", corpus, "--out", str(tmp_path / name)])
        (path,) = (tmp_path / name / "results").glob("*.json")
        out[name] = json.loads(path.read_text())
    assert out["avg"]["id"].endswith("avgopt")
    assert out["avg"]["test"] == pytest.approx(out["keep"]["test"], rel=1e-5)


def test_avg_opt_gives_every_party_the_same_state_after_a_merge(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    seen = []
    real = train.average_states

    def spy(opts, weights):
        real(opts, weights)
        p = opts[0].param_groups[0]["params"][0]
        seen.append((sum(weights), [o.state[p]["v"].clone() for o in opts]))

    monkeypatch.setattr(train, "average_states", spy)
    r = run(corpus, tmp_path, "--kind", "consortium", "--arch", "lstm", "--no-ckpt", "--H", "2", "--avg-opt")
    assert len(seen) == 2 and r["id"].endswith("avgopt")  # 4 steps, H=2: two merges
    for total, vs in seen:
        assert total == pytest.approx(1.0) and len(vs) == 3
        assert all(torch.equal(vs[0], v) for v in vs[1:]) and vs[0].abs().sum() > 0


def test_avg_opt_and_warmup_are_refused_where_they_mean_nothing(tmp_path):
    for args in [
        ("--kind", "pooled", "--arch", "lstm", "--avg-opt"),
        ("--kind", "consortium", "--arch", "lstm", "--avg-opt", "--keep-opt"),
        ("--kind", "consortium", "--arch", "lstm", "--avg-opt", "--keep-only", "v"),
        ("--kind", "pooled", "--arch", "lstm", "--warmup", "-1"),
    ]:
        with pytest.raises(SystemExit):
            train.main([*args, "--out", str(tmp_path)])


def test_warmup_length_is_a_setting_and_is_reset_by_the_next_unit(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(canary, "measure_torch", lambda *args, **kw: {"exposure": 0.0})
    r = run(corpus, tmp_path / "wu0", "--kind", "pooled", "--arch", "lstm", "--no-ckpt", "--warmup", "0")
    assert r["id"].endswith("wu0") and train.lr_at(1, 10, 1.0) == pytest.approx(1.0)  # no warm-up: full rate at step 1
    r = run(corpus, tmp_path / "default", "--kind", "pooled", "--arch", "lstm", "--no-ckpt")
    assert "wu" not in r["id"] and train.lr_at(1, 3000, 1.0) == pytest.approx(0.01)
