"""Run one unit of the experiment and write its result to {out}/results/{id}.json.

Kinds of unit. Every unit with the same --arch and --seed starts from the same weights, and party i draws its
batches from its own seeded stream, so it sees the same batches in every unit.
  local       one party (--party) trains alone for --steps steps.
  pooled      one model for --steps steps; each step takes one batch from every party and weights the parties'
              losses by training-text size (the H=1 limit of the consortium, without optimizer resets).
  consortium  each party trains --H steps from the current merge, then the copies are merged with weights
              proportional to training-text size; repeated until each party has done --steps steps. A new AdamW
              is built every round, as in Tapestry's proof-of-concept node; with --keep-opt each party keeps
              its own AdamW (moment estimates and step count) across rounds instead, to measure what the reset
              costs. --rewarm N scales the learning rate up linearly over the first N steps of every round,
              which tests whether a reset hurts only because the fresh AdamW starts without a warm-up.
              --keep-only m or v keeps just one of Adam's moments (with its own step count, optim.SplitAdam) and
              resets the other every round, to find which one the reset cost comes from. --log-update records
              the size of every update (L2 norm of the change in all weights) for each party.
--beta2 sets Adam's second-moment decay (default 0.999, torch's default, so default units are unchanged). v averages
over about 1/(1 - beta2) steps, so a smaller beta2 means less is lost when a fresh optimizer has to rebuild it.
The learning rate follows one schedule per party over its --steps steps (100 warm-up steps, then cosine), so a
party's schedule is the same alone or in the consortium. For --arch ngram, merging adds counts, which is exact,
so the merged n-gram is the pooled one and only local and pooled units exist.

Example:
    python -m loose_threads.train --kind consortium --arch lstm --seed 0 --H 50 --k 10 --out runs/
"""

import argparse
import hashlib
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from . import canary
from .bpe import codec_for
from .data import DATA_DIR, SPLITS, build_parties
from .merge import merge, remove_own
from .models import SEQ, VOCAB, build
from .ngram import ASCII, CharNGram
from .optim import SplitAdam, average_states

DEFAULT_CORPORA = "python,gutenberg,legal"
BATCH = 32
WARMUP = 100
BETA1, BETA2 = 0.9, 0.999  # torch's AdamW defaults; --beta2 changes the second
LR = {"lstm": 2e-3, "tf": 1e-3, "tf-bpe": 1e-3}  # phase-1 defaults; tuned rates are passed with --lr
CURVE_EVERY = 1000  # steps per party between learning-curve points; a multiple of every H in the grid


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--kind", choices=["local", "pooled", "consortium"], required=True)
    p.add_argument("--arch", choices=["lstm", "tf", "tf-bpe", "ngram"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--corpora", default=DEFAULT_CORPORA)
    p.add_argument("--party", type=int, default=0, help="party index for --kind local")
    p.add_argument("--H", type=int, default=50, help="local steps between merges (consortium)")
    p.add_argument("--k", type=int, default=0, help="canary copies planted in --canary-party")
    p.add_argument("--canary-party", type=int, default=0)
    p.add_argument("--small", type=int, default=-1, help="party whose training text is cut to a tenth (-1: none)")
    p.add_argument("--mixed", action="store_true", help="re-split the training texts across parties first")
    p.add_argument("--steps", type=int, default=3000, help="training steps per party")
    p.add_argument("--lr", type=float, default=None, help="peak learning rate (default depends on --arch)")
    p.add_argument("--order", type=int, default=6, help="n-gram order (the model sees order - 1 characters)")
    p.add_argument("--discount", type=float, default=0.9, help="n-gram absolute discount")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--out", required=True)
    p.add_argument("--no-ckpt", action="store_true")
    p.add_argument(
        "--keep-opt",
        action="store_true",
        help="consortium units: each party keeps its own optimizer state across merges instead of a new AdamW",
    )
    p.add_argument(
        "--rewarm",
        type=int,
        default=0,
        help="consortium units: linear learning-rate warm-up over the first N steps of every round (0: none)",
    )
    p.add_argument(
        "--keep-only",
        choices=["m", "v"],
        default=None,
        help="consortium units: each party keeps only this Adam moment (and its step count) across merges",
    )
    p.add_argument(
        "--avg-opt",
        action="store_true",
        help="consortium units: parties keep their Adam moments and average them at every merge, like the weights",
    )
    p.add_argument("--warmup", type=int, default=100, help="linear warm-up steps at the start of training (0: none)")
    p.add_argument("--log-update", action="store_true", help="record the L2 norm of every weight update, per party")
    p.add_argument("--beta2", type=float, default=BETA2, help="Adam's second-moment decay (neural units)")
    p.add_argument(
        "--track-every",
        type=int,
        default=0,
        help="score the canary party's test loss and the canary every N steps (divides 1000): local canary-party "
        "and pooled units record it as 'track'; consortium units with --k > 0 as 'rounds' (N must be a multiple of "
        "--H; default every 1000 steps)",
    )
    p.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    p.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    return p.parse_args(argv)


def unit_id(a) -> str:
    parts = [a.kind, a.arch, f"s{a.seed}", f"k{a.k}"]
    if a.kind == "local":
        parts.append(f"p{a.party}")
    if a.kind == "consortium":
        parts.append(f"H{a.H}")
    if a.small >= 0:
        parts.append(f"small{a.small}")
    if a.mixed:
        parts.append("mixed")
    if a.corpora != DEFAULT_CORPORA:
        parts.append(a.corpora.replace(",", "+"))
    if a.canary_party != 0:
        parts.append(f"cp{a.canary_party}")
    if a.arch == "ngram":
        parts.append(f"o{a.order}")
        if a.discount != 0.9:
            parts.append(f"d{a.discount:g}")
    if a.steps != 3000:
        parts.append(f"T{a.steps}")
    if a.lr is not None:
        parts.append(f"lr{a.lr:g}")
    if a.track_every:
        parts.append(f"trk{a.track_every}")
    if a.keep_opt:
        parts.append("keepopt")
    if a.rewarm:
        parts.append(f"rw{a.rewarm}")
    if a.avg_opt:
        parts.append("avgopt")
    if a.warmup != 100:
        parts.append(f"wu{a.warmup}")
    if a.keep_only:
        parts.append(f"keep{a.keep_only}")
    if a.log_update:
        parts.append("lu")
    if a.beta2 != BETA2:
        parts.append(f"beta2_{a.beta2:g}")
    return "-".join(parts)


def to_ids(text: str, device, codec=None) -> torch.Tensor:
    ids = codec.encode(text) if codec is not None else [ord(c) for c in text]
    return torch.tensor(ids, dtype=torch.long, device=device)


def lr_at(step: int, total: int, peak: float) -> float:
    """step counts from 1. Linear warm-up over WARMUP steps, then cosine decay; the last step still moves."""
    return peak * (min(1.0, step / WARMUP) if WARMUP else 1.0) * 0.5 * (1 + math.cos(math.pi * (step - 1) / total))


def batch_loss(model, data, gen):
    ix = torch.randint(0, len(data) - SEQ - 1, (BATCH,), generator=gen).tolist()
    x = torch.stack([data[i : i + SEQ] for i in ix])
    y = torch.stack([data[i + 1 : i + SEQ + 1] for i in ix])
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def train_steps(model, opt, sources, first_step, n, total, peak, rewarm=0, log=None):
    """n optimizer steps. `sources` is a list of (data, generator, weight); each step draws one batch from every
    source and minimises the weighted sum of their losses. rewarm > 0 scales the learning rate by
    min(1, i / rewarm) on the i-th of these n steps. If `log` is a list, the L2 norm of each step's change in all
    weights is appended to it."""
    model.train()
    params = list(model.parameters())
    for step in range(first_step, first_step + n):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, peak) * (min(1.0, (step - first_step + 1) / rewarm) if rewarm else 1.0)
        loss = sum(w * batch_loss(model, data, gen) for data, gen, w in sources)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = [q.detach().clone() for q in params] if log is not None else None
        opt.step()
        if log is not None:
            log.append(math.sqrt(sum((q.detach() - b).pow(2).sum().item() for q, b in zip(params, before))))


@torch.no_grad()
def eval_loss(model, data, max_windows=None, char_len=None) -> float:
    """Mean next-token loss over non-overlapping windows of the whole text, per character: the total is divided by
    the number of characters the predicted tokens cover (char_len[token]; one per token when char_len is None)."""
    was_training = model.training
    model.eval()
    starts = list(range(0, len(data) - SEQ - 1, SEQ))[:max_windows]
    total, count = 0.0, 0
    for i in range(0, len(starts), 256):
        x = torch.stack([data[s : s + SEQ] for s in starts[i : i + 256]])
        y = torch.stack([data[s + 1 : s + SEQ + 1] for s in starts[i : i + 256]])
        logits = model(x)
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").item()
        count += y.numel() if char_len is None else char_len[y].sum().item()
    model.train(was_training)
    return total / count


@torch.no_grad()
def sample(model, prompt: str, n: int, seed: int, device, temperature: float = 0.8, codec=None) -> str:
    """n tokens sampled after the prompt, decoded to text."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    x = to_ids(prompt, device, codec).unsqueeze(0)
    out = []
    for _ in range(n):
        logits = model(x[:, -SEQ:])[0, -1] / temperature
        nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=gen)
        out.append(nxt.item())
        x = torch.cat([x, nxt.view(1, 1)], 1)
    model.train()
    return codec.decode(out) if codec is not None else "".join(map(chr, out))


def initial_model(arch: str, seed: int, device, vocab: int = VOCAB) -> torch.nn.Module:
    """The starting weights of every unit with this arch and seed (also used to rebuild the start later)."""
    torch.manual_seed(seed)
    return build(arch, vocab).to(device)


def run_torch(a, parties, secret, device):
    codec = codec_for(a.arch, a.data_dir)
    char_len = codec.char_lengths().to(device)
    model = initial_model(a.arch, a.seed, device, codec.vocab)
    peak = a.lr if a.lr is not None else LR[a.arch]
    train = [to_ids(p["train"], device, codec) for p in parties]
    val = [to_ids(p["val"], device, codec) for p in parties]
    gens = [torch.Generator().manual_seed(10_000 * a.seed + i) for i in range(len(parties))]
    sizes = [len(p["train"]) for p in parties]  # characters, not tokens: the subword codec splits texts unevenly
    curve = []

    def record(step):
        curve.append({"step": step, "val": [eval_loss(model, v, 200, char_len) for v in val]})

    def new_opt():
        return torch.optim.AdamW(model.parameters(), lr=peak, betas=(BETA1, a.beta2), weight_decay=0.0)

    if a.kind in ("local", "pooled"):
        if a.kind == "local":
            sources = [(train[a.party], gens[a.party], 1.0)]
        else:
            sources = [(t, g, n / sum(sizes)) for t, g, n in zip(train, gens, sizes)]
        opt = new_opt()
        chunk = a.track_every or CURVE_EVERY
        if CURVE_EVERY % chunk:
            raise ValueError(f"--track-every must divide {CURVE_EVERY}")
        tracking = a.track_every and (a.kind == "pooled" or a.party == a.canary_party)
        owner_test = to_ids(parties[a.canary_party]["test"], device, codec)
        track = []
        for start in range(1, a.steps + 1, chunk):
            n = min(chunk, a.steps - start + 1)
            train_steps(model, opt, sources, start, n, a.steps, peak)
            done = start + n - 1
            if done % CURVE_EVERY == 0 or done == a.steps:
                record(done)
            if tracking:  # local: the owner stopped early at this step, the natural equal-fit control
                m = canary.measure_torch(model, secret, device, codec.encode)
                track.append({"step": done, "owner_test": eval_loss(model, owner_test, char_len=char_len), **m})
    else:
        if a.steps % a.H:
            raise ValueError("--steps must be a multiple of --H")
        score_every = a.track_every or CURVE_EVERY  # merges can only be scored at the end of a round
        if a.track_every and (a.track_every % a.H or CURVE_EVERY % a.track_every):
            raise ValueError(f"--track-every must be a multiple of --H and divide {CURVE_EVERY}")
        current = {k: v.clone() for k, v in model.state_dict().items()}
        # load_state_dict copies into the same parameter tensors, so a party's optimizer stays tied to the model's
        # parameters across rounds and its moments simply continue from where that party left off.
        if a.keep_only or a.avg_opt:
            party_opts = [SplitAdam(model.parameters(), lr=peak, betas=(BETA1, a.beta2)) for _ in parties]
        else:
            party_opts = [new_opt() for _ in parties] if a.keep_opt else None
        updates = [[] for _ in parties] if a.log_update else None
        rounds = []
        for r in range(a.steps // a.H):
            ends = []
            for i in range(len(parties)):
                model.load_state_dict(current)
                opt = party_opts[i] if party_opts else new_opt()
                if a.keep_only:
                    opt.forget("v" if a.keep_only == "m" else "m")
                log = updates[i] if updates else None
                train_steps(model, opt, [(train[i], gens[i], 1.0)], r * a.H + 1, a.H, a.steps, peak, a.rewarm, log)
                ends.append({k: v.clone() for k, v in model.state_dict().items()})
            last_start, current = current, merge(current, ends, sizes)
            if a.avg_opt:
                average_states(party_opts, [n / sum(sizes) for n in sizes])
            done = (r + 1) * a.H
            curve_point = done % CURVE_EVERY == 0 or done == a.steps
            score_point = a.k > 0 and (done % score_every == 0 or done == a.steps)
            if curve_point or score_point:
                model.load_state_dict(current)
            if curve_point:
                record(done)
            if score_point:  # members see every merge: score it, and each member's view of this round
                owner_test = to_ids(parties[a.canary_party]["test"], device, codec)
                merged_view = {
                    "owner_test": eval_loss(model, owner_test, char_len=char_len),
                    **canary.measure_torch(model, secret, device, codec.encode),
                }
                views = insider_views(a, model, last_start, ends, sizes, parties, secret, device, codec)
                rounds.append({"step": done, "merged": merged_view, "insider": views})
        model.load_state_dict(current)
    result = {
        "val": [eval_loss(model, v, char_len=char_len) for v in val],
        "test": [eval_loss(model, to_ids(p["test"], device, codec), char_len=char_len) for p in parties],
        "curve": curve,
        "samples": [sample(model, p["test"][:64], 300, a.seed, device, codec=codec) for p in parties],
    }
    if a.kind != "local" or a.party == a.canary_party:
        result["canary"] = canary.measure_torch(model, secret, device, codec.encode)
    if a.kind in ("local", "pooled") and track:
        result["track"] = track
    if a.kind == "consortium" and a.log_update:
        result["update_norm"] = [[round(x, 7) for x in u] for u in updates]
    if a.kind == "consortium" and a.k > 0:
        result["rounds"] = rounds
        result["insider"] = rounds[-1]["insider"]  # the final round, as before
    return model, result


def insider_views(a, model, last_start, ends, sizes, parties, secret, device, codec):
    """What each other member can compute from the final merge and its own last-round weights: the merge of the
    remaining parties' last updates (merge.remove_own). Scored on the canary and on the canary party's test text."""
    merged = {k: v.clone() for k, v in model.state_dict().items()}
    owner_test = to_ids(parties[a.canary_party]["test"], device, codec)
    char_len = codec.char_lengths().to(device)
    views = []
    for j in range(len(parties)):
        if j == a.canary_party:
            continue
        model.load_state_dict(remove_own(last_start, merged, ends[j], sizes[j] / sum(sizes)))
        views.append(
            {
                "member": j,
                "owner_test": eval_loss(model, owner_test, char_len=char_len),
                **canary.measure_torch(model, secret, device, codec.encode),
            }
        )
    model.load_state_dict(merged)
    return views


def run_ngram(a, parties, secret):
    def fit(text):
        return CharNGram(a.order, "absolute_discount", discount=a.discount, vocab=ASCII).fit([text])

    if a.kind == "local":
        model = fit(parties[a.party]["train"])
    else:
        model = CharNGram.merge([fit(p["train"]) for p in parties])
    result = {"val": [model.loss([p["val"]]) for p in parties], "test": [model.loss([p["test"]]) for p in parties]}
    if a.kind != "local" or a.party == a.canary_party:
        result["canary"] = canary.measure(canary.ngram_next_digits(model), secret)
    return result


def data_hashes(data_dir, corpora):
    path = os.path.join(data_dir, "PROVENANCE.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        prov = json.load(f)
    return {c: {part: prov.get(c, {}).get(part, {}).get("sha256") for part in SPLITS} for c in corpora}


def bpe_hash(data_dir):
    with open(os.path.join(data_dir, "bpe.json"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None):
    a = parse_args(argv)
    if a.arch == "ngram" and a.kind == "consortium":
        raise SystemExit("n-gram merging is exact: use --kind pooled for the merged n-gram")
    if a.keep_opt and (a.kind != "consortium" or a.arch == "ngram"):
        raise SystemExit("--keep-opt only applies to neural consortium units (other units never reset the optimizer)")
    if (a.keep_only or a.log_update) and (a.kind != "consortium" or a.arch == "ngram"):
        raise SystemExit("--keep-only and --log-update only apply to neural consortium units")
    if sum([bool(a.keep_only), a.keep_opt, a.avg_opt]) > 1:
        raise SystemExit("--keep-only, --keep-opt and --avg-opt are different ways to treat the state: pick one")
    if a.avg_opt and (a.kind != "consortium" or a.arch == "ngram"):
        raise SystemExit("--avg-opt only applies to neural consortium units")
    if a.warmup < 0 or (a.arch == "ngram" and a.warmup != 100):
        raise SystemExit("--warmup must be 0 or more and only applies to neural units")
    global WARMUP
    WARMUP = a.warmup
    if a.rewarm and (a.kind != "consortium" or a.arch == "ngram" or not 0 < a.rewarm <= a.H):
        raise SystemExit("--rewarm only applies to neural consortium units and must be at most --H")
    if a.beta2 != BETA2 and a.arch == "ngram":
        raise SystemExit("--beta2 is Adam's; n-gram units have no optimizer")
    if not 0 < a.beta2 < 1:
        raise SystemExit("--beta2 must be between 0 and 1")
    uid = unit_id(a)
    out_json = os.path.join(a.out, "results", uid + ".json")
    if os.path.exists(out_json):
        print("exists, skipping", uid)
        return
    torch.set_num_threads(a.threads)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    corpora = a.corpora.split(",")
    small = a.small if a.small >= 0 else None
    parties, secret = build_parties(corpora, a.seed, a.k, a.canary_party, small, a.mixed, a.data_dir)
    t0 = time.time()
    model = None
    if a.arch == "ngram":
        result = run_ngram(a, parties, secret)
    else:
        model, result = run_torch(a, parties, secret, device)
    record = dict(
        id=uid,
        args=vars(a),
        corpora=corpora,
        data_sha256=data_hashes(a.data_dir, corpora),
        bpe_sha256=bpe_hash(a.data_dir) if a.arch == "tf-bpe" else None,
        secret=secret,
        device=str(device),
        torch=torch.__version__,
        train_chars=[len(p["train"]) for p in parties],
        seconds=time.time() - t0,
        **result,
    )
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    if model is not None and not a.no_ckpt:
        os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
        torch.save(model.state_dict(), os.path.join(a.out, "ckpt", uid + ".pt"))
    with open(out_json + ".tmp", "w") as f:
        json.dump(record, f)
    os.replace(out_json + ".tmp", out_json)
    test = [round(x, 4) for x in result["test"]]
    print(uid, "test", test, "canary", result.get("canary"), f"{record['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
