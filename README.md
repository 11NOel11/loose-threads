<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hero_dark.png">
    <img alt="Three threads, one per party (Python, books, court opinions), meeting in a knot at every merge; each thread is thickest right after a merge, where its measured weight update is largest" src="docs/figures/hero_light.png" width="760">
  </picture>
</p>

<h1 align="center">Merge often, blame the optimizer. Merge rarely, blame the text.</h1>

<p align="center"><b>What it costs three parties to train one small language model by averaging weights instead of sharing text, and what the merged model leaks.</b></p>

<p align="center">
  <a href="docs/report.pdf"><b>Report (PDF)</b></a> ·
  <a href="site/index.html">Writeup page</a> ·
  <a href="#reproduce">Reproduce</a> ·
  <a href="docs/PREREGISTRATION.md">Predictions</a>
</p>

<p align="center">
  <a href="https://github.com/11NOel11/loose-threads/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/11NOel11/loose-threads/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-111111">
  <a href="LICENSE"><img alt="Licence: Apache 2.0" src="https://img.shields.io/badge/licence-Apache%202.0-111111"></a>
</p>

Three parties hold Python source code, public-domain books and US court opinions. Each trains a copy of a small
model on its own text, and every H steps the copies are averaged (federated averaging). Nobody shares text. We measure
how far the merged model falls behind one model trained on all the text (pooled), and whether a secret planted in one
party's text can be recovered from it.

## TL;DR
Transformer of 1.85M parameters, trained from scratch, about 1.8M characters per party, means over 3 seeds.

- **At frequent merges the cost is mostly the optimizer.** Merging every 10 steps, the merged model is 17.9% worse than
  pooled. Tuning the learning rate for merging and keeping or averaging Adam's state brings it to 2.1%, without sharing
  any text (1.7% when every party holds the same mixed text).
- **At rare merges the cost is the text.** Merging every 500 steps, the same fixes only take 23.7% to 19.6%, while the
  same merge on identically mixed text costs 8.2%.
- **Most of the privacy gain is a worse fit.** With a secret planted 10 times, the merged model leaks 0.0 to 4.2 bits
  less than the owner's own model stopped early at the same loss, inside seed noise in every cell. Three seeds cannot
  rule out a few bits of real protection either.

Every number above is in the report and comes from a file a script wrote: [`docs/tables/`](docs/tables/) (its
README names the command for each file). Every run: [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

## Setup at a glance
| | |
|---|---|
| Parties | Python standard-library source, Project Gutenberg books, US court opinions (about 2M characters each) |
| Models | n-gram, LSTM, small transformer, all trained from scratch on characters; the transformer also on a small shared subword vocabulary |
| Averaging | Weighted by data size, every H = 10, 50, 200 or 500 local steps |
| Compared with | Each party alone; one pooled model on all text; a mixed control where the texts are shuffled across parties |
| Leakage test | A made-up line ("the secret code is" plus six digits) planted several times in one party's text; exposure in bits (as defined in The Secret Sharer) and whether greedy decoding recovers the secret |

## Reproduce
Needs [uv](https://docs.astral.sh/uv/) and nothing else (without uv: `pip install -r requirements.txt` on Python 3.11
gives the same pinned versions): `.python-version` pins Python 3.11, which uv downloads if it
is missing, so another Python on the machine (Anaconda, say) is never picked up, and `uv.lock` pins every package
version. Numbers in the report come from the files the commands below write.

### Check on a laptop (about 5 minutes)
Times are from a fresh clone on a 14-core Apple-silicon laptop, CPU only.
```bash
uv sync --locked                                    # Python 3.11, torch, numpy, pytest, ruff (about 20 s)
uv run pytest -q                                    # tests on tiny synthetic data, no download (about 3.5 min)
uv run python -I scripts/fetch_data.py              # builds two parties, checks the frozen Python party (about 25 s)
git diff --exit-code data/PROVENANCE.json           # no output: every file matches our sha256 values
uv run python -m loose_threads.train --kind consortium --arch lstm --H 10 --steps 100 \
    --out runs/smoke --device cpu                   # one small unit end to end (about 1 min)
```
One test is skipped unless matplotlib is installed (`uv sync --group plots`); it only checks the figures.
`fetch_data.py` rewrites `data/PROVENANCE.json` from the files it built, so the `git diff` line is the check: it
compares them with the hashes committed here.

### The full pipeline
```bash
uv run python -m loose_threads.bpe                  # the shared subword vocabulary, data/bpe.json
uv run python -m loose_threads.grid tune > tune.txt # 20 tuning trials per model
uv run python -m loose_threads.run tune.txt --out runs/tune --gpus 1 --workers 8
uv run python -m loose_threads.grid best runs/tune > tuned.json
uv run python -m loose_threads.grid main tuned.json > main.txt   # 300 units: 3 seeds of every setting
uv run python -m loose_threads.run main.txt --out runs/main --gpus 1 --workers 8
O=runs/main/reports && mkdir -p $O                                       # every report lands here
uv run python -m loose_threads.score runs/main > $O/score_main.txt    # cost vs pooled, predictions P1-P3, E1, I1, T1
uv run python -m loose_threads.equal_fit runs/main --out $O/equal_fit.json              # pull-back control
uv run python -m loose_threads.errors runs/main --json $O/errors.json > $O/errors.md    # extra loss by class, position
uv run python -m loose_threads.generation runs/main > $O/generation.md                  # style share, canary text
uv run python -m loose_threads.describe > $O/data_description.md
uv run python -m loose_threads.grid followup tuned.json > followup.txt   # owner stopped early, members' views
uv run python -m loose_threads.run followup.txt --out runs/followup --gpus 1 --workers 8
uv run python -m loose_threads.equal_fit runs/followup --out runs/followup/reports/equal_fit.json
uv run python -m loose_threads.grid optstate tuned.json > optstate.txt   # every setting with kept optimizers
uv run python -m loose_threads.run optstate.txt --out runs/keepopt --gpus 1 --workers 8
uv run python -m loose_threads.table1 runs/main runs/keepopt table1.json > table1_keepopt.md
uv run python -m loose_threads.equal_fit runs/keepopt --out runs/keepopt/reports/equal_fit.json
uv run python -m loose_threads.grid k1 tuned.json > s0.txt && uv run python -m loose_threads.grid mech tuned.json >> s0.txt
uv run python -m loose_threads.run s0.txt --out runs/s0 --gpus 1 --workers 8
uv run python -m loose_threads.score_mech runs/s0 runs/main > score_s0.txt
uv run python -m loose_threads.run docs/units/s1.txt --out runs/s1 --gpus 1 --workers 8   # S1, unit list as run
uv run python -m loose_threads.run docs/units/s2.txt --out runs/s2 --gpus 1 --workers 8   # S2
uv run python -m loose_threads.score_s1s2 runs > score_s1s2.txt
uv run --group plots python -m loose_threads.figures runs/main/reports --runs runs/s0
# the report's figures and the values they plot (docs/figures/, docs/tables/fig_*.txt, insider.txt)
uv run --group plots python scripts/report/fig_gap.py runs docs/figures > fig_gap.txt
uv run --group plots python scripts/report/fig_teaser.py runs/s0/results docs/figures > fig_teaser.txt
uv run --group plots python scripts/report/fig_equal_fit.py runs/followup/reports/equal_fit.json docs/figures/equal_fit_gap.png > fig_equal_fit.txt
uv run python scripts/report/insider.py runs/followup/reports/equal_fit.json > insider.txt
# the writeup page's data and the README hero, from the same run files
uv run python scripts/site/make_site_data.py runs/s0/results runs runs/followup/reports/equal_fit.json runs/gen/rollouts.jsonl site/data.js
uv run --group plots python scripts/site/make_hero.py site/data.js docs/figures
```
The Python party is standard-library source from a Linux build of Python 3.11.15. The standard library's file list
differs between builds of the same version (a macOS build gives 138 files where ours has 140), so the three
`data/python.*.txt` files are kept in the repository; `fetch_data.py` checks them against `PROVENANCE.json` and
rebuilds only the other two parties, which come out identical on any machine. `--rebuild-python` builds the party
from your own interpreter instead (the numbers will then differ slightly from the report's).
One difference from the text the report's runs were trained on: in one generated file of the training split, the
build machine's paths (233 occurrences on 231 lines, out of 1.8M characters) are replaced by neutral paths of
the same length. `PROVENANCE.json` records both hashes (`sha256` for the file here, `sha256_as_run` for the original),
so a rerun trains on almost, not exactly, the same Python text.
The report's runs used torch 2.9.1; `uv.lock` pins the version a fresh install gets (2.15.0).
`run` resumes: finished units are skipped. `--gpus 0` runs on the CPU (slow: the grid is about 1,000 CPU-hours).

## Repository layout
| Path | What |
|---|---|
| `loose_threads/data.py` | Loading the splits, planting canaries, the mixed re-split |
| `loose_threads/models.py`, `ngram.py`, `bpe.py` | LSTM and transformer; the character n-gram (absolute discounting); the character codec and the shared subword vocabulary |
| `loose_threads/train.py` | One unit: a party alone, the pooled model, or the consortium (merge every H steps) |
| `loose_threads/merge.py` | Weight arithmetic: merging, pulling a model back towards its start, removing one's own update |
| `loose_threads/canary.py` | Exact exposure over all 10^6 secrets, and greedy extraction |
| `loose_threads/grid.py`, `run.py` | Tuning and main unit lists; running a list over a machine's GPUs |
| `loose_threads/score.py`, `equal_fit.py`, `errors.py`, `generation.py`, `describe.py`, `figures.py` | Analyses and figures |
| `scripts/fetch_data.py` | Builds the party texts from their public sources |
| `scripts/report/` | The report's figures and the insider-view numbers, from the run outputs |
| `scripts/site/`, `site/` | The writeup page; `make_site_data.py` writes `site/data.js` from the same run files |
| `docs/report.pdf`, `docs/figures/`, `docs/tables/` | The report, its figures, and every results file it cites |
| `requirements.txt` | The same pinned versions as `uv.lock`, for pip |
| `tests/` | One test file per module, on tiny synthetic data |

## How we work
Every change goes through a pull request; tasks and open questions are issues with their dependencies linked.
A bot labels an issue `ready` once nothing blocks it, and a weekly agenda issue collects what needs discussing.
Start with [`AGENTS.md`](AGENTS.md) (for people and AI assistants alike), then [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Team
AI2210 Deep Learning course project, group Zeroth_Order: Noel Thomas, Anel Murat, Afsah Buraaq.
The plan is in [`docs/proposal.pdf`](docs/proposal.pdf). The questions are motivated by the open
[Project Tapestry](https://github.com/The-AI-Alliance/tapestry) planning issue
[#209](https://github.com/The-AI-Alliance/tapestry/issues/209), which lists both.

## Licence
Apache 2.0, see [`LICENSE`](LICENSE).
