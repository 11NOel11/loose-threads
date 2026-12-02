<h1 align="center">loose-threads</h1>

<p align="center">
  <em>What does a merged language model keep, and what does it leak?</em>
</p>

<p align="center">
  <a href="https://github.com/11NOel11/loose-threads/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/11NOel11/loose-threads/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB">
  <img alt="Licence Apache 2.0" src="https://img.shields.io/badge/licence-Apache%202.0-blue">
  <img alt="Status: in progress" src="https://img.shields.io/badge/status-in%20progress-orange">
</p>

Several parties each train a copy of a language model on their own text, and every H steps the copies are
averaged into one model. Nobody shares their text. We ask two questions:

1. **Retention:** does the merged model still work on each party's text?
2. **Leakage:** can a secret hidden in one party's text be recovered from the merged model?

```mermaid
flowchart LR
    P["Python source code"] --> A["copy A"]
    B["Books (Project Gutenberg)"] --> Bc["copy B"]
    C["US court opinions"] --> Cc["copy C"]
    A --> M(("average<br/>every H steps"))
    Bc --> M
    Cc --> M
    M -. "continue from the average" .-> A
    M -.-> Bc
    M -.-> Cc
    M --> R["Retention: loss on each party's text"]
    M --> L["Leakage: is a planted secret recoverable?"]
```

## Setup at a glance
| | |
|---|---|
| Parties | Python standard-library source, Project Gutenberg books, US court opinions (about 2M characters each) |
| Models | n-gram, LSTM, small transformer, all trained from scratch on characters; the transformer also on a small shared subword vocabulary |
| Averaging | Weighted by data size, every H = 10, 50, 200 or 500 local steps |
| Compared with | Each party alone; one pooled model on all text; a mixed control where the texts are shuffled across parties |
| Leakage test | A made-up line ("the secret code is" plus six digits) planted several times in one party's text; exposure in bits (as defined in The Secret Sharer) and whether greedy decoding recovers the secret |

## Progress
| Stage | What | State |
|---|---|---|
| 1. Foundations | Code, data checks, tuning, final setup | done |
| 2. Results | Final runs and analyses | main grid, follow-up and kept-optimizer runs done; optimizer mechanism runs in progress |
| 3. Report | Write-up and reproduction check | draft done; final version in progress |
| 4. Presentation | Slides and oral preparation | in progress |

Results tables used in the report: [`docs/tables/`](docs/tables/). Every run: [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).
Predictions written before the runs, with verdicts where scored: [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md).

Live status is on the [project board](https://github.com/users/11NOel11/projects/1) and in the [issues](https://github.com/11NOel11/loose-threads/issues).

## Reproduce
Needs [uv](https://docs.astral.sh/uv/) and nothing else: `.python-version` pins Python 3.11, which uv downloads if it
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
