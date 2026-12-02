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
Predictions frozen before the runs, with verdicts: [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md).

Live status is on the [project board](https://github.com/users/11NOel11/projects/1) and in the [issues](https://github.com/11NOel11/loose-threads/issues).

## Reproduce
Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/). Every step writes files; numbers in the report come from them.
```bash
uv sync                                             # torch, numpy, pytest, ruff
uv run pytest -q                                    # tests on tiny synthetic data (no download)
uv run --python 3.11.15 python -I scripts/fetch_data.py   # party texts + data/PROVENANCE.json (sha256 per file)
uv run python -m loose_threads.bpe                  # the shared subword vocabulary, data/bpe.json
uv run python -m loose_threads.grid tune > tune.txt # 20 tuning trials per model
uv run python -m loose_threads.run tune.txt --out runs/tune --gpus 1 --workers 8
uv run python -m loose_threads.grid best runs/tune > tuned.json
uv run python -m loose_threads.grid main tuned.json > main.txt   # 300 units: 3 seeds of every setting
uv run python -m loose_threads.run main.txt --out runs/main --gpus 1 --workers 8
uv run python -m loose_threads.score runs/main      # results table and the pre-registered predictions
mkdir -p runs/main/reports
uv run python -m loose_threads.equal_fit runs/main --out runs/main/reports/equal_fit.json
uv run python -m loose_threads.errors runs/main     # extra loss by party, character class, line position
uv run python -m loose_threads.generation runs/main # whose style samples copy; canary appearances
uv run python -m loose_threads.describe             # the data description
uv run --group plots python -m loose_threads.figures runs/main/reports
```
The Python party is the standard library of the interpreter that runs `fetch_data.py`; our copy came from Python
3.11.15, so use that version to rebuild identical files (the sha256 values in `PROVENANCE.json` check this).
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
