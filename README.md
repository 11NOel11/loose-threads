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
| Models | n-gram, LSTM, small transformer; all trained from scratch on characters |
| Averaging | Weighted by data size, every H = 10, 50, 200 or 500 local steps |
| Compared with | Each party alone; one pooled model on all text; a mixed control where the texts are shuffled across parties |
| Leakage test | A made-up line ("the secret code is" plus six digits) planted several times in one party's text; exposure in bits (as defined in The Secret Sharer) and whether greedy decoding recovers the secret |

## Progress
| Stage | What | State |
|---|---|---|
| 1. Foundations | Code, data checks, tuning, final setup | in progress |
| 2. Results | Final runs and analyses | not started |
| 3. Report | Write-up and reproduction check | not started |
| 4. Presentation | Slides and oral preparation | not started |

Live status is on the [project board](https://github.com/users/11NOel11/projects/1) and in the [issues](https://github.com/11NOel11/loose-threads/issues).

## Reproduce
Added with the first code pull requests.

## Repository layout
Added with the first code pull requests.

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
