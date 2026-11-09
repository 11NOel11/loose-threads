# loose-threads

Several parties each train a copy of a language model on their own text, and the copies are averaged into one model.
We ask two questions:

1. **Does the merged model still work on each party's text?**
2. **Can a secret hidden in one party's text be recovered from it?**

We study them with small models trained from scratch (an n-gram model, an LSTM and a small transformer) on three
parties with very different text: Python source code, books from Project Gutenberg, and US court opinions.

AI2210 course project, group Zeroth_Order: Noel Thomas, Anel Murat, Afsah Buraaq. The plan is in
[`docs/proposal.pdf`](docs/proposal.pdf). The questions come from the open
[Project Tapestry](https://github.com/The-AI-Alliance/tapestry) planning issue
[#209](https://github.com/The-AI-Alliance/tapestry/issues/209).

## Status
Setting up. Code, experiments and results come in through reviewed pull requests; open work is tracked in the issues.

## How we work
See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Licence
Apache 2.0, see [`LICENSE`](LICENSE).
