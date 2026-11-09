# Working in this repo (for people and AI agents)

A map of the repo and how work moves through it. Nearly everything here is a current choice, not a rule: if
something should change, open a `question` issue and change it.

## The project in two lines
Three parties each train a copy of a small language model on their own text; every H steps the copies are averaged.
We measure how well the merged model works on each party's text and whether a secret planted in one party's text can
be recovered from it. More: [`README.md`](README.md); the plan: [`docs/proposal.pdf`](docs/proposal.pdf).

## Where work lives
- **Issues** hold every task and open question. Each task has Goal, Done when and Needs; each question says what
  evidence closes it.
- **"Blocked by"** in an issue's sidebar shows what it waits on. A bot adds the `ready` label once nothing blocks it.
- **Milestones** are the four stages. A stage ends when its gate (in the milestone description) is met.
- **The weekly agenda issue** (label `agenda`) lists what to discuss, PRs waiting for review, and what got done.

```bash
gh issue list --label ready --search "no:assignee"   # free tasks nothing is blocking
gh issue edit <N> --add-assignee @me                 # take one
gh issue view <N>                                    # Goal, Done when, Needs
```

Labels worth knowing: `blocking` (others wait on it), `free-to-take` (no update for 2 days, anyone can take it over),
`needs-cluster` (the full run needs more than a laptop; develop on the small setting and ask in the issue for a full
run), `for-meeting` (needs a discussion), `good-first-task`.

## Questions and decisions
Anyone can close a question once the evidence it asks for is posted: write the choice and the reason in a comment.
Add `for-meeting` if it needs a talk. Reopen it if new evidence says otherwise.

## Fixed by the course (these do not change)
From the AI2210 project brief, section 8.2: pretrained models are not allowed; every learnable parameter is trained
from scratch on the project training data. That excludes pretrained weights or embeddings, transfer learning,
fine-tuning methods such as adapters or LoRA, and external model APIs that produce features, labels or predictions.
Standard libraries and public model implementations are fine. Anything fitted to data is fitted on the training split.

## Current habits (change them through a question if they get in the way)
- Small PRs that say `Closes #N`, reviewed by a teammate before merging (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).
- Tests run on tiny synthetic data, so CI needs no corpus download.
- Seeds are explicit; predictions go into `docs/PREREGISTRATION.md` before the run; report numbers come from files a
  script wrote.
- Corpus text, results, checkpoints, tokens, personal paths and server details stay out of git.

## If you are an AI agent
Your person decides what gets pushed, posted or closed; ask before doing any of those.
