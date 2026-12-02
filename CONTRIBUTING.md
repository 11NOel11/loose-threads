# How to contribute

Short rules, the same for everyone and for any AI tool you use. Start with [`AGENTS.md`](AGENTS.md) for how the repo
is organised. If you use an AI assistant, point it at both files; you are responsible for every line it writes.

## The rules
1. **Never push to `main`.** Work on your own branch, named `<your-name>/<issue#>-<topic>`, e.g. `anel/4-data-stats`.
2. **Every change reaches `main` through a pull request.**
3. **A teammate reviews every PR.** Request a review from someone who did not write the change; once they approve and
   all of these are true, the author merges:
   - CI is green (format, lint, tests).
   - New behaviour has a test.
   - Docs are updated: the README if usage changed, a docstring if the *why* is not obvious, and a row in
     `docs/EXPERIMENT_LOG.md` if you ran anything.
   - Anything left unfinished is an open issue, linked in the PR under "Follow-ups".
4. **Noel approves before the merge** when the PR:
   - deletes or rewrites code someone else wrote, including when you resolve a merge conflict by dropping their version;
   - changes `docs/PREREGISTRATION.md`, `docs/RESULTS_*.md`, this file, or `.github/`.
   GitHub requests Noel's review automatically for the files above (`.github/CODEOWNERS`). For the first case, tick the box
   in the PR template and tag `@11NOel11`.
5. **Merge with "Create a merge commit".** Squash and rebase merges are switched off, so everyone's commits stay in
   the history. The branch is deleted after the merge.

## Day to day
```bash
git switch main && git pull
git switch -c anel/4-data-stats
# work, then commit small steps, signed off:
git commit -s -m "Add character frequency table for each party"
git push -u origin anel/4-data-stats
gh pr create --fill
```
- Commit from your own GitHub account. The history is how the course sees who did what.
- One logical change per commit, message in the imperative ("Add …", "Fix …").
- Keep PRs small (under about 300 changed lines). Two small PRs beat one big one.
- `main` moved while you worked? `git pull origin main` into your branch and fix conflicts there, never on `main`.

## Checks (CI runs the same on every PR)
```bash
ruff format --check . && ruff check .
pytest -q
```
The tests use tiny synthetic data, so they need no corpus download.

## What never goes in git
- Corpus text (`data/*.txt`); the fetch scripts rebuild it. Only `data/PROVENANCE.json` and the frozen Python party
  (`data/python.*.txt`, PSF licence; it cannot be rebuilt identically on every machine) are tracked.
- Results, checkpoints, logs, virtual environments.
- Passwords, tokens, cluster addresses, personal paths.

## Experiments
- **Predictions first.** Add the prediction to `docs/PREREGISTRATION.md` and merge it *before* the run, so the
  commit time proves it came first.
- **Log every job** in `docs/EXPERIMENT_LOG.md`, append-only, failures included.
- **Every number in the report comes from a file a script wrote.** If it can't be traced, it doesn't go in.

## Code style
Python 3.11+, ruff with line length 120. Plain functions and small modules, no dead code, every random choice takes
an explicit seed.
