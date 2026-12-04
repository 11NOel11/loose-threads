# Results used in the report

Every number in the report comes from one of these files. Each was written by the command next to it (the
README's Reproduce section has the runs that produce `runs/main`, `runs/followup`, `runs/keepopt` and `runs/s0`). Three seeds
everywhere; "mean +- sd (n=3)" means over seeds.

| File | Written by | Used for |
|---|---|---|
| `tuned.json` | `grid best runs/tune` | tuned learning rates and n-gram settings (Section 3) |
| `tune_ngram_per_party.md` | `tune_ngram` | each party's own n-gram setting |
| `data_description.md` | `describe` | the data table (Section 2) |
| `score_main.txt` | `score runs/main` | cost vs pooled, predictions P1-P3, E1, E2, I1, T1, B1s (Sections 4-5) |
| `score_followup.txt` | `score runs/followup` | the follow-up grid (owner early-stopped models, members' views) |
| `equal_fit.json` | `equal_fit runs/main` | pull-back control, equal-fit figure |
| `equal_fit_followup.json` | `equal_fit runs/followup` | early-stopping control and members' views by round (Section 5) |
| `table1_keepopt.md` | `table1 runs/main runs/keepopt table1.json` | Table 1: alone, pooled, consortium; reset vs kept optimizer (Q1); k=10 exposure reset vs kept (Q2) |
| `equal_fit_keepopt.json` | `equal_fit runs/keepopt` | kept-optimizer merges against the owner's early-stopped model (Q3) |
| `score_s0.txt` | `score_mech runs/s0 runs/main` | K1 learning-rate sweep and re-warm-up, keep one Adam moment, first-update size (K1, M1-M4) |
| `score_s1s2.txt` | `score_s1s2 runs` | every arm at its own best learning rate (A1-A6); averaged Adam state, warm-up need, small party (C1-C5) |
| `errors.md`, `errors.json` | `errors runs/main --json errors.json` (2 Dec rerun, with the indent class and window position) | extra loss by party, character class and line position (Section 4) |
| `generation.md` | `generation runs/main` | whose style samples copy; canary appearances (Section 6) |
| `generation_study.md`, `generation_study.json` | `generation runs/main --study --json generation_study.json` (k=0 units only) | samples vs real text: character and 3-gram JS, distinct 4-grams, overlap with training text, own style (Section 6) |

| `fig_gap.txt` | `scripts/report/fig_gap.py runs docs/figures` | Figures 2 and 3 (cost by arm and H; cost by learning rate) and every value they plot |
| `fig_teaser.txt` | `scripts/report/fig_teaser.py runs/s0/results docs/figures` | Figure 1 (update size around six merges; first-step ratio 2.72) |
| `fig_equal_fit.txt` | `scripts/report/fig_equal_fit.py runs/followup/reports/equal_fit.json docs/figures/equal_fit_gap.png` | Figure 4, equal-fit protection (Section 5) |
| `insider.txt` | `scripts/report/insider.py docs/tables/equal_fit_followup.json` | what a member sees beyond the merge (Section 5) |

Pre-registered predictions and their verdicts: [`../PREREGISTRATION.md`](../PREREGISTRATION.md). Every run with
its date, size and outcome: [`../EXPERIMENT_LOG.md`](../EXPERIMENT_LOG.md).
