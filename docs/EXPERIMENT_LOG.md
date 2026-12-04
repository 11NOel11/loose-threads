# Experiment log

Append only. Every run behind a number in the report, oldest first. "Unit" = one training run (`train.py`).
Runs from 18 Nov on used one AMD MI210 GPU per job; earlier runs were CPU only.

| Date | Run | Units | What | Outcome |
|---|---|---|---|---|
| 2 Nov | pilot | 16 | one party, no averaging; canary planted 100 times | canary recovered exactly in 4 of 4 runs: the leakage test works |
| 6-9 Nov | phase 1 | 210 | first full grid, default learning rates, CPU | transformer consortium 7% behind pooled even on mixed text; lr suspected, so the grid was re-run with tuning |
| 18 Nov | tuning | 60 | 20 trials per neural model on the pooled model's validation loss | `tables/tuned.json`: lstm 0.00616, tf 0.00785, tf-bpe 0.00785 |
| 18-19 Nov | main grid | 300 | the proposal's grid with tuned settings, 3 seeds; predictions frozen before it started | `tables/score_main.txt`; verdicts in PREREGISTRATION.md |
| 19 Nov | follow-up | 60 | owner's own model stopped every 100 steps (early-stopping control) and members' views at every round | `tables/equal_fit_followup.json`: equal-fit protection inside seed noise |
| 19 Nov | subword re-run | - | subword transformer re-run with parties weighted by characters | `tables/score_main.txt` (subword rows) |
| 21 Nov | n-gram switch | - | n-gram baseline moved to the absolute-discount CharNGram, re-tuned (24 settings) | order 6, discount 0.9; neural results unchanged |
| 22 Nov | keep-opt | 12 | transformer, each party keeps its AdamW across merges (`--keep-opt`), H=10 and 500, het and mixed | `tables/table1_keepopt.md`: H=10 cost vs pooled 17.9% -> 4.5% (not pre-registered) |
| 22 Nov | Q kept state | 186 | every consortium setting again with kept optimizers (pre-registered) | `tables/table1_keepopt.md` (all three models); kept state cuts the transformer's cost at every H and does not help the LSTM |
| 2 Dec | S0 | 54 | K1: lr sweep for reset vs kept optimizer + re-warm-up (29); which Adam moment matters, with update sizes (25); error analysis with the indent class | 51 of 54 (the 3 keep-only-m H=10 units crashed: kept m over a v re-estimated from one gradient diverges); keeping only v changes nothing (`tables/score_s0.txt`); `tables/errors.md` rerun |
| 2 Dec | S1 | 219 | every arm at its own best learning rate, 3 seeds | 219 of 219; transformer H=10 vs pooled: reset 9.8%, ramp 7.3%, kept Adam 4.1%; H=500 stays above 20% (`tables/score_s1s2.txt` A1-A6, `tables/fig_gap.txt`) |
| 2 Dec | S2 | 72 | averaged optimizer state, keep only v + re-warm-up, no-warm-up pooled models, small party | 72 of 72; averaged Adam state 2.1% at H=10 (mixed text 1.7%), 19.6% at H=500 (one rate); small party 52.9 / 58.7 / 59.3% below training alone (`tables/score_s1s2.txt` C1-C5) |
