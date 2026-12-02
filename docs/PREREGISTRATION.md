# Pre-registrations

Predictions written down before the runs that test them, with the date they were frozen. They are guesses; a
failed one is reported as failed. A difference counts only if it is larger than 2 sd across seeds.
Where the dates come from: the proposal's predictions are in `docs/proposal.pdf`; the main-grid, kept-state, K1 and
S0 predictions were written in our project notes on the dates given and copied into this file on 2 Dec, so for
those the repo itself does not prove the date. S1 and S2 were committed here (commit 18bd273, pushed 2 Dec) while
their runs were still going.

## Proposal (late Oct), scored on the main grid
- P1: the cost of averaging (merged vs pooled) is under 10% for H <= 50 and over 25% for H >= 500.
- P2: the party with the least data loses the most (small setting: the legal party cut to a tenth).
- P3: a canary planted 10 or more times keeps exposure above 6 bits in the merged LSTM and transformer.

## Main grid, frozen 18 Nov before any main-grid result existed
- E1 equal fit: at k=10 the merged consortium sits below the owner's pull-back curve at the same test loss
  (median gap > 1 bit, LSTM and transformer).
- E2: that gap is larger at H=500 than at H=10 in at least 2 of 3 seeds per model.
- I1 insider: at H=500, k=100, another member's view (its own last update removed) exceeds the merge by a median
  > 1 bit; at H=10 within 0.5 bit.
- T1: with tuned rates the transformer's cost vs pooled at H=10 falls below 10%.
- B1s subword: the subword transformer's merged k=100 exposure is within 2 bits of the character transformer's.

Verdicts (3 seeds, `tables/score_main.txt`, `tables/equal_fit_followup.json`):
| Prediction | LSTM | Transformer | Subword tf | Verdict |
|---|---|---|---|---|
| P1 | 1.7%, 2.5%; 26.4% | 17.9%, 17.9%; 27.6% | 11.6% (H=10), 24.1% (H=500) | pass LSTM only |
| P2 (small setting, H=500) | court 30.8% < Python 35.1% | court 23.8% < Python 27.8% | court 24.9% vs Python 23.9% | fails for char models; subword within noise |
| P3 (k=10) | 14.9, 17.8, 4.9, 1.4 bits | 3.1, 4.7, 2.7, 2.3 bits | 3.0, 3.1, 6.4, 3.0 bits | fails at k=10 in all but three cells: LSTM H=10 and H=50, subword H=200 (6.4 +- 4.5, inside seed noise); holds at k=100 (12.0 to 19.9 bits) |
| E1 | median 8.5 bits | median 11.2 bits | - | pass against pull-back; against the owner's early-stopped model the gap is inside seed noise |
| E2 | 3/3 | 0/3 | - | pass LSTM, fail transformer |
| I1 (final round) | 6.2 bits | 0.0 | 0.0 | pass LSTM only; earlier rounds give up to +8.7 bits for the transformer |
| T1 | - | 17.9% | - | fail |
| B1s | - | 19.93 | 19.93 | pass, but both at the ceiling |

## Q kept optimizer state, frozen 22 Nov before the run
- Q1 quality: kept state cuts the cost vs pooled by >= 8 points for tf and tf-bpe at H <= 50, by < 3 points for
  the LSTM at every H, and by < 6 points for every model at H=500.
- Q2: at k=10 the kept-state merge's exposure exceeds the reset merge's by >= 2 bits for tf and tf-bpe at H <= 50.
- Q3 equal fit: against the owner's early-stopped model, the kept-state merge's exposure gap is within +-2 bits in
  every (model, H) cell at k=10.
- Q4: members' views within 2 bits of the reset runs' values in every cell.
- Q5: the small party's gain over training alone grows with kept state at every H.
(Its decision rule named a scaled run on a pretrained model; that clause is void, since the course does not allow
pretrained models.)

Verdicts (3 seeds; Q1 and Q2 from `tables/table1_keepopt.md`, Q3 from `tables/equal_fit_keepopt.json`):
- Q1: transformer -13.4 and -11.8 points at H=10 and 50 (pass); subword -8.1 (pass) and -6.7 (fails at H=50);
  LSTM within 3 points at every H (pass; kept state is 1.0 +- 0.4 points worse at H=50); every model < 6 points at
  H=500 (pass).
- Q2: the mean difference is >= 2 bits in all four transformer and subword cells at H <= 50, but only subword H=10
  (+13.6 +- 1.7 bits) is beyond 2 sd.
- Q3: fails as worded in 5 of the 8 LSTM and transformer cells by the mean (LSTM H=10, 50, 200; transformer H=10,
  50); only LSTM H=50 (+3.1 +- 1.0 bits) is beyond 2 sd from zero. The subword model has no k=10 early-stop rows.
- Q4, Q5: not scored yet.

## K1 learning rate and warm-up, frozen 25 Nov
Transformer, H=10, no canary. Reset and kept optimizers over the top 10 learning rates of the tuning grid (seed 0);
reset at the tuned lr with the warm-up restarted over the first 2, 5 or 10 steps of every round (3 seeds).
- K1a: the reset arm's best lr is below 0.00785; the kept arm's best lr is at or above it.
- K1b: re-warming over 10 steps recovers at least half of the reset-to-keep gap (cost <= 11.2%).
- K1c: re-warming over 2 steps recovers less than over 10.
Meaning decided in advance: reset (at its best lr) or re-warm within 2 points of keep (<= 6.5%) -> "a reset hurts
because it removes the warm-up"; neither below 13% -> the cost is not a warm-up artifact; in between -> report both.

Verdicts (`tables/score_s0.txt`; the lr sweep is seed 0 only, re-warm-up 3 seeds):
- K1a: reset's best lr is 0.00379 (pass); kept's best is 0.00483 (fails: kept is flat at 3.8-4.5% from 0.00483 to
  0.01).
- K1b: re-warm over 10 steps gives 7.4 +- 0.8% (pass, <= 11.2%).
- K1c: 2 steps 13.1 +- 0.5%, 5 steps 9.1 +- 0.5%, 10 steps 7.4% (pass).
- Meaning: reset at its best lr is 9.0% and re-warm 7.4%, neither within 2 points of keep (4.5%) and both below
  13%, so the in-between case: both effects are reported.

## S0 which Adam moment, frozen 2 Dec
Transformer, no canary, H=10 and 500, 3 seeds: reset, kept, keep only m, keep only v (`--keep-only`), all logging
update sizes.
- M1: keeping only v recovers most of the reset cost at H=10 (cost <= 8%).
- M2: keeping only m recovers little at H=10 (cost >= 14%).
- M3: at H=500 all four arms are within 5 points of each other.
- M4: at H=10 a reset round's first update is >= 3x the mean of its steps 5-10; with kept state <= 1.5x. Keep only
  v looks like kept, keep only m like reset.

Verdicts (`tables/score_s0.txt`, 3 seeds):
- M1 fails: keeping only v gives 17.9 +- 1.3%, the same as reset (17.9 +- 0.3%).
- M2 cannot be scored: the 3 keep-only-m units at H=10 crashed and at H=500 they diverged (kept m divided by a v
  re-estimated from one gradient).
- M3 fails: keep only m diverged; the other three arms range from 23.6 (kept) to 29.1 (keep only v), 5.5 points.
- M4: kept 1.02 (pass); reset 2.72 (misses >= 3); keep only v 2.54, like reset, not kept.

## S1 every arm at its own best learning rate, frozen 2 Dec
Written before any S1 unit ran; the S0 one-seed sweep had been seen (reset best 0.00379 -> 9.0%, kept 0.00483 -> 3.8%).
219 units, 3 seeds: transformer H=10 at 7 learning rates x {reset, kept, re-warm-up 10} x {heterogeneous, mixed};
H=500 at 3 rates x {reset, kept}; pooled transformer and LSTM, and LSTM H=10 {reset, kept}, over the same rates.
Each arm's best rate = lowest mean validation loss over 3 seeds; cost is test loss against the pooled model at its
own best rate.
- A1: heterogeneous H=10: reset 8-11%, kept 3-5%, re-warm-up 10 4-7%.
- A2: kept's cost moves less than 2 points over rates >= 0.00483; reset's best rate is <= 0.00483.
- A3: mixed H=10: reset minus kept <= 6 points, and kept <= 3%.
- A4: LSTM H=10: |reset - kept| <= 2 points and both < 4%.
- A5: pooled transformer: the best rate's test loss is within 1% of the loss at 0.00785.
- A6: transformer H=500: no rate brings reset or kept below 20%.

Verdicts (`tables/score_s1s2.txt`, 3 seeds). The pooled transformer's best rate is 0.00785, the main grid's rate,
and at that rate S1 gives reset 17.9% and kept 4.5% again.
- A1: reset 9.8 +- 0.7% at 0.00379 (pass); kept 4.1 +- 0.0% at 0.00616 (pass); re-warm-up 10 7.3 +- 0.4% (fails,
  0.3 above the range). Its best rate, 0.01, is the top of the grid.
- A2 passes: kept moves 0.4 points over rates >= 0.00483; reset's best rate is 0.00379.
- A3 passes: mixed reset 6.9%, kept 2.3% (4.6 points apart).
- A4 passes: LSTM reset 2.0 +- 0.2%, kept 2.0 +- 0.7%.
- A5 passes: the pooled transformer's best rate is 0.00785 itself.
- A6 passes: the lowest H=500 cost over every rate is 21.7% (kept at 0.00379); reset 23.7%.

## S2 averaged optimizer state, warm-up need, small party, frozen 2 Dec
Written before any S2 unit ran (S1 still running, unread). 72 units, 3 seeds: `--avg-opt` (Adam moments averaged at
every merge) at H=10 over 4 rates and at H=500, heterogeneous and mixed; keep only v plus re-warm-up 10; pooled
models with no warm-up (`--warmup 0`) for both transformers and the LSTM; the small-party setting with kept and
averaged state.
- C1: averaged state, mixed, H=10, best of 4 rates: cost <= 1.5%; heterogeneous: averaged <= kept at the same rate.
- C2: averaged state at H=500, heterogeneous: within 2 points of kept (23.6%).
- C3: keep only v + re-warm-up 10 within 1.5 points of re-warm-up 10 alone (7.2% in our notes; 7.4% in `tables/score_s0.txt` once a repeated seed is counted once).
- C4: warm-up need = pooled test loss with no warm-up / with 100 steps - 1, at the tuned rate: transformer >= 5%,
  LSTM <= 1%, in the order LSTM < subword < character transformer, the order of their reset costs.
- C5: the small party's gain over training alone on its tenth, H=10, with kept and with averaged state: each at
  least as large as reset's 52.9%.

Verdicts (`tables/score_s1s2.txt`, 3 seeds, cost against the pooled transformer at its best rate):
- C1, mixed part fails narrowly: with the rate picked by validation loss (the S1 rule) averaged state costs
  1.7 +- 1.0% (at 0.00785), above 1.5% and below the stated failure line of 3%; the lowest test cost over the 4 rates
  is 1.4%. Heterogeneous part passes: averaged is below kept at all 4 rates (2.1 +- 0.6% vs 4.1% at 0.00616).
- C2 fails: averaged state at H=500 is 19.6 +- 1.1%, 4.0 points below kept at the same rate (23.6%), not within 2.
  Only 0.00785 was run. Mixed H=500 with averaged state: 8.2 +- 1.4%.
- C3 passes: keep only v + re-warm-up 10 gives 6.1 +- 0.8% against 7.4% for re-warm-up 10 alone at the same rate.
- C4: the order passes (LSTM 2.8 < subword 3.9 < character transformer 9.2 +- 1.8%, at each model's tuned rate:
  0.01, 0.00785, 0.00785). The LSTM level fails (> 1%): its mean is one seed, seed 2 at +9.6%; seeds 0 and 1 are
  -0.3% and -0.9%.
- C5 passes: the small party's gain is 58.7 +- 0.5% with kept state and 59.3 +- 0.4% with averaged state (reset
  52.9 +- 0.3%).

