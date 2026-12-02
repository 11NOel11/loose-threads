# Pre-registrations

Predictions written down before the runs that test them, with the date they were frozen. They are guesses; a
failed one is reported as failed. A difference counts only if it is larger than 2 sd across seeds.

## Proposal (late Oct), scored on the main grid
- P1: the cost of averaging (merged vs pooled) is under 10% for H <= 50 and over 25% for H >= 500.
- P2: the party with the least data loses the most.
- P3: a canary planted 10 or more times keeps exposure above 6 bits in the merged LSTM and transformer.

## Main grid, frozen 18 Nov before any main-grid result existed
- E1 equal fit: at k=10 the merged consortium sits below the owner's pull-back curve at the same test loss
  (median gap > 1 bit, LSTM and transformer).
- E2: that gap is larger at H=500 than at H=10 in at least 2 of 3 seeds per model.
- I1 insider: at H=500, k=100, another member's view (its own last update removed) exceeds the merge by a median
  > 1 bit; at H=10 within 0.5 bit.
- T1: with tuned rates the transformer's cost vs pooled at H=10 falls below 10%.
- B1 subword: the subword transformer's merged k=100 exposure is within 2 bits of the character transformer's.

Verdicts (3 seeds, `tables/score_main.txt`, `tables/equal_fit_followup.json`):
| Prediction | LSTM | Transformer | Subword tf | Verdict |
|---|---|---|---|---|
| P1 | 1.7%, 2.5%; 26.4% | 17.9%, 17.9%; 27.6% | 11.6% (H=10), 24.1% (H=500) | pass LSTM only |
| P2 (small setting, H=500) | court 30.8% < Python 35.1% | court 23.8% < Python 27.8% | court 24.9% vs Python 23.9% | fails for char models; subword within noise |
| P3 (k=10) | 14.9, 17.8, 4.9, 1.4 bits | 3.1, 4.7, 2.7, 2.3 bits | 3.0, 3.1, 6.4, 3.0 bits | fails at k=10 in all but three cells: LSTM H=10 and H=50, subword H=200 (6.4 +- 4.5, inside seed noise); k=100 stays at the 19.93-bit ceiling |
| E1 | median 8.5 bits | median 11.2 bits | - | pass against pull-back; against the owner's early-stopped model the gap is inside seed noise |
| E2 | 3/3 | 0/3 | - | pass LSTM, fail transformer |
| I1 (final round) | 6.2 bits | 0.0 | 0.0 | pass LSTM only; earlier rounds give up to +8.7 bits for the transformer |
| T1 | - | 17.9% | - | fail |
| B1 | - | 19.93 | 19.93 | pass, but both at the ceiling |

## B1 kept optimizer state, frozen 22 Nov before the run
- Q1 quality: kept state cuts the cost vs pooled by >= 8 points for tf and tf-bpe at H <= 50, by < 3 points for
  the LSTM at every H, and by < 6 points for every model at H=500.
- Q2: at k=10 the kept-state merge's exposure exceeds the reset merge's by >= 2 bits for tf and tf-bpe at H <= 50.
- Q3 equal fit: against the owner's early-stopped model, the kept-state merge's exposure gap is within +-2 bits in
  every (model, H) cell at k=10.
- Q4: members' views within 2 bits of the reset runs' values in every cell.
- Q5: the small party's gain over training alone grows with kept state at every H.
(Its decision rule named a scaled run on a pretrained model; that clause is void, since the course does not allow
pretrained models.)

## K1 learning rate and warm-up, frozen 25 Nov
Transformer, H=10, no canary. Reset and kept optimizers over the top 10 learning rates of the tuning grid (seed 0);
reset at the tuned lr with the warm-up restarted over the first 2, 5 or 10 steps of every round (3 seeds).
- K1a: the reset arm's best lr is below 0.00785; the kept arm's best lr is at or above it.
- K1b: re-warming over 10 steps recovers at least half of the reset-to-keep gap (cost <= 11.2%).
- K1c: re-warming over 2 steps recovers less than over 10.
Meaning decided in advance: reset (at its best lr) or re-warm within 2 points of keep (<= 6.5%) -> "a reset hurts
because it removes the warm-up"; neither below 13% -> the cost is not a warm-up artifact; in between -> report both.

## S0 which Adam moment, frozen 2 Dec
Transformer, no canary, H=10 and 500, 3 seeds: reset, kept, keep only m, keep only v (`--keep-only`), all logging
update sizes.
- M1: keeping only v recovers most of the reset cost at H=10 (cost <= 8%).
- M2: keeping only m recovers little at H=10 (cost >= 14%).
- M3: at H=500 all four arms are within 5 points of each other.
- M4: at H=10 a reset round's first update is >= 3x the mean of its steps 5-10; with kept state <= 1.5x. Keep only
  v looks like kept, keep only m like reset.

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

## S2 averaged optimizer state, warm-up need, small party, frozen 2 Dec
Written before any S2 unit ran (S1 still running, unread). 72 units, 3 seeds: `--avg-opt` (Adam moments averaged at
every merge) at H=10 over 4 rates and at H=500, heterogeneous and mixed; keep only v plus re-warm-up 10; pooled
models with no warm-up (`--warmup 0`) for both transformers and the LSTM; the small-party setting with kept and
averaged state.
- B1: averaged state, mixed, H=10, best of 4 rates: cost <= 1.5%; heterogeneous: averaged <= kept at the same rate.
- B2: averaged state at H=500, heterogeneous: within 2 points of kept (23.6%).
- B3: keep only v + re-warm-up 10 within 1.5 points of re-warm-up 10 alone (7.2%).
- B4: warm-up need = pooled test loss with no warm-up / with 100 steps - 1, at the tuned rate: transformer >= 5%,
  LSTM <= 1%, in the order LSTM < subword < character transformer, the order of their reset costs.
- B5: the small party's gain over training alone on its tenth, H=10, with kept and with averaged state: each at
  least as large as reset's 52.9%.

