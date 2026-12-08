# STATUS

Update every week: what ran, what is next, open problems.

## 2026-12-09 (review at end of day 1 of the code evaluation)
Ran (all recorded in `records/`): listening check (50 background clips, 5 possible aircraft); AST audio-only 5 folds seed 0
(CV clip AP 99.68 ± 0.38); `--score_env` added; AST env AP 96.17 ± 0.91 vs CNN 90.70 ± 2.35; M1 and M2 fold 1 (env AP 97.52 / 97.18,
inside noise; M2 gates ~0). Label-shuffle check inconclusive.

Open problems, most important first:
1. ~~Fair CNN comparison~~ DONE 2026-12-09: CNN-MFCC under the MetaAST protocol (same folds, early stopping) scores env AP
   87.88 ± 3.19 (all 5 folds, seed 0); AST 96.17 ± 0.91, +8.3 AP, AST ahead on every fold (+14.3, +11.0, +4.0, +5.6, +6.5). The
   published-protocol CNN (90.70) was the stronger CNN, so the earlier +5.5 was the conservative comparison.
2. **One seed only.** No statistics yet. Needs AST seeds 1, 2 with `--score_env`, then the corrected repeated-CV t-test and block bootstrap.
3. **Shuffle-labels check inconclusive** (AUC 0.77 with scrambled training labels). Repeat with seeds 1, 2 before trusting AST numbers.
4. **M1 engine-type bug FOUND AND FIXED 2026-12-09.** Real engtype values are turbofan 470, turboprop 114, piston 37, turboshaft 4;
   the code matched the substring "jet", so all 470 turbofan clips had no engine-type target. Fixed in `metaast/data.py` (turbofan counts
   as jet; turboshaft ignored) with a test. The existing M1 fold-1 runs (env AP 97.52, test-fold clip AP 0.9854) used the broken
   target and must be rerun; do not cite them. M1 5 folds x 3 seeds has not started, so no other result is affected.
5. **M2 not bit-reproducible** (same config gave best epoch 0, then 3); seed noise is about 0.4 AP on fold-1 clip AP.
6. **Thresholded metrics unstable.** Validation-chosen clip thresholds range 0.10 to 0.84 across folds, so macro-F1 and FNR at the
   threshold swing (fold 1 test-fold FNR 0.5). Headline with AP/AUC; report threshold metrics with care.
7. Held-out test split is only scored at clip level for AST; the CNN's published test AP is segment-level.
8. ~10% of listened background clips may contain aircraft (label noise); report as a limitation.
9. Env set protocol: scored during development on fold 1 for AST, M1, M2 (no selection was made on it); final configs must be
   scored once each with the final seeds.

Overnight plan (2026-12-09): `scripts/overnight.py` queues A (M1 fixed x3 seeds, M2 x3, M1 on hex-grouped folds, M2 without hour) and B (10 more shuffle seeds, CNN seeds 1 and 2, FiLM x3, late fusion x3), run in parallel on 2 GPUs, each job recorded and pushed. `scripts/analyse.py` builds the tables.

Next: items 1 to 3, then M1/M2 5 folds x 3 seeds with env, FiLM, late fusion, PaSST, EfficientAT, `scripts/analyse.py`.

## 2026-12-03
- Leakage audit on real data: gate PASS (context ROC-AUC 0.581); env set verified; CNN reproduction running on GPU.
- Added `scripts/record.py` and `records/` so every run, decision and finding is kept for the paper.

## 2026-12-02
- Starter code: AST variants (ast, m1, m2, film, late, m1m2), fold protocol, metrics, statistics.
  `--tiny` smoke test passes for all six variants on CPU; 14 unit tests pass.
- Next (week 1, 3–9 Dec): leakage audit on real sample_meta.csv, prepare_audio, fetch_weather,
  CNN-MFCC baseline and eval_env.py, then one real AST run (fold 1, 2 epochs) to time an epoch.
- Open: confirm local vs UTC times; altitude band edges for M1; first real pretrained AST load.
