# Findings for the paper

## Data (from the leakage audit split checks, run 2026-12-02_2017_leakage_audit)

- 1,895 clips: folds 1–5 hold 279 / 222 / 328 / 300 / 350 clips (104 / 100 / 108 / 103 / 111 aircraft);
  held-out test holds 416 (99 aircraft).
- 29 recording sessions; no session appears in more than one fold or split. No duplicate filenames.
- Test dates (from 2023-05-03) all come after training dates (to 2023-05-02).
- Clip durations: background 8–10 s (median 10); aircraft 18–60 s (median 53). No clip is shorter than 5 s.
- **Aircraft identity crosses folds**: 140 of 301 aircraft (hex_id) appear in more than one fold/split,
  covering 449 aircraft clips; 60 of the 84 test aircraft also appear in training. The official split is by
  session, not by airframe. Report as a limitation; consider an airframe-grouped split as a robustness check.
- Columns `session` and `hex_id` exist in the real `sample_meta.csv` (30 columns).

- **Dataset version**: AeroSonicDB YPAD-0523 v1.1.2, Zenodo record 10215080 (data files identical to v1.1.1,
  record 8371595). Our copy verified byte-for-byte.
- Dates 2022-12-08 to 2023-05-23, local Adelaide time. Background clips only 06:00–17:59; aircraft clips
  06:00–23:59. Hour table in `runs/2026-12-02_2129_zenodo_verify/log.txt`.

## Leakage audit (no weather)

| Group | Class | Val ROC-AUC | Test ROC-AUC | Verdict |
|---|---|---|---|---|
| duration only | B | 1.000 | 1.000 | leaks label |
| all artefacts | B | 1.000 | 1.000 | leaks label |
| aircraft fields | A | 1.000 | 1.000 | leaks label |
| context (mic, location, hour, month) | C | 0.581 ± 0.145 | 0.582 | pass |
| hour alone | C | 0.628 (max fold 0.792) | 0.614 | low |

The context group's worst fold reaches 0.838, driven by `hour`; the mean passes the 0.70 gate.

## Environment test set (run 2026-12-02_2021_env_inspect)

Six 1-hour recordings at 22.05 kHz, 720 five-second segments each, labels match audio exactly.
4,320 segments; 519 marked ignore; 3,801 scored, of which 762 (20.0%) aircraft.

## CNN-MFCC baseline, published protocol

**Reproduced** (run 2026-12-02_2109_cnn_published_gpu, seed 0, 5 fold models, segment-level AP, population std):

| | Ours | Published | Difference |
|---|---|---|---|
| CV AP | 98.90 ± 0.60 | 99.14 ± 0.63 | −0.24 |
| Test AP | 98.22 ± 0.50 | 98.60 ± 0.51 | −0.38 |
| Env AP | 90.70 ± 2.35 | 91.32 ± 1.82 | −0.62 |

All three are within one published standard deviation, so the PyTorch port matches the authors' Keras
baseline. Per-fold env AP: 93.89 / 88.70 / 92.44 / 91.00 / 87.48. The ~7.5-point drop from test to env AP
(clean clips vs. continuous real-world audio) is the gap the paper targets.
Device check: fold 1 on CPU gave 99.61 / 98.52 / 93.90 vs. 99.59 / 98.64 / 93.89 on GPU.

## Leakage audit with ERA5 weather (the gating version)

ERA5 hourly via Open-Meteo, local Adelaide time, 696 rows (29 recording days x 24 h); 128/128 clip-hours covered,
no NaN. Audit:

| Group | Val ROC-AUC (worst fold) | Test ROC-AUC | Verdict |
|---|---|---|---|
| context, all 9 fields | 0.575 ± 0.136 (0.836) | 0.556 | pass |
| sensor (mic, location) | 0.503 | 0.501 | low |
| time (hour, month) | 0.580 (0.838) | 0.593 | low |
| weather (5 fields) | 0.511 (0.674) | 0.535 | low |
| hour alone | 0.628 (0.792) | 0.614 | low |
| wind_speed_10m alone | 0.574 (0.752) | 0.570 | low |

16 kHz audio: 1,895 clips written by prepare_audio.py, none shorter than 5 s, durations 8–60 s (median 10).

## hex_id overlap across folds (2026-12-03)
- Official folds are grouped by recording session, not aircraft. 301 aircraft ids; 140 appear in more than one fold (fold counts 1:161, 2:79, 3:49, 4:9, 5:3).
- Detection (aircraft vs background): acceptable, keep official folds.
- Engine-type head (M1): must ALSO be evaluated on hex_id-grouped folds, as the playbook says; official folds alone would be optimistic.

## Listening check, 50 random background clips (2026-12-08, gonzo)
Full notes: `records/listening_50_background.md`. Of 50 class-0 clips: 20 birds, 9 nothing audible, 14 unspecified noise,
2 cars, and **5 with possible aircraft** (4 "maybe", 1 clear "airplane", index 42). So roughly 10% of background clips may
contain aircraft (95% CI about 3-22%, n=50, subjective single listener). Implications: possible label noise in the
background class; false positives on these clips may be correct detections. Plan: after AST runs, check the model's
scores on the 5 flagged clips; mention as a limitation; do not relabel.

## Label-shuffle sanity check, AST fold 1 (2026-12-08, run 2026-12-08_1458_ast_shuffle_labels_check)
Training labels permuted (seed 0), 1 epoch: val AP 0.680, test-fold clip AP 0.652, ROC-AUC 0.768 (chance AUC 0.5,
positive rate 0.37). **Inconclusive, not a pass.** Likely reading: pretrained AST features already separate
aircraft, so a random head lands on an arbitrary direction in an informative space (AUC can be well above or below
0.5). No code path found that leaks (no padding, clip score = mean of window scores). OPEN: repeat with seeds 1 and 2;
if AUC does not scatter around 0.5, hunt for a leak before trusting AST numbers.

## AST audio-only, 5 folds, seed 0 (runs 2026-12-08_1534..1611_ast_s0_f1..f5, commit 3950a48)
25 epochs max, early stopping patience 5, ~26 s/epoch on T4, best epochs 1/10/1/2/3.

| Fold | val clip AP | test-fold clip AP | test-fold segment AP | held-out test clip AP |
|---|---|---|---|---|
| 1 | 1.0000 | 0.9907 | 0.9895 | 1.0000 |
| 2 | 0.9974 | 1.0000 | 0.9998 | 0.9999 |
| 3 | 1.0000 | 0.9940 | 0.9934 | 1.0000 |
| 4 | 0.9997 | 1.0000 | 0.9990 | 0.9998 |
| 5 | 0.9895 | 0.9994 | 0.9982 | 0.9996 |
| mean ± std | | 99.68 ± 0.38 | 99.60 ± 0.39 | 99.99 ± 0.02 |

Reading: clean-clip detection is saturated (CNN baseline CV 98.90, so AST is ahead by ~0.7 AP on segment AP), as the
proposal expected; the differences between models must be shown on the environmental set, which is not yet scored.
Caveats: held-out numbers here are clip-level, the CNN's published test AP is segment-level (not comparable yet);
decision thresholds picked on validation vary a lot by fold (clip threshold 0.10 to 0.84), so F1/FNR at threshold are
unstable and AP/AUC should be the headline; fold 5 validation AP is the noisiest (0.93 to 0.99 across epochs).

## M1 (aircraft fields as auxiliary targets), fold 1, seed 0, lambda 0.3 (run 2026-12-08_1625_m1_s0_f1)
Test-fold clip AP 0.9854, ROC-AUC 0.9893 (AST audio-only fold 1: 0.9907 / 0.9927). Best epoch 1, early stop at 6.
One fold, one seed: the 0.005 AP difference is inside seed noise, no conclusion. M2 failed to start because
`results/audit_gate.json` was not in the repo (fresh clone); the gate file from run 2026-12-02_2137_leakage_audit_weather
was committed to `results/` (all nine fields approved).

## Environmental test set: AST audio-only vs CNN-MFCC (seed 0, 5 folds, runs 2026-12-08_*ast_env_s0_f1..f5, commit with --score_env)
Segment-level AP on 3,801 scored 5-s segments (ignore dropped), best-epoch model of each fold.

| Fold | AST env AP | CNN env AP | Difference |
|---|---|---|---|
| 1 | 96.97 | 93.89 | +3.08 |
| 2 | 97.39 | 88.70 | +8.69 |
| 3 | 96.08 | 92.44 | +3.64 |
| 4 | 95.42 | 91.00 | +4.42 |
| 5 | 94.97 | 87.48 | +7.49 |
| mean ± std | **96.17 ± 0.91** | 90.70 ± 2.35 | **+5.46** |

AST env ROC-AUC 98.33 ± 0.47; FNR at 5% FPR 7.4 ± 2.3 %. AST wins on every fold and its fold-to-fold spread is
smaller. Hardest recording is 5_AUDIO (AP 0.84 to 0.94 across folds); recordings 1, 2 are ~0.99.
Caveats: one seed (3-seed corrected t-test still to do, RQ1 needs CIs); CNN and AST use the same fold models' splits but
different pipelines; env AP uses no threshold. Possible aircraft in "background" labels (see listening check) can only
lower AP on both models. AST clean-clip numbers (CV 99.68) hid this gap: the environmental set is where models differ.

## M2, fold 1 (2026-12-08): gates ignore the context
Gate values tanh(alpha) stayed within [-0.01, 0.01] on all four conditioned layers over 6 epochs; test-fold clip AP
0.9835 vs 0.9907 (AST), 0.9854 (M1). Healthy training; the model chose not to use the nine context fields. Per the
playbook this is reportable, not a bug. Needs 5 folds x 3 seeds and the env set before any claim.

## Environmental set, fold 1, seed 0: AST vs M1 vs M2 (2026-12-09, runs *_env_s0_f1)
| Variant | env AP | env ROC-AUC | test-fold clip AP |
|---|---|---|---|
| AST | 96.97 | 98.93 | 99.07 |
| M1 (lambda 0.3) | 97.52 | 99.07 | 98.54 |
| M2 (all 9 fields, layers 9-12) | 97.18 | 98.93 | 98.75 |

Differences are at most 0.55 AP, one fold, one seed: no conclusion (RQ3/RQ4 need 5 folds x 3 seeds and the corrected t-test).
Reproducibility note: the same M2 fold-1 seed-0 config run twice gave different trajectories (first run best epoch 0,
test-fold clip AP 0.9835; second run best epoch 3, 0.9875), while plain AST reproduced exactly. fp16/GPU nondeterminism
in the conditioning path, so seed-level noise is about 0.4 AP on test-fold clip AP and must be covered by the 3 seeds.

## CNN-MFCC under the MetaAST protocol (same folds and early stopping as AST), seed 0 (runs 2026-12-09_*cnn_metaast_s0_f1..f5)
Env AP per fold 82.70 / 86.35 / 92.10 / 89.78 / 88.45: **87.88 ± 3.19** (published-protocol CNN: 90.70 ± 2.35). CV clip AP 96.81 ± 3.03,
CV window AP 98.79 ± 0.81, held-out test clip AP 99.18, window AP 99.06. AST minus CNN env AP per fold: +14.27, +11.04, +3.98, +5.64,
+6.52, mean **+8.29**, all positive. Best epochs 1, 1, 48, 2, 7 (the CNN's validation clip AP saturates early, so early stopping
picks very early epochs on most folds).

## Bug: M1 engine-type target ignored turbofan clips (found 2026-12-09, fixed)
Value counts on aircraft clips: engtype turbofan 470, turboprop 114, piston 37, turboshaft 4; engnum 2:583, 1:39, 4:3;
altitude mean 3155, min -225, max 5675 (units not stated, likely feet; quartile bands unaffected). The AuxTargets code matched
"jet" as a substring, which misses "turbofan", so 75% of aircraft clips had no engine-type target. Fixed with an alias list.
Earlier M1 fold-1 results are void for RQ3 (the engine head trained on turboprop vs piston only). Rerun after the fix.

## Zero-GPU analyses from saved predictions (2026-12-09, scripts/analyse.py, results/tables.md)
- **Per recording (env set):** AST AP 99.3 / 99.7 / 96.2 / 98.1 / **87.9** / 96.0 on recordings 1-6 (mean over 15 models);
  CNN (seed 0) 91.0 / 96.7 / 93.9 / 92.6 / **76.2** / 91.9. Recording 5 is hardest for both; AST's gain is largest there (+11.7)
  and on recording 1 (+8.4). Error analysis should start with recording 5.
- **Listening-flagged background clips:** AST mean clip scores 0.002-0.065, i.e. the model calls none of them aircraft; their
  percentile among background clips is 31-93 (the "clear airplane" clip at 88). Weak support at most for label noise; the model
  does not "hear" these as aircraft at its operating range.
- **Early stopping:** 47% of AST best epochs are <= 2 (CNN 60%), confirming the saturated validation fold (review flaw 4).

## Pretraining-only baselines (run 2026-12-09_1123_zeroshot_probe, scripts/zeroshot.py, commit f40e31f)
No fine-tuning. Input = the checkpoint's own 1024-frame front-end (5-s window padded), unlike fine-tuned AST (512 frames).

| Model | Env AP | Test-fold clip AP | Held-out clip AP |
|---|---|---|---|
| Zero-shot AudioSet head (max of 6 aircraft classes, fixed in advance) | 71.05 (ROC-AUC 85.98) | 93.52 ± 9.89 | 98.15 |
| Frozen AST + logistic regression (per fold, C on validation) | **94.37 ± 0.97** | 99.32 ± 0.80 | |
| Fine-tuned AST (5 folds x 3 seeds) | 95.63 ± 1.14 | 99.62 ± 0.50 | 99.97 |
| CNN-MFCC, MetaAST protocol (seed 0) | 87.88 ± 3.19 | 96.81 ± 3.03 | 99.18 |

Probe env AP per fold 95.44 / 94.97 / 94.36 / 92.87 / 94.22; fine-tuned AST seed 0 is higher on every fold
(+1.53, +2.42, +1.72, +2.55, +0.75).

Reading: (1) the AudioSet aircraft labels alone are a poor detector in this soundscape (71 env AP, far below the CNN), so
the result is not "AudioSet already knew aircraft". (2) Frozen AST features with a linear classifier already give 94.4, so
**most of AST's gain over the CNN (about 6.5 of 7.8 AP) comes from the pretrained representation; fine-tuning adds about
1.3 AP**. (3) This explains the label-shuffle result: the frozen features separate aircraft linearly, so a randomly trained
head lands on an informative direction. Caveat: probe and fine-tuned models use different input lengths (1024 vs 512 frames).

## Threshold transfer, crop-level label noise, env error list (2026-12-09, analyse.py; results/tables.md)
- **Validation cutoffs do not transfer for the CNN.** At its validation-chosen segment threshold the CNN raises false alarms on
  48% of background segments of the env set (miss rate 6.3%); AST at its own validation thresholds: 9.3% false alarms,
  6.8% misses (15 runs). At a plain 0.5: AST 2.3% / 12.5%, CNN 30.5% / 6.3%. AST's validation thresholds vary widely
  (0.003 to 0.61) because the validation fold is saturated. Paper: report AP plus the FNR at 5% FPR, and this table to show
  the operational cost of choosing thresholds on clean clips.
- **Weak labels inside aircraft clips.** Of 51,327 aircraft-clip windows (test fold + held-out, AST, all runs), 8.7% score
  below 0.5: 15.0% in the first third of a clip, 2.2% in the middle, 8.4% in the last third. The aircraft is often not yet
  (or no longer) audible at the clip edges, so random 5-s training crops from the edges carry noisy positive labels.
  Only 2.7% of aircraft clips have half or more low windows. Possible improvement (not planned): crop from the clip centre.
- **Most-wrong env segments** (mean over the 15 AST models): `results/env_errors_ast.csv`. 10 of the 15 worst false alarms
  are in recording 5 (score up to 0.95); the worst misses are in recordings 3, 4 and 6 (scores < 0.02). These are the
  segments to listen to.

## RQ1 settled: AST vs CNN, 3 seeds x 5 folds each (2026-12-09 evening, queue A; results/tables.md)
CNN-MFCC (MetaAST protocol) 3 seeds: env AP 87.85 ± 2.90, test-fold clip AP 97.53 ± 2.12 (n=15).
AST minus CNN, env AP: **+7.78 AP, AST better in 15 of 15 fold x seed pairs, corrected repeated-CV t = 3.89, p = 0.0016
(Holm 0.0049)**. Test-fold clip AP: +2.08, 14/15, p = 0.18 (clean clips are saturated, as expected). Block bootstrap
(seed 0, fold-model average): +4.02 [+2.30, +6.16]. RQ1 success threshold met (env AP > 91.3 and the bootstrap CI excludes 0).

## Label-shuffle check closed (13 seeds)
ROC-AUC with permuted training labels: 0.768, 0.626, 0.795, 0.810, 0.648, 0.609, 0.476, 0.753, 0.864, 0.916, 0.079, 0.551,
0.376. Scores fall on both sides of 0.5 (10/13 above, sign test p = 0.09), with large distance from 0.5 in both directions
(0.08 to 0.92). This is the expected pattern when a random head sits on frozen features that already separate the classes
linearly (linear probe env AP 94.4), not a leak. Verdict: pass with explanation; report the table.

## Data efficiency, first results (seed 0)
With 10% of the training clips: AST env AP 91.81 ± 1.52, CNN 82.36 ± 7.44 (AST +9.45). AST trained on 10% of the data beats
the CNN trained on all of it (87.85). 25% and 50% still running.

## RQ3 (M1, aircraft fields as auxiliary targets), 5 folds x 3 seeds, engine-type fix applied (queue A, 2026-12-09)
Env AP 95.76 ± 0.91 vs AST 95.63 ± 1.14: **+0.13 AP, M1 better in 6 of 15 pairs, corrected t-test p = 0.88**. Test-fold clip
AP 99.59 vs 99.62. **RQ3 negative**: auxiliary aircraft-metadata supervision does not improve audio-only detection (threshold
was +1.0 AP and p < 0.05). Engine-type head (test fold, official folds, 15 runs): macro-F1 0.577 ± 0.113, accuracy 0.820
(classes jet ~75%, turboprop, piston; always-"jet" gives macro-F1 about 0.29).

## Engine type on airframe-grouped folds (m1hex, seed 0)
Macro-F1 0.569 ± 0.160 (per fold 0.68 / 0.70 / 0.58 / 0.59 / 0.30), accuracy 0.833: about the same as on official folds
(0.577), so the aircraft overlap across official folds does not inflate the engine-type result.
**Detection on hex folds is not valid and must not be reported as such**: hex fold 1 test-fold clip AP 0.63 (others 0.98-1.00)
while its env AP is 0.96. In the hex scheme aircraft clips move between folds but background clips keep their official folds,
so training sees aircraft clips from the same recording sessions as the test-fold background clips. A model can then link
session acoustics to the label. This supports session-grouped folds for detection (official scheme) and is worth one
sentence in the paper as evidence of a session shortcut.

## Data efficiency, complete (seed 0, env AP)
| Training clips | AST | CNN |
|---|---|---|
| 10% | 91.81 ± 1.52 | 82.36 ± 7.44 |
| 25% | 95.49 ± 1.43 | 89.74 ± 3.70 |
| 50% | 95.62 ± 0.88 | 85.46 ± 5.55 |
| 100% | 95.63 ± 1.14 (3 seeds) | 87.85 ± 2.90 (3 seeds) |
AST saturates at 25% of the data; the CNN is noisy (one seed) and never reaches AST's 10% score.

## Frozen probe with the fine-tuned models' 512-frame input (run zeroshot_probe_512, 2026-12-09 night)
Linear probe env AP **94.96 ± 0.54** (per fold 95.69 / 94.38 / 94.81 / 94.60 / 95.34), test-fold clip AP 99.51; zero-shot
72.23. With matched input, fine-tuned AST (95.63 ± 1.14, 3 seeds) is only **+0.67 AP** above frozen features (seed 0
per fold: +1.28, +3.01, +1.27, +0.82, -0.37). Conclusion stands and is sharper: almost all of AST's gain over the CNN
(+7.8) comes from the pretrained representation; fine-tuning adds well under 1 AP on the real-world set.

## RQ4, M2 (gated field-token cross-attention), 5 folds x 3 seeds (2026-12-10 night)
Env AP 96.02 ± 1.19 vs AST 95.63: +0.39, 10/15 pairs, corrected t-test p = 0.66. Test-fold clip AP 99.63 vs 99.62: +0.01,
6/15, p = 0.95. **Context present vs forced missing (test-fold clip AP, mean of 15 runs): 0.9963 / 0.9963 / 0.9963 at 0 / 50 /
100 % missing**, and every learned gate stays within |tanh(alpha)| <= 0.012 (median 0.006). M2 ignores the nine context fields
completely; the small env difference cannot come from context (the env set has none) and is seed noise. **RQ4 negative for
M2.** FiLM (2 seeds so far): env 95.66, same as AST. Late fusion and M2-without-hour still running.

## RQ4 complete: context conditioning, 5 folds x 3 seeds each (overnight 2026-12-10)
| Variant | Env AP | vs AST (pairs won, p) | Test-fold clip AP | Clip AP with 0 / 50 / 100 % context missing |
|---|---|---|---|---|
| AST (audio only) | 95.63 ± 1.14 | | 99.62 | |
| M2 gated cross-attention | 96.02 ± 1.19 | +0.39 (10/15, p = 0.66) | 99.63 | 99.63 / 99.63 / 99.63 |
| FiLM | 95.92 ± 0.85 | +0.29 (11/15, p = 0.74) | 99.66 | 99.66 / 99.70 / 99.70 |
| Late fusion | 95.74 ± 1.01 | +0.11 (8/15, p = 0.84) | 99.61 | 99.61 / 99.61 / 99.61 |
| M2 without hour (seed 0) | 96.54 ± 0.47 | +0.38 (3/5, p = 0.50) | 99.69 | 99.69 / 99.68 / 99.69 |
No mechanism beats audio-only AST, none differs from another, and removing the context does not change any of them. The models
learn to ignore the nine label-independent fields; dropping `hour` (the field with a collection-design leak risk) changes
nothing. **RQ4 negative; the mechanism comparison (M2 vs FiLM vs late) is a three-way tie.** With M1 also negative (RQ3), the
paper's metadata message is: the metadata that predicts the label cannot be used, and the metadata that can be used carries
no signal the audio model lacks.

## Checkpoint reruns = reproducibility check under deterministic kernels (2026-12-10, Kaggle commit `metaast-checkpoints` v1)
The 20 seed-0 runs were retrained with `--save_ckpt` (runs `*_ckpt_env_s0_f1..f5`; `analyse.py` skips them) and compared
with the recorded seed-0 runs of the same config.
| Variant | Env AP recorded -> rerun (seed 0, 5 folds) | Largest single-fold env change | Test-fold clip AP recorded -> rerun |
|---|---|---|---|
| M1 (fixed) | 95.71 -> 95.71 | 0.00 | 99.65 -> 99.65 |
| M2 | 96.23 -> 96.70 | 2.52 (fold 4) | 99.60 -> 99.64 |
| FiLM | 95.55 -> 95.09 | 2.86 (fold 5) | 99.63 -> 99.59 |
| Late fusion | 96.31 -> 96.08 | 1.12 (fold 5) | 99.62 -> 99.61 |
No run is bit-exact: epoch-0 training loss already differs by ~1e-5 even with `use_deterministic_algorithms(True,
warn_only=True)`, so some op has no deterministic CUDA kernel (warn_only lets it through). M1 drifts too little to move the
best epoch; for the conditioned models the drift sometimes flips the early-stopping epoch (FiLM f5 best epoch 3 -> 0, M2 f4
8 -> 15) and the env AP of that fold moves by 1-3 points. Over the 15 M2/FiLM/late folds the rerun-minus-recorded env AP
difference has SD 1.05 points (mean |d| 0.54); 9 of 15 folds change by < 0.05.
**Consequences:** (1) run-to-run noise alone is larger than every RQ4 effect (+0.11 to +0.39), which supports the negative
RQ4 conclusion; (2) the paper reports the recorded 3-seed runs for all tables and says reruns are reproducible to about
±1 AP per fold, not bit-exact; (3) the released seed-0 checkpoints are the rerun models, so their own scores (the
`*_ckpt` JSONs) are the ones quoted next to the weights. Weights: 20 fp16 `.pt` files, ~172 MB each, in the
`metaast-checkpoints` Kaggle notebook output (sha256 in each run's manifest.csv).

### Third run of the same 20 configs (checkpoint v2, 2026-12-10 afternoon; these are the released weights)
v1's `.pt` files were lost to Kaggle's 500-output-file limit (HANDOFF), so the 20 jobs ran again with `overnight.py --force`
(runs `2026-12-10_09xx/10xx_*_ckpt_*`). Env AP seed-0 mean, recorded / v1 / v2: M1 95.71 / 95.71 / 95.99, M2 96.23 / 96.70 /
96.43, FiLM 95.55 / 95.09 / 95.06, late 96.31 / 96.08 / 96.21. Over 3 runs of each of the 20 fold configs the env AP SD is
mean 0.26, median 0.02 points; 12/20 folds agree within 0.1. All large changes come with a different early-stopping epoch
(e.g. M2 f4 best epoch 8 / 15 / 8 -> 93.81 / 96.33 / 94.80; M1 f5 1 / 1 / 2 -> 95.45 / 95.45 / 96.86), so the noise source is
tiny numeric drift amplified by best-epoch selection on a saturated validation fold, not training instability. Conclusions
above unchanged. **The released checkpoints are the v2 runs; quote their own `*_ckpt` JSON scores next to the weights.**

## Correction of the correction: label-shuffle check (2026-12-12)
The 2026-12-11 entry that withdrew the original explanation was wrong and is replaced by this one. It assumed early
stopping on true validation labels leaks label information into the shuffled runs. All 13 shuffle runs used `--epochs 1`
(JSONs: `args.epochs = 1`, `best_epoch = 0`, one history entry), so there is no choice between epochs and no selection
bias. The original reading stands: a head trained one epoch on permuted labels sits in an arbitrary direction of a feature
space that strongly separates aircraft from background, so its test AUC lands far from 0.5 on either side (0.08 to 0.92),
and the 279 test clips come from few sessions, which widens the spread further. Still worth doing when GPU time is free,
because it is cheap: a permutation test on cached frozen embeddings (100+ permutations, CPU) with a permutation p-value.
The literature review's point about early stopping on a saturated validation fold remains valid for the real runs
(47 % of best epochs <= 2), just not for the shuffle runs.

## Label-free threshold adaptation per recording (new contribution 1, 2026-12-11; scripts/deploy_threshold.py)
Each of the 6 environmental recordings is one deployment site; methods see only that site's unlabeled scores. Mean over
15 runs (5 folds x 3 seeds) x 6 sites; FA/h = false alarms per hour of audio (results/deploy_threshold.md).
| Model | Method | FPR % | FNR % | F1 % | FA/h |
|---|---|---|---|---|---|
| AST | validation threshold | 8.9 | 6.2 | 82.7 | 53 |
| AST | prior-shift EM (Saerens 2002) | 1.7 | 13.3 | 89.4 | 10 |
| AST | oracle best-F1 (uses labels) | 1.3 | 9.7 | 92.4 | 7 |
| CNN | validation threshold | 44.8 | 5.6 | 58.4 | 259 |
| CNN | prior-shift EM | 88.3 | 0.7 | 38.9 | 507 |
| CNN | 2-component GMM on site logits | 6.6 | 15.5 | 80.9 | 39 |
| CNN | oracle best-F1 | 2.5 | 16.2 | 86.2 | 14 |
(0.5, Otsu and GMM rows for both models in results/deploy_threshold.md.)
**Key result:** the pretrained model stays calibrated enough under the domain shift for label-free adaptation, the CNN does
not. AST's unlabeled scores estimate each site's aircraft share within 2.8-3.2 points (classify-and-count / mean score / EM),
e.g. recording 2: true 13.6 %, EM 13.2 %; the CNN's estimates are off by 24-70 points (EM says 82-96 % aircraft). So EM
(which assumes only a prior shift) cuts AST false alarms 5x (53 -> 10 per hour) and closes most of the F1 gap to the oracle,
while for the CNN it makes things worse; the CNN needs a shape-based site threshold (GMM), which brings it from 259 to 39
FA/h but still well behind AST. Interpretation: the CNN's shift is a covariate shift (all background scores rise), AST's
is close to a pure prior shift. Paper angle: label-free deployment calibration + label-free activity estimation
(how much of the hour an aircraft is audible) works for the pretrained model only.

## Temporal smoothing per site, label-free (stage 2, 2026-12-11; scripts/deploy_threshold.py, results/deploy_threshold.md)
AST env AP 95.63 -> 96.99 with a 2-state HMM over each recording's windows (emissions = model likelihood ratios, site prior
from EM, assumed mean aircraft event 30 s); 97.12 with 60 s, 96.78 with 15 s (robust to the assumed length). F1 89.4 -> 91.7,
FNR 13.3 -> 9.8 %, 9.7 false alarms/h. A 5-window median filter gives 96.95 AP and 5.2 FA/h. CNN: median filter raises AP
87.85 -> 90.77, but the HMM lowers it (83-86), because the HMM trusts the CNN's miscalibrated likelihood ratios. Same
pattern as stage 1: label-free machinery built on model probabilities works only for the calibrated pretrained model.
Stage 3 (self-training on each site's unlabeled half, scored on the other half) is implemented as `train.py --selftrain`
(queues ST1/ST2 in overnight.py).

## Robust statistics (review fixes, 2026-12-11; results/tables.md "Robust statistics")
- **RQ1 survives the stricter test.** The 15 fold x seed pairs share only 5 splits, so the corrected t-test was also run on
  the 5 seed-averaged fold differences (df 4): AST vs CNN env AP +7.78, p = 0.016 (15-pair p = 0.0016), 90 % corrected CI
  [+3.63, +11.93]. Block bootstrap now keeps blocks inside recordings: +4.02, 95 % CI [+2.32, +6.13]; block-length sweep
  30 s / 1 / 2 / 5 min gives [+2.49, +5.87] / [+2.29, +6.09] / [+2.17, +6.44] / [+2.24, +6.66], so the CI does not depend on
  the block choice.
- **Null results as bounds (5-fold 90 % corrected CIs, env AP vs AST):** M1 [-1.35, +1.61], M2 [-0.37, +1.15], FiLM
  [-1.19, +1.76], late [-1.00, +1.22], M2 no-hour [-0.69, +1.44]. None is formally equivalent at +-1 AP point (TOST), all
  are inside +-2: the paper says "we can rule out gains larger than about 1.8 AP points", not "no effect".

## Audibility by ADS-B metadata (contribution 2, run 2026-12-11_1051_audibility; out-of-fold, 526 CV aircraft clips)
Window miss rate (share of an aircraft clip's 5-s windows scored < 0.5), AST vs CNN:
- **Altitude quartiles** (<=3100 / 3100-3275 / 3275-3500 / >3500 ft): AST 10.3 / 11.0 / 12.4 / 14.4 %, CNN 9.1 / 12.1 / 16.8 /
  **30.3 %**. The CNN's misses triple with altitude, AST's rise by about 40 % relative: pretraining's advantage is in faint,
  distant aircraft. (The logistic slope on whole-clip misses is uninformative: too few clips are missed outright.)
- **Size / engine:** light (<5.7 t) aircraft clip miss AST 6.1 % vs CNN 13.6 %; piston engines (n = 29) AST 13.8 % vs CNN
  31.0 % (window miss 52 % for both: piston aircraft are audible for only half of their clip); turbofans 0 % clip misses for
  both. Single-engine aircraft are the hardest group for both models.
- Caveats: piston n = 29, turboshaft n = 4, 4-engine n = 3; altitude and type are correlated (light aircraft fly lower on
  this approach path), so the groups are descriptive, not causal.
**Paper use:** the same ADS-B fields that added nothing as model inputs (RQ3/RQ4) explain where the pretrained model wins:
quiet (light, piston) and distant (high) aircraft. This also matches the crop-noise finding (weak labels for faint clips).

## Stage 3: label-free self-training per site (runs 2026-12-11_*_ast_st_env_s0_f1..5, AST seed 0)
Protocol: each recording split at its median time; adapt on one half of all six recordings with HMM pseudo-labels (conf
0.9, 2 rounds x 2 epochs, mixed 1:1 with labelled source batches), score the other half; then swap. Every env window is
scored by a model that never saw it. Pseudo-labels cover ~1,850 of ~1,900 windows per half with 95-99 % accuracy.
| Fold (seed 0) | env AP source -> self-trained | + HMM: source -> self-trained |
|---|---|---|
| 1 | 96.97 -> 97.92 | 98.50 -> 98.66 |
| 2 | 97.36 -> 97.47 | 98.36 -> 98.30 |
| 3 | 96.08 -> 95.50 | 98.07 -> 97.37 |
| 4 | 95.42 -> 96.18 | 97.39 -> 97.40 |
| 5 | 94.97 -> 97.48 | 95.93 -> 98.67 |
| mean | **96.16 -> 96.91 (+0.75, 4/5)** | **97.65 -> 98.08 (+0.43, 3/5)** |
With HMM decisions: F1 91.5 -> 91.3, miss rate 8.5 -> 6.4 %, false alarms 4.7 -> 5.8 per hour (per-half HMM; mean of folds).
**Reading:** self-training helps most where the source model was weakest (fold 5 +2.5 AP raw, +2.7 with HMM) and hurts one
fold slightly (fold 3, -0.6 raw). Most of the label-free gain is already given by stage 2; stage 3 adds a smaller,
fold-dependent gain. The whole label-free pipeline takes AST seed 0 from 96.16 to 98.08 env AP (+1.9). One seed only:
seeds 1-2 and the CNN control (does self-training on miscalibrated pseudo-labels hurt?) are needed before claiming it.

## Last GPU batch (2026-12-12/13, queues P1 + P2, 80 jobs, all exit 0; results/tables.md, results/selftrain.md)
**Stage 3 self-training, 3 seeds x 5 folds (AST) vs CNN control (scripts/selftrain_table.py).** Env AP, source -> self-trained,
mean over 15 runs; every window scored by a model that never saw it; p = corrected repeated-CV t-test on fold x seed pairs.
| Model | Decision | Source | Self-trained | Diff | Wins | p | 90 % CI |
|---|---|---|---|---|---|---|---|
| AST | raw score | 95.64 | 97.03 | +1.38 | 14/15 | 0.078 | [+0.10, +2.67] |
| AST | + HMM | 96.99 | 98.02 | +1.03 | 13/15 | 0.19 | [-0.29, +2.35] |
| CNN-MFCC | raw score | 88.33 | 89.25 | +0.92 | 8/15 | 0.56 | [-1.80, +3.64] |
| CNN-MFCC | + HMM | 86.11 | 87.56 | +1.45 | 9/15 | 0.50 | [-2.24, +5.14] |
Per seed (AST raw): 96.16 -> 96.91, 95.44 -> 97.16, 95.33 -> 97.02, so the seed-0 result replicates. **Reading:** the sign is
consistent for AST (14/15) but the corrected test is only borderline (p = 0.078, the 90 % CI excludes 0, the HMM variant does
not), so the paper should say "improves in 14 of 15 runs, +1.4 AP, borderline under the conservative corrected test", not
"significant". The CNN control gains are small, noisy and not reliable (8/15 wins; seed 2 gets worse, 89.16 -> 88.78), and the
CNN + HMM start is lower than raw (86.1 vs 88.3), the same miscalibration story as stages 1-2. Note: HMM numbers here run the
HMM over the whole recording on the cross-half scores, so seed 0 reads 97.46 -> 97.94 vs 97.65 -> 98.08 in the earlier
per-half-HMM table; both are label-free.
**M2 positive control (synthetic field matching the label on 90 % of clips, 5 folds, seed 0): inconclusive.** Gates tanh(alpha)
stayed below 0.01 (|gate| <= 0.0093), forcing the field missing changes test-fold clip AP by 0.0 to 0.45 points, and AP is
99.86 vs 99.62 for AST (+0.18, p = 0.37, 3/5 folds). AST is at the clip-AP ceiling without any context, so the gate has nothing
to gain; the control cannot tell "gates stay closed because the real fields are useless" from "gates cannot open". Report it as a
limitation, and as the reason the context nulls are bounds (RQ4 CIs) rather than proof.
**M1+M2 (seed 0, final config, env AP 95.07 vs AST 96.17 for seed 0 folds):** -1.09 AP vs AST, 1/5 folds, p = 0.65: no gain.
**M1 lambda sweep (test-fold clip AP, development runs):** 0.1 -> 99.64, 0.3 (15 runs) -> 99.59, 1.0 -> 99.49 vs AST 99.62;
differences from AST -0.04 and -0.19, p > 0.55. No lambda helps; 0.3 stays (decision by validation AP as pre-set).
**M2 ablations (seed 0, test-fold clip AP, difference from AST):** layers all -0.17, layers 0-3 -0.11, layers 4-7 -0.13,
all-token -0.06, sensor only -0.10, time only -0.02, weather only -0.35; all p > 0.23 (Holm 1.0). No configuration of M2
changes anything, so the null result does not depend on the layer choice, the token choice or the field group.

## Frozen EfficientAT and PaSST probes (runs 2026-12-13_0709_zeroshot_probe_efficientat, _0716_zeroshot_probe_passt; DECISIONS 21)
Same protocol as the AST probe (frozen embedding + per-fold logistic regression, C on validation; zero-shot = max of the six
AudioSet aircraft classes), 16 kHz windows resampled to 32 kHz, 5-s windows, scored on the 5 test folds, held-out split and env set.
| Model (frozen) | Zero-shot env AP | Probe test-fold clip AP | Probe held-out clip AP | Probe env AP (5 folds) |
|---|---|---|---|---|
| EfficientAT mn10_as (about 5 M parameters) | 67.81 | 98.56 ± 2.11 | 99.91 | 94.62 ± 0.92 |
| PaSST | 76.20 | 98.59 ± 2.74 | 99.98 | **95.51 ± 0.54** |
| AST (earlier probe, 1024 frames) | 71.05 | 99.32 ± 0.80 | | 94.37 ± 0.97 |
| Fine-tuned AST (5 x 3) | | 99.62 ± 0.50 | 99.97 | 95.63 ± 1.14 |
| CNN-MFCC, MetaAST protocol (5 x 3) | | 97.53 ± 2.12 | | 87.85 ± 2.90 |
Per-fold env AP: EfficientAT 95.55 / 95.29 / 94.97 / 93.59 / 93.70, PaSST 96.11 / 95.96 / 95.48 / 94.81 / 95.19.
**Reading:** three different pretrained architectures (a 5 M-parameter CNN, and two transformers) all land at 94.4 to 95.5 env AP
with only a linear classifier on frozen features, about 7 to 8 points above the CNN trained from scratch and within about 1 point of
the fine-tuned AST (PaSST frozen equals it, 95.51 vs 95.63). So RQ1 is a pretraining effect, not an AST-specific one; the transformer is
not what matters. Caveats: frozen probes only (one probe fit per fold, no seeds), the playbook's fine-tuned PaSST / EfficientAT runs were
not done, and the zero-shot AudioSet heads are poor in this soundscape for all three (68 to 76 env AP).

## Gap-audit fixes on cached scores (2026-12-13; DECISIONS 23; results/deploy_threshold.md, calibration.md, selftrain.md)
- **Training prior 0.33 -> 0.5 (bug fix).** AST conclusions hold and improve slightly: EM threshold FPR 1.7 -> 0.9 %, FNR
  13.3 -> 16.0 %, F1 89.4 -> 89.1, false alarms 10 -> 5 per hour; EM share error on recording 5 falls (18.8 -> 14.9 % vs true
  14.1 %). Stage-2 HMM (30 s) env AP 96.99 -> 97.13. CNN EM still fails (FPR 59.5 %, share estimates 35-88 % vs true 14-27 %),
  so the CNN failure was not caused by the wrong prior.
- **Calibration under deployment.** AST raw scores are well calibrated on the env set (ECE 2.6 ± 1.5 %, Brier 3.5); the CNN's are
  not (ECE 33.7 ± 8.2 %, Brier 19.6). Platt scaling on labelled source windows calibrates both in-domain (ECE 0.8 / 2.0 %) but
  does **not** fix the CNN on the env set (ECE 38.1 %) and slightly hurts AST there (12.9 %). Reading: the CNN's problem is
  covariate shift (its scores move under new soundscapes), which source recalibration cannot repair; AST's scores stay
  calibrated under the shift. Claim to make: "pretrained AST stays calibrated under deployment shift", not "calibration
  (fixable on source) explains the CNN failure". Platt does help the CNN partly (EM share error 47 -> 32 points; HMM no longer
  hurts: 79.8 -> 88.0 AP).
- **Label-shift baselines (AST, mean abs. share error in points over 90 run x site pairs):** EM 3.4, BBSE 3.9, Platt+EM 4.9,
  classify-and-count 2.8. With a calibrated model all simple estimators work; EM gives the fewest false alarms (5/h vs 8-24/h).
  Stage 1 is a practical recipe, not a new estimator.
- **Stage 3, stricter test:** seed-averaged folds (df 4) +1.38 AP, 5/5 folds, p = 0.119, 90 % CI [-0.11, +2.88]; + HMM (prior 0.5)
  97.13 -> 98.03, 14/15, p = 0.146. **Causal direction** (adapt on first half, score second): +0.92, 13/15 runs; reverse +1.89.
  **Per recording:** largest gain on recording 5, the only one with off-site audio (87.80 -> 91.69, 13/15 runs); recording 3
  +1.81 (15/15); recordings 1-2 at the ceiling (~99.3-99.8, changes within ±0.2). CNN control: no consistent gain on any recording.
- **Learning curves (queue F, ast_curves, AST seed 0, 15 fixed epochs):** training loss -> 0.00-0.02 and training accuracy ->
  99.6-100 % by epoch 12; validation accuracy flat at 95-99.7 % after epochs 1-3; validation loss stops improving early and
  fluctuates (fold 5: 1.0-2.1), i.e. overconfidence after fitting. Best val-AP epochs 1, 7, 1, 2, 9.

## Stage 3 rerun with prior 0.5 (2026-12-15; queue G, 15 runs; results/selftrain.md)
AST self-training rerun with `--st_prior 0.5` matching the class-balanced training loss (5 folds x 3 seeds, ~7.2 GPU-h on T4).
Environmental AP (%), every window scored by a model that never saw it; corrected repeated-CV t-test and 90 % corrected CI.

| Model | Decision | Source AP | Self-trained AP | Mean diff | Wins | p | 90 % CI |
|---|---|---|---|---|---|---|---|
| AST (prior 0.5) | raw score | 95.66 | 96.54 | +0.88 | 13/15 | 0.2853 | [-0.52, +2.28] |
| AST (prior 0.5) | + HMM | 97.14 | 97.60 | +0.46 | 10/15 | 0.5313 | [-0.80, +1.71] |
| AST (prior 0.5) | raw, seed-averaged folds (df 4) | 95.66 | 96.54 | +0.88 | 4/5 | 0.3373 | [-0.85, +2.61] |
| AST (prior 0.5) | + HMM, seed-averaged folds (df 4) | 97.14 | 97.60 | +0.46 | 3/5 | 0.5191 | [-0.92, +1.84] |
| AST (old prior 0.33, sensitivity) | raw score | 95.64 | 97.03 | +1.38 | 14/15 | 0.0780 | [+0.10, +2.67] |
| AST (old prior 0.33, sensitivity) | + HMM | 97.13 | 98.03 | +0.90 | 14/15 | 0.1456 | [-0.13, +1.92] |

Per recording (AST prior 0.5, raw): rec 1 -0.29 (8/15), rec 2 +0.07 (10/15), rec 3 +1.53 (12/15), rec 4 +0.06 (9/15),
rec 5 (only off-site audio) +1.71 (87.86 -> 89.57, 10/15), rec 6 +0.29 (11/15). Causal direction (A->B): +0.94 (14/15);
reverse (B->A): +1.47 (14/15).

**Verdict:** With the class-balanced pseudo-label prior (0.5), stage-3 self-training gives a small gain that is not
statistically significant (+0.88 AP raw, p = 0.285; +0.46 after the HMM, p = 0.531), largest on the one off-site recording.
