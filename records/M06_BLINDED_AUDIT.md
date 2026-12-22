# Milestone M06 — 100-Clip Blinded Listening Audit & Analytical Sensitivity Bounds

## 1. Horvitz–Thompson Group Error Estimates
| Group | N_group | n_sample | Raw Discrepancies | Weighted Error (Strict) | 95% CI | High+Med Only |
|---|---:|---:|---:|---:|---:|---:|
| `mic1_y0` | 4078 | 35 | 6 | 0.31% | [0.16%, 0.46%] | 0.26% |
| `mic2_y0` | 1062 | 35 | 9 | 13.86% | [0.00%, 29.34%] | 7.35% |
| `mic1_y1` | 1954 | 15 | 6 | 1.04% | [0.66%, 1.41%] | 1.04% |
| `mic2_y1` | 479 | 15 | 0 | 0.00% | [0.00%, 0.00%] | 0.00% |

## 2. Per-Stratum Breakdown
| Stratum | N_h | n_h | Weight | Discrepancies | High+Med | Stratum Rate |
|---|---:|---:|---:|---:|---:|---:|
| `mic1_y0_bg_high_ge05` | 38 | 18 | 2.11 | 6 | 5 | 33.3% |
| `mic1_y0_bg_low_lt01` | 3470 | 7 | 495.71 | 0 | 0 | 0.0% |
| `mic1_y0_bg_mid_01_05` | 570 | 10 | 57.00 | 0 | 0 | 0.0% |
| `mic1_y1_ac_high_ge09` | 1422 | 3 | 474.00 | 0 | 0 | 0.0% |
| `mic1_y1_ac_low_lt05` | 27 | 8 | 3.38 | 6 | 6 | 75.0% |
| `mic1_y1_ac_mid_05_09` | 505 | 4 | 126.25 | 0 | 0 | 0.0% |
| `mic2_y0_bg_high_ge05` | 53 | 18 | 2.94 | 7 | 5 | 38.9% |
| `mic2_y0_bg_low_lt01` | 376 | 7 | 53.71 | 0 | 0 | 0.0% |
| `mic2_y0_bg_mid_01_05` | 633 | 10 | 63.30 | 2 | 1 | 20.0% |
| `mic2_y1_ac_high_ge09` | 433 | 6 | 72.17 | 0 | 0 | 0.0% |
| `mic2_y1_ac_mid_05_09` | 46 | 9 | 5.11 | 0 | 0 | 0.0% |

## 3. Analytical Label-Flip Sensitivity Bounds on `q1_3b_temp_scale_ast` (5-Fit Ensemble)
| Scenario | Mic 1 ECE15 | Mic 2 ECE15 | Mic 1 Brier | Mic 2 Brier | Mic 2 FPR@0.5 | Std. Brier Gap (32%) |
|---|---:|---:|---:|---:|---:|---:|
| `nominal` | 4.44% | 12.95% | 0.0134 | 0.0411 | 4.99% | 0.0273 |
| `stratum_expected_brier` | -- | -- | 0.0118 | 0.0835 | -- | (raw gap 0.0717) |
| `best_case_ht_point` | 4.86% | 13.57% | 0.0110 | 0.0432 | 0.00% | 0.0285 |
| `best_case_ci95_upper` | 4.83% | 18.51% | 0.0107 | 0.0907 | 0.00% | 0.0512 |
| `worst_case_ci95_upper` | 5.12% | 30.50% | 0.0212 | 0.2202 | 7.07% | 0.1460 |
| `stratum_best_case` | 4.86% | 11.02% | 0.0110 | 0.0526 | 3.50% | 0.0373 |
