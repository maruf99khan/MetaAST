# Milestone M09 — Controlled Acoustic Perturbations & Duration Controls

## 1. Held-Out Source Audio Perturbations (5-Fold AST)
| Perturbation | AP % | Brier | ECE % | FPR@0.5 % | Mean |Delta p| |
|---|---:|---:|---:|---:|---:|
| `bypass_0db` | 99.60 | 0.0630 | 7.98 | 0.75 | 0.00000 |
| `sham_rfft_roundtrip` | 99.60 | 0.0630 | 7.98 | 0.75 | 0.00000 |
| `resample_16_22_16` | 99.60 | 0.0622 | 7.82 | 0.96 | 0.00306 |
| `gain_m12db` | 98.46 | 0.1547 | 18.09 | 0.37 | 0.10932 |
| `gain_m6db` | 99.25 | 0.1021 | 12.72 | 0.54 | 0.04912 |
| `gain_p6db` | 99.74 | 0.0434 | 5.47 | 1.43 | 0.02690 |
| `hpf_80hz` | 99.61 | 0.0619 | 7.83 | 0.78 | 0.00454 |
| `hpf_150hz` | 99.60 | 0.0638 | 8.12 | 0.73 | 0.00785 |
| `hpf_300hz` | 99.53 | 0.0773 | 9.94 | 0.53 | 0.02348 |
| `lpf_4000hz` | 99.60 | 0.0543 | 6.38 | 2.29 | 0.02429 |
| `lpf_6000hz` | 99.60 | 0.0624 | 8.00 | 0.75 | 0.01005 |
| `tilt_m6db` | 99.30 | 0.1108 | 13.19 | 43.65 | 0.14953 |
| `tilt_m3db` | 99.51 | 0.0624 | 6.97 | 12.67 | 0.08123 |
| `tilt_p3db` | 99.30 | 0.1359 | 17.55 | 0.11 | 0.09612 |
| `tilt_p6db` | 98.42 | 0.2780 | 33.85 | 0.00 | 0.25908 |

## 2. Equal-Duration 5-s Crops on 3K (AST 5-Fold)
- Center Mic1 AP `99.57%`, ECE `2.97%`
- Center Mic2 AP `99.79%`, ECE `12.80%`

## 3. Duration-Only Baseline on 3K
- Mean duration: bg `20.00 s` vs ac `43.43 s` | 5-fold CV AUC `98.38%`, AP `98.21%`
