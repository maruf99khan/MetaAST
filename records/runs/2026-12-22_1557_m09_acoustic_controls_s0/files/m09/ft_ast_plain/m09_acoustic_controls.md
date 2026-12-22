# Milestone M09 — Controlled Acoustic Perturbations & Duration Controls

## 1. Held-Out Source Audio Perturbations (5-Fold AST)
| Perturbation | AP % | Brier | ECE % | FPR@0.5 % | Mean |Delta p| |
|---|---:|---:|---:|---:|---:|
| `bypass_0db` | 99.63 | 0.0681 | 7.68 | 0.88 | 0.00000 |
| `sham_rfft_roundtrip` | 99.63 | 0.0681 | 7.68 | 0.88 | 0.00000 |
| `resample_16_22_16` | 99.64 | 0.0672 | 7.57 | 0.91 | 0.00236 |
| `gain_m12db` | 98.34 | 0.1559 | 16.67 | 0.69 | 0.10020 |
| `gain_m6db` | 99.29 | 0.1039 | 11.49 | 0.74 | 0.04100 |
| `gain_p6db` | 99.77 | 0.0500 | 5.80 | 1.23 | 0.02253 |
| `hpf_80hz` | 99.64 | 0.0661 | 7.40 | 1.02 | 0.00455 |
| `hpf_150hz` | 99.64 | 0.0669 | 7.51 | 1.07 | 0.00713 |
| `hpf_300hz` | 99.59 | 0.0806 | 9.12 | 0.74 | 0.01912 |
| `lpf_4000hz` | 99.62 | 0.0611 | 6.63 | 2.57 | 0.01861 |
| `lpf_6000hz` | 99.63 | 0.0666 | 7.45 | 1.28 | 0.00859 |
| `tilt_m6db` | 99.16 | 0.1207 | 12.75 | 37.16 | 0.13759 |
| `tilt_m3db` | 99.45 | 0.0717 | 6.84 | 10.83 | 0.06745 |
| `tilt_p3db` | 99.42 | 0.1349 | 15.76 | 0.22 | 0.08106 |
| `tilt_p6db` | 98.66 | 0.2686 | 30.41 | 0.11 | 0.22765 |

## 2. Equal-Duration 5-s Crops on 3K (AST 5-Fold)
- Center Mic1 AP `99.64%`, ECE `1.78%`
- Center Mic2 AP `99.82%`, ECE `5.33%`

## 3. Duration-Only Baseline on 3K
- Mean duration: bg `20.00 s` vs ac `43.43 s` | 5-fold CV AUC `98.38%`, AP `98.21%`
