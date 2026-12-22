# Milestone M09 — Controlled Acoustic Perturbations & Duration Controls

## 1. Held-Out Source Audio Perturbations (5-Fold AST)
| Perturbation | AP % | Brier | ECE % | FPR@0.5 % | Mean |Delta p| |
|---|---:|---:|---:|---:|---:|
| `bypass_0db` | 99.60 | 0.0956 | 10.90 | 0.57 | 0.00000 |
| `sham_rfft_roundtrip` | 99.60 | 0.0956 | 10.90 | 0.57 | 0.00000 |
| `resample_16_22_16` | 99.59 | 0.0975 | 11.12 | 0.57 | 0.00315 |
| `gain_m12db` | 98.37 | 0.2034 | 21.57 | 0.65 | 0.11820 |
| `gain_m6db` | 99.26 | 0.1561 | 17.24 | 0.57 | 0.06656 |
| `gain_p6db` | 99.73 | 0.0687 | 7.90 | 0.78 | 0.03234 |
| `hpf_80hz` | 99.61 | 0.0932 | 10.58 | 0.69 | 0.00579 |
| `hpf_150hz` | 99.61 | 0.0899 | 10.08 | 0.76 | 0.01204 |
| `hpf_300hz` | 99.58 | 0.0909 | 9.80 | 1.67 | 0.02436 |
| `lpf_4000hz` | 99.56 | 0.1080 | 12.20 | 0.61 | 0.02138 |
| `lpf_6000hz` | 99.58 | 0.0973 | 11.01 | 0.80 | 0.00996 |
| `tilt_m6db` | 99.16 | 0.1417 | 15.38 | 1.51 | 0.08946 |
| `tilt_m3db` | 99.35 | 0.1316 | 14.61 | 0.73 | 0.05310 |
| `tilt_p3db` | 99.53 | 0.1020 | 11.78 | 0.46 | 0.02468 |
| `tilt_p6db` | 99.24 | 0.1418 | 16.22 | 0.41 | 0.06088 |

## 2. Equal-Duration 5-s Crops on 3K (AST 5-Fold)
- Center Mic1 AP `99.54%`, ECE `1.27%`
- Center Mic2 AP `99.86%`, ECE `4.95%`

## 3. Duration-Only Baseline on 3K
- Mean duration: bg `20.00 s` vs ac `43.43 s` | 5-fold CV AUC `98.38%`, AP `98.21%`
