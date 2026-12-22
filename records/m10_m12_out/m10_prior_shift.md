# Milestone M10 — Controlled Prior-Shift & Background-Shift Experiments (CC vs Mean-P vs EM vs BBSE vs Oracle)

| System | Regime | True pi | CC |err| pp | Mean-P |err| pp | EM |err| pp | BBSE |err| pp (infeas %) | Oracle ECE % | EM ECE % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q1_3b_ft_ast_mictilt` | `prevalence_only_mic1` | 5% | 0.34 | 1.66 | 2.96 | 0.16 (0%) | 2.30 | 3.01 |
| `q1_3b_ft_ast_mictilt` | `prevalence_only_mic1` | 20% | 0.32 | 0.25 | 4.80 | 0.33 (0%) | 4.13 | 5.00 |
| `q1_3b_ft_ast_mictilt` | `prevalence_only_mic1` | 35% | 0.46 | 1.70 | 4.80 | 0.18 (0%) | 4.28 | 5.07 |
| `q1_3b_ft_ast_mictilt` | `background_shift_mic2_bg` | 5% | 1.82 | 6.29 | 2.54 | 1.57 (0%) | 2.30 | 2.80 |
| `q1_3b_ft_ast_mictilt` | `background_shift_mic2_bg` | 20% | 1.11 | 3.79 | 3.47 | 1.18 (0%) | 4.50 | 4.85 |
| `q1_3b_ft_ast_mictilt` | `background_shift_mic2_bg` | 35% | 0.58 | 1.42 | 2.56 | 0.96 (0%) | 4.72 | 4.81 |
| `q1_3b_ft_ast_mictilt` | `combined_mic2_full` | 5% | 2.03 | 6.52 | 1.52 | 1.79 (0%) | 1.81 | 2.05 |
| `q1_3b_ft_ast_mictilt` | `combined_mic2_full` | 20% | 1.76 | 4.82 | 0.76 | 1.86 (0%) | 3.60 | 3.61 |
| `q1_3b_ft_ast_mictilt` | `combined_mic2_full` | 35% | 1.35 | 3.12 | 0.57 | 1.78 (0%) | 3.71 | 3.74 |
| `q1_3b_ft_ast_plain` | `prevalence_only_mic1` | 5% | 0.57 | 2.65 | 2.49 | 0.23 (0%) | 2.05 | 2.61 |
| `q1_3b_ft_ast_plain` | `prevalence_only_mic1` | 20% | 0.41 | 1.13 | 3.54 | 0.35 (0%) | 3.52 | 3.98 |
| `q1_3b_ft_ast_plain` | `prevalence_only_mic1` | 35% | 0.20 | 0.51 | 3.22 | 0.17 (0%) | 3.20 | 3.65 |
| `q1_3b_ft_ast_plain` | `background_shift_mic2_bg` | 5% | 1.74 | 7.12 | 2.04 | 1.35 (0%) | 2.13 | 2.47 |
| `q1_3b_ft_ast_plain` | `background_shift_mic2_bg` | 20% | 1.11 | 4.78 | 2.15 | 0.97 (0%) | 4.24 | 4.36 |
| `q1_3b_ft_ast_plain` | `background_shift_mic2_bg` | 35% | 0.60 | 2.56 | 0.89 | 0.68 (0%) | 4.40 | 4.39 |
| `q1_3b_ft_ast_plain` | `combined_mic2_full` | 5% | 1.83 | 7.19 | 2.12 | 1.44 (0%) | 2.18 | 2.61 |
| `q1_3b_ft_ast_plain` | `combined_mic2_full` | 20% | 1.57 | 5.26 | 1.28 | 1.42 (0%) | 4.16 | 4.20 |
| `q1_3b_ft_ast_plain` | `combined_mic2_full` | 35% | 1.28 | 3.26 | 0.32 | 1.38 (0%) | 4.39 | 4.40 |
