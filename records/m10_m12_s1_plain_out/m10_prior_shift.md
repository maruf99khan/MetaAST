# Milestone M10 — Controlled Prior-Shift & Background-Shift Experiments (CC vs Mean-P vs EM vs BBSE vs Oracle)

| System | Regime | True pi | CC |err| pp | Mean-P |err| pp | EM |err| pp | BBSE |err| pp (infeas %) | Oracle ECE % | EM ECE % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q1_3b_ft_ast_plain` | `prevalence_only_mic1` | 5% | 0.94 | 4.27 | 1.81 | 0.26 (0%) | 1.75 | 2.05 |
| `q1_3b_ft_ast_plain` | `prevalence_only_mic1` | 20% | 0.64 | 2.72 | 2.07 | 0.36 (0%) | 3.09 | 3.23 |
| `q1_3b_ft_ast_plain` | `prevalence_only_mic1` | 35% | 0.22 | 1.05 | 1.48 | 0.24 (0%) | 2.86 | 2.92 |
| `q1_3b_ft_ast_plain` | `background_shift_mic2_bg` | 5% | 5.22 | 14.26 | 0.52 | 4.37 (0%) | 2.16 | 2.18 |
| `q1_3b_ft_ast_plain` | `background_shift_mic2_bg` | 20% | 4.06 | 11.05 | 2.13 | 3.49 (0%) | 5.29 | 5.55 |
| `q1_3b_ft_ast_plain` | `background_shift_mic2_bg` | 35% | 3.14 | 7.85 | 4.72 | 2.85 (0%) | 6.74 | 7.50 |
| `q1_3b_ft_ast_plain` | `combined_mic2_full` | 5% | 5.41 | 14.38 | 0.37 | 4.57 (0%) | 1.94 | 1.95 |
| `q1_3b_ft_ast_plain` | `combined_mic2_full` | 20% | 4.46 | 11.60 | 3.73 | 3.90 (0%) | 5.12 | 5.72 |
| `q1_3b_ft_ast_plain` | `combined_mic2_full` | 35% | 3.51 | 8.82 | 6.43 | 3.22 (0%) | 6.70 | 7.93 |
