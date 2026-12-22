# Milestone M11 — Real Continuous Monitoring Consequences (Full-Grid 4,320 Windows, Infer-First Mask-Last)

| System | Method | AP % | FP win/scored h (pooled) | FP win/scored h (rec-mean) | FNR % (pooled) | F1 % | Brier | HMM Sat (of 5×6) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q1_3b_ft_ast_plain` | `raw_05` | 96.25 ± 0.65 | 9.74 | 9.62 | 11.02 | 90.92 | 0.0313 | - |
| `q1_3b_ft_ast_plain` | `em` | 96.34 ± 0.64 | 6.55 | 6.47 | 12.65 | 91.03 | 0.0307 | - |
| `q1_3b_ft_ast_plain` | `median` | 97.62 ± 0.51 | 2.01 | 1.96 | 9.63 | 94.24 | 0.0197 | - |
| `q1_3b_ft_ast_plain` | `hmm_offline` | 97.40 ± 0.31 | 4.51 | 4.43 | 10.73 | 92.79 | 0.0248 | 0 |
| `q1_3b_ft_ast_plain` | `hmm_causal` | 96.72 ± 0.54 | 7.69 | 7.59 | 10.89 | 91.66 | 0.0285 | - |
