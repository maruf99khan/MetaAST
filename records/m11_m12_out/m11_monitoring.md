# Milestone M11 — Real Continuous Monitoring Consequences (Full-Grid 4,320 Windows, Infer-First Mask-Last)

| System | Method | AP % | FP win/scored h (pooled) | FP win/scored h (rec-mean) | FNR % (pooled) | F1 % | Brier | HMM Sat (of 5×6) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q1_3b_ft_ast_mictilt` | `raw_05` | 96.19 ± 0.36 | 7.01 | 6.97 | 13.99 | 90.11 | 0.0323 | - |
| `q1_3b_ft_ast_mictilt` | `em` | 96.29 ± 0.36 | 3.26 | 3.24 | 17.17 | 89.42 | 0.0342 | - |
| `q1_3b_ft_ast_mictilt` | `median` | 97.79 ± 0.25 | 0.99 | 0.98 | 12.26 | 93.09 | 0.0227 | - |
| `q1_3b_ft_ast_mictilt` | `hmm_offline` | 97.50 ± 0.15 | 1.06 | 1.06 | 13.41 | 92.40 | 0.0258 | 0 |
| `q1_3b_ft_ast_mictilt` | `hmm_causal` | 96.76 ± 0.18 | 4.02 | 3.99 | 13.67 | 91.26 | 0.0288 | - |
| `q1_3b_ft_ast_plain` | `raw_05` | 96.58 ± 0.86 | 5.53 | 5.43 | 12.31 | 91.56 | 0.0283 | - |
| `q1_3b_ft_ast_plain` | `em` | 96.72 ± 0.82 | 2.99 | 2.94 | 15.14 | 90.72 | 0.0304 | - |
| `q1_3b_ft_ast_plain` | `median` | 97.90 ± 0.64 | 0.95 | 0.92 | 11.18 | 93.73 | 0.0205 | - |
| `q1_3b_ft_ast_plain` | `hmm_offline` | 97.79 ± 0.49 | 1.82 | 1.78 | 12.23 | 92.84 | 0.0245 | 0 |
| `q1_3b_ft_ast_plain` | `hmm_causal` | 97.05 ± 0.72 | 4.02 | 3.94 | 12.60 | 91.89 | 0.0268 | - |
