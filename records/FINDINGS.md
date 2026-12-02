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

Fold 1 (CPU, seed 0): CV AP 99.61, test AP 98.52, env AP 93.90. Published: 99.14 / 98.60 / 91.32.
Full 5-fold result pending (GPU rerun).
