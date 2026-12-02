# STATUS

Update every week: what ran, what is next, open problems.

## 2026-12-03
- Leakage audit on real data: gate PASS (context ROC-AUC 0.581); env set verified; CNN reproduction running on GPU.
- Added `scripts/record.py` and `records/` so every run, decision and finding is kept for the paper.

## 2026-12-02
- Starter code: AST variants (ast, m1, m2, film, late, m1m2), fold protocol, metrics, statistics.
  `--tiny` smoke test passes for all six variants on CPU; 14 unit tests pass.
- Next (week 1, 3–9 Dec): leakage audit on real sample_meta.csv, prepare_audio, fetch_weather,
  CNN-MFCC baseline and eval_env.py, then one real AST run (fold 1, 2 epochs) to time an epoch.
- Open: confirm local vs UTC times; altitude band edges for M1; first real pretrained AST load.
