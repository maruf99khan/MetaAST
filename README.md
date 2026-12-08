# MetaAST

Leakage-safe use of aircraft metadata for Audio Spectrogram Transformer (AST) aircraft detection
on AeroSonicDB (YPAD-0523) v1.1.2. Plan of record: `MetaAST_Research_Proposal`; runbook:
`MetaAST Execution Playbook`.

Two routes, both leakage-safe:

- **M1**: Class A aircraft fields (engine type, engine count, log MTOW, altitude band) are auxiliary
  *targets* on aircraft segments only. Inference needs audio alone.
- **M2**: label-independent Class C context (mic, location, hour, month, ERA5 weather) enters as one
  token per field; after encoder layers 9–12 the [CLS]/distillation tokens cross-attend to them through
  a zero-initialised tanh gate. Compared against FiLM and late fusion.

Class A/B fields can never be model inputs: `metaast.context.resolve_fields` raises if one is requested,
and context variants refuse to run unless `results/audit_gate.json` says the audit passed.

## Task and data

Binary classification: aircraft present vs background in 5-second audio segments (AeroSonicDB YPAD-0523 v1.1.2,
Zenodo record 10215080, 1,895 clips, 22.05 kHz, 5 session-grouped folds plus a held-out test split, and a separate
6-hour environmental test set). Dataset paper: see the proposal. Verified byte-identical to Zenodo
(`records/runs/2026-12-02_2129_zenodo_verify/`).

## Status (8 Dec 2026)

| Item | State | Evidence |
|---|---|---|
| Leakage audit (duration/aircraft fields leak, 9 context fields pass) | done | `docs/leakage_audit.md`, `records/FINDINGS.md` |
| CNN-MFCC baseline, published protocol | reproduced: CV AP 98.90, test 98.22, env 90.70 | `records/runs/2026-12-02_2109_cnn_published_gpu/` |
| AST, fold 1, 2 epochs (timing) | test-fold clip AP 0.9907, 31 s/epoch on T4 | `records/runs/2026-12-03_2030_ast_epoch_timing/` |
| AST, 5 folds, seed 0 (audio only, 5-s windows, clip score = mean) | test-fold clip AP 99.68 ± 0.38, segment AP 99.60 ± 0.39; held-out test split clip AP 99.99 ± 0.02 (not directly comparable to the CNN's segment-level test AP) | `records/runs/2026-12-08_15*_ast_s0_f*/` |
| AST on the environmental set (5 folds, seed 0) | **env AP 96.17 ± 0.91** vs CNN-MFCC under the same folds and early stopping **87.88 ± 3.19** (+8.3 AP, better on every fold); published-protocol CNN 90.70 ± 2.35 | `records/runs/2026-12-08_*ast_env_s0_f*/`, `*cnn_metaast_s0_f*` |
| M1 / M2, fold 1 only, seed 0 | env AP 97.52 / 97.18 vs AST 96.97 (within noise); M2 gates stay near 0. **M1 must be rerun**: its engine-type target ignored all turbofan clips (fixed 2026-12-09) | `records/runs/2026-12-08_*m1_s0_f1`, `*m2_s0_f1` |
| AST seeds 1-2, M1/M2 on 5 folds and env set, FiLM, late fusion, PaSST, EfficientAT | not started | `records/JOURNAL.md` |

Every run is recorded under `records/` (command, git commit, environment, log, small result files).

## Layout

```
metaast/
  fields.py        column names and field classes A/B/C/D (owned by the leakage-audit work)
  data.py          load_meta, fold protocol (test k, val k+1), M1 targets, torch datasets
  segments.py      5-s random crops for training, 5-s/2.5-s windows for eval; never pads
  fbank.py         AST log-mel (16 kHz, 128 mel, 512 frames) + SpecAugment
  context.py       weather join and Class C field encoding (cat / cyclic / numeric, missing mask)
  models/
    backbone.py    AST with position embeddings sliced from 12x101 to 12x50; layer-by-layer forward
    conditioning.py FieldTokens, GatedXAttn (M2), FiLM, LateFusion
    metaast.py     MetaAST model, M1 auxiliary heads and loss
    __init__.py    VARIANTS registry: ast, m1, m2, film, late, m1m2
  metrics.py       AP, ROC-AUC, F1/FNR at the validation threshold, FNR at 5% FPR
  stats.py         corrected repeated-CV t-test, paired block bootstrap, Holm
  io.py            results/runs/{variant}/{variant}_f{fold}_s{seed}.json and _pred.csv
  tiny.py          synthetic data for the --tiny smoke test
scripts/
  train.py         one variant x one fold x one seed
tests/             pytest unit tests (CPU, no downloads)
```

Also in the repo: `scripts/leakage_audit.py`, `scripts/prepare_audio.py`, `scripts/fetch_weather.py`,
`metaast/audit.py` (leakage audit); `scripts/eval_env.py`, `scripts/cnn_baseline.py` (published CNN-MFCC
baseline); `scripts/kaggle_setup.py` and `scripts/record.py` (Kaggle setup and run recording into `records/`).
Not yet written: PaSST / EfficientAT wrappers, `scripts/analyse.py`.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                   # unit tests, CPU
for v in ast m1 m2 film late m1m2; do python scripts/train.py --variant $v --tiny; done
python scripts/train.py --variant ast --tiny --overfit_one_batch
```

Real run (Kaggle, see playbook section 6):

```bash
python scripts/train.py --variant ast --fold 1 --seed 0 \
  --meta /kaggle/working/data/sample_meta.csv \
  --wav_dir /kaggle/input/datasets/maruf99khan/aerosonicdb-prepared/wav16k \
  --weather /kaggle/input/datasets/maruf99khan/aerosonicdb-prepared/weather.csv \
  --out /kaggle/working/runs/ast
```

Useful flags: `--lam` (M1 weight), `--layers 8,9,10,11|all`, `--fields all|sensor,time,weather`,
`--field_drop`, `--no_gate`, `--all_tokens`, `--freeze_layers 6`, `--bs 8`, `--workers`,
`--score_heldout` (final configurations only), `--save_ckpt`, `--shuffle_labels` (sanity check).

Each run writes a JSON summary (args, commit, n_train/n_test for the t-test, per-epoch history with
epoch time and gate values, val/test-fold metrics at clip and segment level, missing-context
robustness for context variants) and a `_pred.csv` with one row per 5-s window
(`split, filename, window_start, label, score`).

## Assumptions to check against the real data

- `prepare_audio.py` writes `{wav_dir}/{filename stem}.npy`, float32 mono 16 kHz, cropped to
  `[offset, offset + duration]`.
- `weather.csv` has `location, date (YYYY-MM-DD), hour` plus the five ERA5 columns, in the same
  time zone as `sample_meta.csv` (local vs UTC still to be confirmed from the dataset README).
- M1 targets: `engtype` strings contain jet / turboprop / piston; `engnum` is numeric
  (two vs other); altitude bands are quartiles of the training aircraft clips (the proposal
  does not fix the edges).
- A `session` column exists; if so, `fold_split` refuses folds whose sessions overlap.
- Pretrained loading is unit-tested with a synthetic 1024-frame checkpoint; the real
  `MIT/ast-finetuned-audioset-10-10-0.4593` download is first exercised on Kaggle.

## Licence

AeroSonicDB is CC BY-NC 4.0; code, models and derived data from this study are for
non-commercial research only.
