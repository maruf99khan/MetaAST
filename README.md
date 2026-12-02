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

Coming from parallel work: `scripts/leakage_audit.py`, `scripts/prepare_audio.py`,
`scripts/fetch_weather.py`, `metaast/audit.py` (leakage audit); `scripts/eval_env.py` and the
CNN-MFCC baseline (`cnn_mfcc` variant). Later: PaSST / EfficientAT wrappers, `scripts/analyse.py`.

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
  --meta /kaggle/input/aerosonicdb-v112/sample_meta.csv \
  --wav_dir /kaggle/input/aerosonicdb-wav16k \
  --weather /kaggle/input/aerosonicdb-weather/weather.csv \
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
