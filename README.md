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

## Paper

The paper is in `paper/` (ACL format): *Calibration Under Deployment Shift: Pretrained Audio Models, Label-Free
Operating Points, and the Limits of Flight Metadata for Aircraft Sound Detection*. Build it with

```bash
cd paper && latexmk -pdf main.tex
```

## Main results (environmental soundscapes, 6 x 1 h, 5 folds x 3 seeds)

| Question | Result | Source |
|---|---|---|
| RQ1: does pretraining help on continuous audio? | AST 95.63 ± 1.14 AP vs CNN-MFCC 87.85 ± 2.90 (+7.78, better in 15/15 runs, corrected p = 0.0016; ensemble block bootstrap +3.2 to +7.9 across seeds). Frozen AST / PaSST / EfficientAT probes reach 94.6-95.5. | `results/tables.md` |
| Calibration under deployment shift | AST ECE 2.6 % on the soundscapes (frozen probes 3.2-3.5 %), CNN 33.7 %; Platt scaling on source data does not fix the CNN | `results/calibration.md`, `results/probe_deploy.md` |
| RQ2 (exploratory): label-free per-site operating points | EM prior shift cuts AST false alarms from 53 (val) / 13 (0.5) to 5 per hour (FPR 0.9 %, FNR 16 %); HMM smoothing raises AP to 97.13; pseudo-label self-training (prior 0.5) adds +0.88 AP raw (13/15, p = 0.285) and +0.46 after HMM (10/15, p = 0.531): small and not significant | `results/deploy_threshold.md`, `results/selftrain.md` |
| RQ3/RQ4: does flight or context metadata help? | No measurable gain. M1, M2, FiLM and late fusion are within +0.11 to +0.39 AP of audio-only AST (all p ≥ 0.66); gates stay near zero; soundscapes carry no context | `results/tables.md`, `records/FINDINGS.md` |

Every run is recorded under `records/runs/` (command, git commit, environment, log, outputs). Decisions are
in `records/DECISIONS.md` and results in `records/FINDINGS.md`.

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
Analysis: `scripts/analyse.py` (main tables and statistics), `scripts/deploy_threshold.py` (label-free
thresholds and HMM), `scripts/calibration.py` (ECE, Brier, label-shift estimates), `scripts/selftrain_table.py`
(stage 3), `scripts/audibility.py`, `scripts/zeroshot.py` (zero-shot and frozen probes for AST, PaSST,
EfficientAT), `scripts/overnight.py` (experiment queues), `scripts/paper_figs.py` (paper figures).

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

## Reproducing the paper

1. **Data.** Download AeroSonicDB YPAD-0523 v1.1.2 (Zenodo record 10215080). On Kaggle, run
   `python scripts/kaggle_setup.py`, then `scripts/prepare_audio.py` (16 kHz audio) and
   `scripts/fetch_weather.py` (ERA5 weather). Run `scripts/leakage_audit.py` once; context variants refuse
   to start until `results/audit_gate.json` says the audit passed.
2. **Experiments.** Every run in the paper is a job in `scripts/overnight.py`. List a queue with
   `python scripts/overnight.py --queue A --list` and run it with
   `python scripts/overnight.py --queue A --gpu 0 --max_hours 10`. Jobs already present in `records/` are
   skipped. All runs took about 61 GPU-hours on Kaggle T4/P100 GPUs.
3. **Tables (CPU).** From the recorded runs:
   ```bash
   python scripts/analyse.py --baseline ast --bootstrap ast cnn_mfcc --out results/tables.md
   python scripts/deploy_threshold.py
   python scripts/calibration.py
   python scripts/selftrain_table.py
   ```
4. **Figures and PDF.**
   ```bash
   python scripts/paper_figs.py            # writes paper/figures/*.pdf
   cd paper && latexmk -pdf main.tex
   ```

## Licence

AeroSonicDB is CC BY-NC 4.0; code, models and derived data from this study are for
non-commercial research only.
