# Handoff: start here in a new project

Read this first, then `records/JOURNAL.md`, `records/DECISIONS.md`, `records/FINDINGS.md` and `STATUS.md`.
This file exists so a fresh Claude project can continue without the old chat.

## What MetaAST is
CSE 4744 (IIUC) study: Audio Spectrogram Transformer aircraft-vs-background detection on AeroSonicDB YPAD-0523
v1.1.2 (Zenodo record 10215080; the playbook's 8371595 is v1.1.1 with identical data). Metadata is used only in
leakage-safe ways: M1 = aircraft fields as auxiliary targets; M2 = gated cross-attention over label-independent
context fields. Plan of record: the Research Proposal and the Execution Playbook (.docx, upload both to the new
project). Timeline: experiment freeze 2027-01-13, writing to 2027-02-03, stretch venue Interspeech 2027.

Non-negotiables: never use Class A (aircraft identity) or Class B (duration/offset/padding/filename) fields as
model inputs; thresholds and hyperparameters on validation folds only; test split and env set scored once per
final configuration; corrected repeated-CV t-test and block bootstrap, never Wilcoxon on 5 folds.

## How the user works (important)
- User is "gonzo" (GitHub maruf99khan), new to GitHub and PRs, in Asia/Dhaka (UTC+6).
- Claude gives short, commented, copy-paste Kaggle cells (labelled 1a, 1b, ...), **one step at a time**; the user
  runs them and pastes the output; Claude analyses it. Plain language, no jargon.
- Do whatever you can yourself without asking (merging your own PRs, committing records). Only hand the user steps
  that need their hands: Kaggle UI clicks, secrets, listening to audio.
- Push results to GitHub right away. After each pasted output, update `records/JOURNAL.md`, `DECISIONS.md`,
  `FINDINGS.md`. Wrap every Kaggle run with `scripts/record.py run ...` and finish with `record.py push`.
- Cloud sessions cannot reach Kaggle or Zenodo downloads; GPU work happens in Kaggle notebooks. Do not run
  `record.py push` from a cloud session (it would push test data to main).
- Kaggle: free GPU ~30 h/week. Switching accelerator restarts the session and wipes /kaggle/working, so save
  outputs as datasets or push records first.

## Where things stand (updated 2026-12-09 evening)
Results and ranked open problems: `STATUS.md`. Every decision: `records/DECISIONS.md` (1-15). Findings: `records/FINDINGS.md`.
- Done: data verification, leakage audit (gate PASS), CNN reproduction, listening check, AST 5 folds x 3 seeds with env
  (env AP 95.63 ± 1.14), CNN under the MetaAST protocol seed 0 (87.88 ± 3.19), M1/M2 fold 1 only (M1 run void, bug fixed).
- Critical review 2026-12-09 changed the plan (decisions 10-13): zero-shot/linear-probe baselines, data-efficiency curve,
  M2 judged in-domain (env set has no context), block bootstrap is the primary RQ1 statistic, PaSST/EfficientAT optional.

## How runs are done now (changed 2026-12-09; follow this in every later phase)
1. **Batches of runs go through `scripts/overnight.py`**, never hand-written loops: `--queue A` on GPU 0 and `--queue B` on
   GPU 1 in parallel (`--list` shows the jobs). It skips jobs already recorded, gives every job its own output folder,
   wraps each in `record.py run` and pushes after each job. New experiments are added as new jobs in its queues.
   Queue A: CNN seeds 1-2 -> shuffle seeds 3-12 -> M1 fixed 5x3 -> M1 hex folds. Queue B: data-efficiency
   (`--train_frac` 0.1/0.25/0.5, AST and CNN) -> M2 x3 -> M2 no hour -> FiLM x3 -> late x3.
   2026-12-12: queues C and D hold the last GPU batch (DECISIONS 19); run with `--max_hours 10.5` in a commit notebook.
2. **One output folder per run.** Never collect a shared folder again: identical files are now kept once
   (`record.py` checks sha256; old copies removed with `record.py dedupe`).
3. **Final configurations** use `--score_env --score_heldout`; seed-0 final runs of M1/M2/FiLM/late also `--save_ckpt`
   (fp16 weights stay in /kaggle/working; after the session save the `runs_*` folders as a Kaggle dataset).
4. **Every train.py run now also records** `last_epoch` (test-fold clip AP and env AP of the last-epoch model, for epoch
   sensitivity), `train_frac`, `deterministic`, and `record.py` stores sha256 of input files in `meta.json` -> `inputs`.
5. **Deterministic kernels are on** in `train.py` (cudnn deterministic, `use_deterministic_algorithms(warn_only=True)`).
   Runs before 2026-12-09 evening were not; AST was bit-reproducible anyway, M2 was not.
6. **Tables only from `scripts/analyse.py`**: `python scripts/analyse.py --baseline cnn_mfcc --bootstrap ast cnn_mfcc --out
   results/tables.md`. It uses the latest valid run per (variant, fold, seed), skips `records/void_runs.txt`, keeps
   robustness variants apart (`_frac10`, `_hexfolds`, `_nohour`, ...), and adds per-recording env AP, flagged-clip scores
   and best-vs-last-epoch tables. The bootstrap uses exactly those runs (fixed: it used to glob file names, which the
   `--train_frac` runs share with the main runs).
7. **Context models (M2, FiLM, late)**: judge on folds and held-out with context present vs forced missing
   (`missing_robustness_clip_ap` in the run JSON). On the env set they always see all fields missing.
8. **Report** the primary RQ1 number as the paired block bootstrap; give the per-fold mean difference next to it and say
   why it is larger (the bootstrap scores the average of the five fold models).

## Kaggle setup that works
- Dataset in the Kaggle notebook: `gray8ed/audio-dataset-of-low-flying-aircraft-aerosonicdb`. Its folders are nested
  one level deeper than the authors' layout; `python scripts/kaggle_setup.py` links them into `/kaggle/working/data`.
- Clone with `git clone https://github.com/maruf99khan/MetaAST.git` (default branch is main).
- A Kaggle secret `GITHUB_TOKEN` (fine-grained, this repo only, Contents read/write) is already set up on gonzo's
  notebook, so `python scripts/record.py push` works from Kaggle.

### Kaggle output: 500-file limit (learned 2026-12-10)
A committed notebook keeps at most 500 output files. The first `metaast-checkpoints` version (v1) left the MetaAST clone
(498 files) in /kaggle/working, and with the two logs that filled the limit, so the 20 `.pt` folders were not saved even
though the run created them. Rule: a commit notebook must delete the repo clone and the data folder before it ends, so that
only the files to keep are left. To regenerate jobs that were already recorded, use `overnight.py --force`.

### Released weights (2026-12-11)
Kaggle dataset `maruf99khan/metaast-weights` (private): output of notebook `metaast-checkpoints` version 2. Four folders
`runs_{m1fixed,m2,film,late}_ckpt/<tag>_ckpt_env_s0_f{1..5}/`, each with the fp16 `.pt` (~172 MB), its `.json` summary and
`_pred.csv` / `_env_pred.csv` (3.5 GB total, 80 files). Their scores are the 2026-12-10_09xx/10xx `*_ckpt` records (FINDINGS).
