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

## Where things stand (2026-12-09)
See `STATUS.md` (updated 2026-12-09) for results and the ranked open problems; the Week 1 list below is historical.
Week 1 of the playbook was about 75% done on 2026-12-07; since then: listening check, AST 5-fold, env scoring, M1/M2 fold 1 are done.

Done and recorded in `records/`:
- Leakage audit with ERA5 weather: gate PASS (context ROC-AUC 0.575); all nine context fields approved.
- Kaggle copy of AeroSonicDB verified byte-identical to Zenodo v1.1.2; times are local Adelaide time.
- eval_env.py checks the environmental set; CNN-MFCC baseline reproduced (CV 98.90, test 98.22, env 90.70 AP).
- 16 kHz audio and weather.csv produced on Kaggle (in the saved notebook output, not yet Kaggle datasets).
- Known risk: `hour` partially leaks by collection design (decision 6); plan an M2 ablation without it.

Still to do for the Week 1 gate:
1. Save `/kaggle/working/wav16k` and `weather.csv` from the notebook output as private Kaggle datasets
   `aerosonicdb-wav16k` and `aerosonicdb-weather`.
2. Listen to 50 random background clips (cell in the old chat: `meta[meta["class"]==0].sample(50, random_state=0)`,
   play with IPython Audio) and note any aircraft or ground noise.
3. One real AST run, fold 1, 2 epochs, on GPU, through `record.py`, to time an epoch.
4. Update `STATUS.md`; then Week 2 (AST 5 folds x 3 seeds, PaSST, EfficientAT).

## Kaggle setup that works
- Dataset in the Kaggle notebook: `gray8ed/audio-dataset-of-low-flying-aircraft-aerosonicdb`. Its folders are nested
  one level deeper than the authors' layout; `python scripts/kaggle_setup.py` links them into `/kaggle/working/data`.
- Clone with `git clone https://github.com/maruf99khan/MetaAST.git` (default branch is main).
- A Kaggle secret `GITHUB_TOKEN` (fine-grained, this repo only, Contents read/write) is already set up on gonzo's
  notebook, so `python scripts/record.py push` works from Kaggle.
