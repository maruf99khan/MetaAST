# Journal

## 2026-12-03 (Dhaka) — Week 1 checks on Kaggle

- Dataset attached in Kaggle: `gray8ed/audio-dataset-of-low-flying-aircraft-aerosonicdb`. Its folders are nested
  one level deeper than the authors' layout (`audio/audio/{0,1}`, `env_audio/env_audio/`); `scripts/kaggle_setup.py`
  links them into `/kaggle/working/data`.
- **Leakage audit** (run `2026-12-02_2017_leakage_audit`, commit 6056117, no weather yet): wiring checks at
  ROC-AUC 1.0, context gate PASS at 0.581, all four context fields approved. Split checks clean. See FINDINGS.md.
- **Env set inspect** (run `2026-12-02_2021_env_inspect`): six 1-h files, 22.05 kHz, labels match audio exactly.
- **CNN-MFCC published-protocol reproduction**: started on CPU by mistake (accelerator was None); fold 1 gave
  CV 99.61 / test 98.52 / env 93.90 in 972 s. Stopped and restarted on GPU T4.
- **CNN-MFCC reproduction done on GPU** (run `2026-12-02_2109_cnn_published_gpu`, ~3 min per fold):
  CV 98.90 / test 98.22 / env 90.70 against published 99.14 / 98.60 / 91.32. Reproduction accepted.
- Next: 16 kHz audio prep and weather fetch, then re-run the audit with weather.
- **Data verified against Zenodo** (run `2026-12-02_2129_zenodo_verify`): Kaggle copy byte-identical to
  v1.1.2 (record 10215080). Times are local Adelaide (curfew gap). `hour` leaks partially by collection design
  (decision 6). Fixed `fetch_weather.py` to read the authors' misspelled `lattitude` key.
- **16 kHz audio** (Kaggle run `2026-12-02_2135_prepare_audio_16k`): 1,895 clips, no problems.
- **ERA5 weather** (run `2026-12-02_2136_fetch_weather`): 696 rows, full coverage.
- **Audit with weather** (run `2026-12-02_2137_leakage_audit_weather`): gate PASS at 0.575, all nine context
  fields approved (decision 7). These three runs were recorded automatically by record.py on Kaggle.

## 2026-12-08 (Dhaka) — Listening check
- gonzo listened to 50 random background clips (seed 0). 5 may contain aircraft (see FINDINGS.md and
  `listening_50_background.md`). Decision 8 added. Next: label-shuffle leakage check (AST fold 1, 1 epoch), save datasets.
- AST audio-only 5 folds seed 0 done on Kaggle (~45 min total). Test-fold clip AP 99.68 ± 0.38. See FINDINGS.md. Next: M1 and M2
  fold 1, then environmental-set scoring in train.py (`--score_env`), shuffle-labels repeat with seeds 1 and 2.

## 2026-12-08 (Dhaka), evening — first real results
- Shuffle-labels check inconclusive (decision 9). AST 5-fold seed 0 done: CV clip AP 99.68 ± 0.38.
- Added `--score_env`; AST env AP 96.17 ± 0.91 vs CNN 90.70 ± 2.35 (all five folds better). M1 and M2 ran on fold 1 only.
- Next: shuffle repeat seeds 1, 2; AST seeds 1, 2 with env; M1/M2 5 folds with env; then FiLM, late fusion, PaSST, EfficientAT.
- 2026-12-09: M1 and M2 fold 1 with env scoring: 97.52 / 97.18 vs AST 96.97 env AP (inside noise). M2 not bit-reproducible.
- 2026-12-09: CNN-MFCC under the MetaAST protocol: env AP 87.88 ± 3.19 (AST +8.3). M1 engine-type target bug found (turbofan) and fixed; M1 must be rerun.

## 2026-12-13 (Dhaka) — paper draft
- Full ACL draft in `paper/` (main.tex, appendix.tex, refs.bib, fig_method.tex). Data figures come only from
  `records/` via `scripts/paper_figs.py`; the teaser (Fig. 1) and method-figure icons were made by the authors with an
  image model and say so in the captions. 14 pages: main text through Limitations ends on page 10, references 10-12,
  appendix 13-14. Open checks (bib details, university name, page-limit rule) are in `paper/CHECKS.md`.
- README now has the headline results and the reproduce steps.
