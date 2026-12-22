# STATUS

Update every week: what ran, what is next, open problems.

## 2026-12-22 (v4 Lock): Combined Final Execution Plan (14 Milestones, Decision 30)
Branch `paper/plan-b-confirmatory` (HEAD `4275aa4`; `main` `1d9f4a0` untouched for course submission).
Python env: `C:\dev\MetaAST\.venv\Scripts\python.exe` (Python 3.12.10, `torch 2.15.0+cpu`, imports Desktop `metaast`).
In-flight Kaggle T4 jobs (preserved, will audit in M05): `maruf99khan/metaast-q1-block-a` (`RUNNING`), `maruf99khan/metaast-q1-block-b` (`RUNNING`).
Completed valid records: Notebook 2 (`95afdf7`), `q1_psd_v2` (`4275aa4`). Quarantined (to enforce in M02): `2214_eval3k_cnn_s0`, `0712_q1_3a_psd`, `0733_q1_3a_external`, `0900/0914/0933_q1_3b_*`, `0913_q1_3a_snr_stream`.

### 14-Milestone Tracker (Plan v4)
| ID | Milestone | Status | Evidence / Notes |
|---|---|---|---|
| **M01** | Scope & evidence freeze | `PASS` | Decision 30 locked (`records/DECISIONS.md`), baseline inventory captured, full pytest baseline run |
| **M02** | Local reproducibility repairs | `PASS` | `record.py` Windows fixes, 7 runs quarantined, `metaast/registry.py`, pinned `paper_figs_q1.py`, offline ESC-50 guard; **92/92 full pytest green** |
| **M03** | Measurement & training repairs | `PASS` | Full-grid v1 inference, zero-lookahead causal HMM + saturation + BBSE, tie-invariant clip+window scorer (`float64`), disjoint source calibration (`Temp`+`Platt`), matched `ft_ast_plain` vs `ft_ast_mictilt` (`crop_rng`/`aug_rng` isolated, `--fixed_epochs`, `--folds`) |
| **M04** | Independent code review | `PASS` | Independent `reviewer` (`pro`, 1 High + 5 Med + 6 Low found, fixed, re-verified `VERDICT: pass`) + independent `qa` (`QA VERDICT: PASS`, CPU smoke ok); **102/102 full pytest green** |
| **M05** | Data & existing-run audit | `PASS` | `records/M05_DATA_RUN_AUDIT.md` verified: 7,573 post-v1 clips (0 dupes), 56 dates (`2023-11-14..2024-04-21`), 49 Mic-1 / 7 Mic-2 / 0 shared dates, PSD v2 sums=1.0, 9 runs quarantined; Block A (`cnn_16k_fair_v2`, `q1_snr_v2`) & Block B (`ft_efficientat*`) recorded |
| **M06** | 100-clip blinded label audit | `PASS` | `records/M06_BLINDED_AUDIT.md`: 100/100 scored (`mic1_y0` 0.31%, `mic2_y0` 13.86%, `mic1_y1` 1.04%, `mic2_y1` 0.00%); AST `mic2` Clip ECE survives all bounds (`11.02–30.50%`, nominal `12.95%`) |
| **M07** | GPU smoke & corrected replay | `PASS` | `2026-12-22_1640_m07_fullgrid_replay`: Real T4 CUDA smoke + full-grid 4,320-win v1, lossless float64 3K, & disjoint calibrators for AST, CNN-22k, `probe_ast`, `probe_efficientat`, `probe_passt` (+ 3 zero-shot) |
| **M08** | Reliability & instability analysis | `PASS` | `records/m08_out/` + `records/m08_m12_out/`: AST Mic2 Clip ECE `13.06%`, FPR `0.38–23.07%`, var share `26.5%`; disjoint Temp/Platt worsen Mic2 ECE; `ft_ast_mictilt` reduces Mic2 ECE to `4.77%` |
| **M09** | Acoustic & duration controls | `PASS` | `2026-12-22_1557_m09_acoustic_controls_s0` + `2026-12-22_2123_m09_hist_ast_s0`: `bypass_0db` & `sham_rfft_roundtrip` Δ=0.00000; `tilt_m6db` FPR `43.65%` (hist) / `37.16%` (plain) -> `1.51%` (`ft_ast_mictilt`); 3K equal-duration 5-s center crop Mic1 ECE `1.78%` vs Mic2 `5.33%` (hist: `2.97%` vs `12.80%`); duration-only AUC `98.38%` |
| **M10** | Controlled prior-shift experiments | `PASS` | `records/m10_out/` + `records/m10_m12_out/`: 3 regimes (prevalence-only, Mic2 bg-shift, combined); `BBSE` `0.26 pp` under pure label shift vs `EM` `3.16 pp` |
| **M11** | Real monitoring consequences | `PASS` | `records/m11_out/` + `records/m11_m12_out/`: Full-grid 4,320-win v1 (`AST` raw `10.15` -> `median` `2.96` -> `hmm_off` `2.54` FP/h, `0` sat; `CNN` `14/30` saturations; `PaSST` `1.67` FP/h), cost curves & LORO |
| **M12** | Matched AST intervention | `IN_PROGRESS` | Seed 0 matched pair (`ft_ast_plain` Mic2 WinECE `3.70%` / ClipECE `5.59%` vs `ft_ast_mictilt` WinECE `2.81%` / ClipECE `4.77%`) + Seed 1 `ft_ast_plain` (`2026-12-22_2123_m12_ft_ast_plain_s1`: Mic2 ClipECE `10.24%`, WinECE `6.00%`, v1 AP `96.25%`); Seed 1 `ft_ast_mictilt` `RUNNING` on Kaggle T4 |
| **M13** | Manuscript & evidence synthesis | `IN_PROGRESS` | `paper_journal/main.tex` (incl. M06), `supplementary.tex`, TikZ figures updated to Plan v4 + `scripts/verify_paper_numbers.py` passing (`0` errors; Seed 1 confirmatory queued) |
| **M14** | Final adversarial review | `PENDING` | Independent `reviewer` + separate `qa` on final export; resolve findings; local handoff |

## 2026-12-22 (earlier): Zero-tolerance pre-flight gate PASSED (`VERDICT: pass`, 53/53 tests) — superseded by v4 Decision 30
Branch `paper/plan-b-confirmatory` (keeping `main` `1d9f4a0` untouched for course submission).

Completed & verified:
- **Notebook 2 (15/15 jobs pushed, `95afdf7`; weights saved as `metaast-planb-weights`):**
  - Closed **Audit F-06** (1,000-perm shuffle on AST-512 fold 1): `real_auc = 0.9401`, `perm_mean = 0.4946 ± 0.1985`, `47.8% > 0.5`, **`p = 0.001`**.
  - Closed **Audit F-08 + CNN `st_prior=0.5`** (`85d958c`, 5 folds): CNN Stage-3 `87.38% -> 86.72%` (`-0.66 pp`, 2/5 folds), `last_epoch` CNN `92.67%` (vs AST `96.15%`).
  - **AeroSonicDB 3K confirmatory (7,573 post-v1 clips, pretrained models valid):** Fine-tuned AST keeps `99.82%` Clip AP on unseen PDM `mic 2` (`n=1,541`) yet drifts to `8.06 ± 5.00%` Raw ECE (`11.8 pp` EM err, `24.3%` EM FPR), whereas frozen PaSST (`2.61%` ECE, `3.0 pp`, `99.66%` AP) and 5M EfficientAT (`5.32%` ECE, `5.1 pp`, `98.78%` AP) hold calibration.
- **Valid Notebook 3A & 3B results already pushed (`1ac307f`, `f8f2159`, `6e4cb02`, `05bcb07`):**
  - `q1_3a_bench` (`1ac307f`): EfficientAT `mn10_as` (4.88M, 19.5 MB) = **`32.9 ms` CPU 1-thread (`RTF 0.0066`, 32× faster than AST, 43× faster than PaSST)**, `8.7 ms` GPU; AST FP16 max prob delta `0.00041`.
  - `q1_3a_cnn_sr_check` (`f8f2159`): Q8 control proved `22.05->16->22.05 kHz` drops 22.05 kHz CNN AP `-10.51 pp` (`87.38% -> 76.87%`) -> superseded on 16 kHz suites by `cnn_16k_fair`.
  - `q1_3a_external_v2` (`6e4cb02`): ESC-50 & UrbanSound8K establish an honest **boundary condition** (v1 airport models get 32–43% US8K FPR and 28–31% ESC-50 raw ECE; AudioSet zero-shot heads dominate global ESC-50 at `0.46–0.81%` Raw ECE).
  - `q1_3b_temp_scale_ast` (`05bcb07`): Balanced-NLL source Temp Scaling (`T=1.539`) worsens `mic 2` (`8.06 -> 10.66%` Raw ECE, `11.8 -> 16.0 pp` EM err).
- **Zero-Tolerance Pre-Flight Hardening (Decision 29):**
  - Fixed ALL 5 Critical + 1 High + 6 Medium + Low bugs across `scripts/record.py`, `scripts/eval_q1_3a.py`, `scripts/train_q1_3b.py` (LP-FT checkpoint lock & BN freeze, PaSST FP32-mel/FP16-ViT + 1-fold GPU swap + 5-s patchout scaling, EfficientAT clean `freqm=0, timem=0` + `bs=16, ep=25`, `cnn_16k_fair` 5-s crop framing + `last_epoch`, DC-removed linear+log audible PSD, disjoint SNR split + uniform-scaled additive `+6 dB` streams, zero-shot EM guard, strict regex fold parsing, FP32 BN/norm checkpoint preservation, `record.py` push exit propagation, and 60-s real-GPU `--smoke_test` at production batch sizes).
  - **Verification:** **53/53** CPU pytest tests passed + independent adversarial `reviewer` (`pro`) returned **`VERDICT: pass`** (0 Critical / 0 High / 0 Medium).

Next step (4 small modular Kaggle blocks, ~2.5 h total on T4 x2):
1. Cell 0 (~90 s): Setup + 60-s real-GPU `--smoke_test` pre-flight gate.
2. Block A (~20 min): `q1_psd_v2` + `q1_3b_cnn_16k_fair_v2` + `q1_snr_v2`.
3. Block B (~35 min): `q1_3b_ft_efficientat_v2` + `q1_3b_ft_efficientat_mictilt_v2`.
4. Block C (~45 min): `q1_3b_ft_ast_mictilt_v2`.
5. Block D (~45 min): `q1_3b_ft_passt_v2`.
6. Final manuscript update (`paper_journal/`), vector figure regeneration, final `reviewer` + `qa` gate, Overleaf PDF compile, tag `applied-acoustics-v1`, rotate GitHub PAT.

## 2026-12-22: Plan B publication upgrade kickoff (DECISIONS 26)
Branch `paper/plan-b-confirmatory` (from `main` `1d9f4a0`, after merging PR #54).

Changed:
- `scripts/calibration.py` + `tests/test_calibration.py` + `results/calibration.md`: added `raw + em`, `platt (bal 0.5)`, and `platt + em` rows to resolve the 78.37%-source-window-prior Platt artifact (AST env ECE 12.85% unadjusted -> 4.49% with EM; CNN remains 31.12%).
- `scripts/cnn_baseline.py`: logged `st_prior = 0.5` and `last_epoch` env AP (closes Table 6 prior mismatch and audit F-08 once rerun).
- `scripts/eval_asdb3k.py` + `tests/test_eval_asdb3k.py` (new): confirmatory external evaluation on AeroSonicDB 3K post-v1.1.2 clips (`date > 2023-05-23`, 7,573 clips incl. 1,541 unseen PDM mic + 143 unseen locations 3–5) + 1,000-permutation shuffle check (audit F-06).
- Tests verified locally: 7/7 passed (`tests/test_calibration.py`, `tests/test_eval_asdb3k.py`).

In progress / next step:
1. Kaggle Notebook 1 (`aerosonicdb-3k-postv1-prep`, CPU): building 5 `.tar` shards of strictly post-v1 3K clips -> save as Kaggle Dataset `aerosonicdb-3k-postv1`.
2. Kaggle Notebook 2 (GPU P100/T4): AST + CNN 5-fold seed-0 (saving checkpoints + CNN prior-0.5 Stage-3 + last-epoch) + frozen AST/PaSST/EfficientAT probes on 3K + 1,000-perm check, pushing records via `GITHUB_TOKEN`.
3. Port manuscript to Elsevier `elsarticle` (*Applied Acoustics*, $0 subscription; backup *Acoustics Australia*), replace AI-generated conceptual figures with vector TikZ, integrate 3K confirmatory section.

## 2026-12-15: stage-3 prior-0.5 update, verified references, author contact, final paper polish
Branch `paper/stage3-rerun-and-final-fixes` (from `main` `f3cb6fa`, after PR #53 and the 15-run Queue G stage-3 rerun `ast_st05_env_s{0,1,2}_f{1..5}`).

Changed:
- Regenerated `results/selftrain.md` (`scripts/selftrain_table.py`) and `results/tables.md` (`scripts/analyse.py`).
- Updated `paper/main.tex` and `paper/appendix.tex`: AST prior-0.5 is now the main Stage-3 result (raw 95.66 -> 96.54, +0.88, 13/15, p = 0.285; +HMM 97.14 -> 97.60, +0.46, 10/15, p = 0.531; small, not statistically significant, largest on off-site recording 5 +1.71); old 0.33 runs kept as a one-sentence sensitivity check; removed "rerun not done" statements; updated run count (311) and GPU-hours (~61); added corresponding author email (`c231226@ugrad.iiuc.ac.bd`).
- Verified and updated `paper/refs.bib` (0 `% check` entries remaining): `giladi2020adsb` (sole author Ran Giladi, DOI `10.1016/j.trd.2020.102527`), `kaufman2012leakage` (`10.1145/2382577.2382579`), `caruana1997multitask` (`10.1023/A:1007379606734`), `vapnik2009lupi` (`10.1016/j.neunet.2009.06.042`), and `isherwood2026temporal` (`pages 37--44`, DOI `10.1109/ICMLA69890.2026.00013`; Crossref and OpenAlex `W7225163171` confirm PANNs vs BEATs comparison and Sussex Noise Guard IoT dataset, not AeroSonicDB).
- Updated `paper/main.tex` Acknowledgements to disclose generative AI illustration/icon tools per ACL Publication Ethics policy alongside the figure captions.
- Updated `records/FINDINGS.md`, `records/DECISIONS.md` (entries 24-25), `records/AUDIT_REGISTER_2026-12-14.md`, `paper/CHECKS.md`, and `README.md`.

What remains (for the authors):
- Review and merge PR #54, read the final PDF once.
- Check venue-specific policy on AI-generated conceptual figures if submitting outside ACL/course (e.g., Interspeech).
- Optional: listen to the 30 segments in `results/env_errors_ast.csv`.

Next step: author reviews the PR and merges to `main`.

## 2026-12-14: audit fixes (merged in PR #53)
Branch `claude/project-thread-lhtd9h` (local, from main `ffeed05`); every change is uncommitted, because gonzo asked for no commit or push.
Patch and PDF: /mnt/project-files/paper/audit-fixes-2026-12-14.patch and "MetaAST paper audit fixes 2026-12-14.pdf".

Changed:
- Scripts and tests: scripts/analyse.py (primary 4 comparisons + Wilcoxon, per-seed bootstrap), scripts/probe_deploy.py (new),
  metaast/metrics.py (docstring only), tests/test_stats.py (+2 tests).
- Regenerated results: results/tables.md, results/probe_deploy.{md,csv} (new); results/env_errors_ast.csv was rewritten with identical content.
- Paper: paper/main.tex, paper/appendix.tex (new appendices H "probes" and I "deviations"), paper/refs.bib, paper/CHECKS.md.
- Records: records/AUDIT_REGISTER_2026-12-14.md (new; reconciles both audits, 23 items).

Done: every existing number reproduced. pytest: 68 passed. PDF builds with no undefined references (16 pages).
Open: the items in "Blocked or not done" of the register and in paper/CHECKS.md.
Next step: gonzo reviews the patch/PDF and says "commit"; then Claude commits, opens a PR and merges.
Optional: approve the about 3 GPU-h stage 3 rerun with prior 0.5.

## 2026-12-13 (later): frozen EfficientAT and PaSST probes done
Env AP 94.62 and 95.51 with only a linear probe (CNN 87.85, fine-tuned AST 95.63): pretraining effect across architectures (FINDINGS).
No GPU work remains; only optional fine-tuned PaSST / EfficientAT runs.

## 2026-12-13: all planned GPU work done (DECISIONS 19-20, FINDINGS "Last GPU batch")
80 jobs ran on two Kaggle accounts (queues P1 + P2), all exit 0. Self-training holds over 3 seeds (AST +1.4 env AP, 14/15,
corrected p = 0.078; CNN control no reliable gain), M2 positive control inconclusive (gates stay closed, AST at ceiling), M1+M2,
lambda sweep and M2 ablations all null. Tables: results/tables.md, results/selftrain.md (scripts/selftrain_table.py).
Left: gonzo listens to results/env_errors_ast.csv segments; optional PaSST/EfficientAT and the CPU permutation test; write the paper.

## 2026-12-12: last GPU batch queued (DECISIONS 19)
Kaggle quota reset. One commit notebook runs `overnight.py` queues C and D in parallel (~9.5 h, ~10 of the ~30 weekly GPU-h):
AST self-training seeds 1-2, CNN self-training control, M2 positive control, M1+M2, M1 lambda sweep, M2 ablations.
New code: `cnn_baseline.py --selftrain`, `train.py --pos_control`, analyse.py labels for these runs.

## 2026-12-11: new plan after the literature review (DECISIONS 16-18)
Done today: literature review (records/LITERATURE_REVIEW.md); weights saved as Kaggle dataset `metaast-weights`; stage 1
label-free threshold adaptation (AST 53 -> 10 false alarms/h, CNN breaks: calibration story); stage 2 HMM smoothing (AST env
AP 95.63 -> 96.99, label-free); `train.py --selftrain` (stage 3) and `scripts/audibility.py` written and tested on CPU.

Plan, in order:
1. Kaggle CPU (no GPU): audibility tables (needs sample_meta.csv on Kaggle).
2. Kaggle GPU, commit notebook `metaast-selftrain`: queues ST1/ST2 (AST seed 0, 5 folds, self-training), ~1.2 h.
3. CPU, by Claude: 5-fold t-test, equivalence intervals, bootstrap block sweep, stage 1-3 tables in analyse.py.
4. Next GPU week: self-training seeds 1-2 and a CNN self-training control; optional shuffle permutation test on cached
   embeddings (CPU; shuffle runs used 1 epoch, original explanation stands); M2 positive control (synthetic informative field); optional EfficientAT probe.
5. gonzo: listen to the 30 segments in results/env_errors_ast.csv.
6. Paper (8-10 pages ACL): framing in DECISIONS 16; related-work skeleton in records/LITERATURE_REVIEW.md.

## 2026-12-10 morning: all planned main experiments done
RQ1 positive (AST vs CNN +7.78 env AP, 15/15, p = 0.0016). RQ2 audit done. RQ3 negative (M1 +0.13, p = 0.88). RQ4 negative
(M2 / FiLM / late +0.39 / +0.29 / +0.11, all p > 0.6; context removal changes nothing; no-hour same). Extra findings:
pretraining does almost all the work (frozen probe 94.96 vs fine-tuned 95.63, zero-shot 72), AST saturates at 25% of the
data, CNN validation thresholds give 48% false alarms on real audio, session shortcut on hex folds, crop-level label noise.
Left: listen to `results/env_errors_ast.csv` segments; save checkpoints as a Kaggle dataset; optional PaSST/EfficientAT;
novelty re-check; write the paper (8-10 pages ACL).

## 2026-12-09 19:20: queue A/B progress
RQ1 settled: AST vs CNN 3x3 seeds, +7.78 env AP, 15/15, corrected t-test p = 0.0016 (Holm 0.0049). Shuffle check closed
(13 seeds scatter on both sides of 0.5; explained by linearly separable frozen features). AST with 10% of training data
(91.8) beats CNN with all data (87.9). Running: M1 fixed (queue A), data-efficiency 25/50% then M2 (queue B).

## 2026-12-09 evening: AST 3 seeds done, critical review
AST audio-only, 5 folds x 3 seeds (env scored): env AP 95.63 ± 1.14 (seed means 96.17 / 95.44 / 95.29), test-fold clip AP
99.62 ± 0.50, held-out clip AP 99.97 ± 0.02. Shuffle check seeds 1, 2: AUC 0.626, 0.795 (3/3 above 0.5, still open).

Review findings (full text in the shared review doc; summary here):
1. M2 cannot win on the env set: env audio has no context, so M2 sees all fields missing there. RQ4 must be judged on folds and
   held-out (context present vs forced missing), where AST is at the ceiling. Frame honestly.
2. Headline AST vs CNN is pretraining vs scratch; the AudioSet head already has aircraft classes. New `scripts/zeroshot.py`
   gives a zero-shot AudioSet baseline and a frozen linear probe (no fine-tuning). Run it first.
3. Two gain numbers disagree: per-fold mean +8.3 (seed 0) vs block bootstrap of the fold-model average +4.0 [+2.3, +6.2].
   Pick one primary number; CNN seeds 1, 2 needed for the corrected t-test.
4. Validation is saturated (AP 0.999 at epoch 0-1), so early stopping cannot rank checkpoints; report, check epoch sensitivity.
5. Shuffle check failed the proposal's own criterion; the zero-shot / probe results test the "informative features" explanation.
Also: crop-level label noise in long aircraft clips; report per-recording env AP.

Plan changes from the review (DECISIONS 10-13), now in `scripts/overnight.py`:
- First, by hand: `scripts/zeroshot.py` (zero-shot AudioSet + frozen linear probe, ~15 min).
- Queue A (GPU 0): CNN seeds 1, 2 -> shuffle seeds 3-12 -> M1 fixed 5x3 -> M1 on hex folds.
- Queue B (GPU 1): NEW data-efficiency curve (AST and CNN on 10/25/50 % of training clips, seed 0, `--train_frac`)
  -> M2 x3 -> M2 without hour -> FiLM x3 -> late x3.
- M2/FiLM/late are judged on folds + held-out with context present vs forced missing, not on the env set.
- Primary RQ1 number: paired block bootstrap on the env set (pre-registered in proposal 6.3); per-fold mean
  difference reported alongside with the explanation of why it is larger.
- PaSST/EfficientAT moved to "only if time allows".
- Done the same evening: analyse.py per-recording env AP, flagged-clip scores, best epochs; records dedupe; input
  fingerprints; deterministic kernels; last-epoch scores; seed-0 checkpoints for final context/M1 runs (decisions 14, 15).
  Also done: threshold-transfer table, crop-level label-noise check, env error list (`results/env_errors_ast.csv`),
  5-s (512-frame) probe added as the last job of queue A. Still to do (needs gonzo, after the queue cell ends, because it
  blocks the notebook): listen to the 30 segments in `results/env_errors_ast.csv`.
- How every later run is done: `records/HANDOFF.md`, section "How runs are done now".

## 2026-12-09 (review at end of day 1 of the code evaluation)
Ran (all recorded in `records/`): listening check (50 background clips, 5 possible aircraft); AST audio-only 5 folds seed 0
(CV clip AP 99.68 ± 0.38); `--score_env` added; AST env AP 96.17 ± 0.91 vs CNN 90.70 ± 2.35; M1 and M2 fold 1 (env AP 97.52 / 97.18,
inside noise; M2 gates ~0). Label-shuffle check inconclusive.

Open problems, most important first:
1. ~~Fair CNN comparison~~ DONE 2026-12-09: CNN-MFCC under the MetaAST protocol (same folds, early stopping) scores env AP
   87.88 ± 3.19 (all 5 folds, seed 0); AST 96.17 ± 0.91, +8.3 AP, AST ahead on every fold (+14.3, +11.0, +4.0, +5.6, +6.5). The
   published-protocol CNN (90.70) was the stronger CNN, so the earlier +5.5 was the conservative comparison.
2. **One seed only.** No statistics yet. Needs AST seeds 1, 2 with `--score_env`, then the corrected repeated-CV t-test and block bootstrap.
3. **Shuffle-labels check inconclusive** (AUC 0.77 with scrambled training labels). Repeat with seeds 1, 2 before trusting AST numbers.
4. **M1 engine-type bug FOUND AND FIXED 2026-12-09.** Real engtype values are turbofan 470, turboprop 114, piston 37, turboshaft 4;
   the code matched the substring "jet", so all 470 turbofan clips had no engine-type target. Fixed in `metaast/data.py` (turbofan counts
   as jet; turboshaft ignored) with a test. The existing M1 fold-1 runs (env AP 97.52, test-fold clip AP 0.9854) used the broken
   target and must be rerun; do not cite them. M1 5 folds x 3 seeds has not started, so no other result is affected.
5. **M2 not bit-reproducible** (same config gave best epoch 0, then 3); seed noise is about 0.4 AP on fold-1 clip AP.
6. **Thresholded metrics unstable.** Validation-chosen clip thresholds range 0.10 to 0.84 across folds, so macro-F1 and FNR at the
   threshold swing (fold 1 test-fold FNR 0.5). Headline with AP/AUC; report threshold metrics with care.
7. Held-out test split is only scored at clip level for AST; the CNN's published test AP is segment-level.
8. ~10% of listened background clips may contain aircraft (label noise); report as a limitation.
9. Env set protocol: scored during development on fold 1 for AST, M1, M2 (no selection was made on it); final configs must be
   scored once each with the final seeds.

Overnight plan (2026-12-09): `scripts/overnight.py` queues A (M1 fixed x3 seeds, M2 x3, M1 on hex-grouped folds, M2 without hour) and B (10 more shuffle seeds, CNN seeds 1 and 2, FiLM x3, late fusion x3), run in parallel on 2 GPUs, each job recorded and pushed. `scripts/analyse.py` builds the tables.

Next: items 1 to 3, then M1/M2 5 folds x 3 seeds with env, FiLM, late fusion, PaSST, EfficientAT, `scripts/analyse.py`.

## 2026-12-03
- Leakage audit on real data: gate PASS (context ROC-AUC 0.581); env set verified; CNN reproduction running on GPU.
- Added `scripts/record.py` and `records/` so every run, decision and finding is kept for the paper.

## 2026-12-02
- Starter code: AST variants (ast, m1, m2, film, late, m1m2), fold protocol, metrics, statistics.
  `--tiny` smoke test passes for all six variants on CPU; 14 unit tests pass.
- Next (week 1, 3–9 Dec): leakage audit on real sample_meta.csv, prepare_audio, fetch_weather,
  CNN-MFCC baseline and eval_env.py, then one real AST run (fold 1, 2 epochs) to time an epoch.
- Open: confirm local vs UTC times; altitude band edges for M1; first real pretrained AST load.
