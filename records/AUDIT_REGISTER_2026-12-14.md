# Audit register, 2026-12-14

This register reconciles two audits of the project:
- **Codex:** `RESEARCH_AUDIT_REPORT.md`, issues F-01 to F-11.
- **Claude:** "MetaAST research quality audit", roadmap items R1 to R16.

Each item was checked against code, `records/`, `results/`, the proposal and `paper/`.

**Status codes:**
- **V**: verified
- **C**: contradicted
- **P**: partly verified
- **B**: blocked (needs data, GPU or people)

**Fixed?** values:
- **yes**: fixed in this change set.
- **disclosed**: the limit is now stated in the paper, but the work itself was not done.
- **no**: not done.

All 2026-12-14 fixes were merged in PR #53 (`607466d`); the 2026-12-15 follow-up (Stage 3 rerun with prior 0.5, verified references, contact email) is on branch `paper/stage3-rerun-and-final-fixes`.

| # | Source | Location | Issue | Status | Fixed? | Evidence / verification |
|---|---|---|---|---|---|---|
| 1 | F-01, R9 | `train.py --selftrain`; paper Sec. 3.4, Table 6 | Stage 3 pseudo-labels used prior 0.33. Stages 1-2 use 0.5. | V | yes | DECISIONS 24-25; 15 AST runs with `--st_prior 0.5` (`ast_st05_env_s{0,1,2}_f{1..5}`, `results/selftrain.md`): raw 95.66 -> 96.54 (+0.88, 13/15, p = 0.285, 90% CI [-0.52, +2.28]); +HMM 97.14 -> 97.60 (+0.46, 10/15, p = 0.531). Reported as main result; 0.33 kept as sensitivity check. |
| 2 | F-02, R1 | Abstract, RQ2, Sec. 4.4, conclusion | Stage 1-3 settings were chosen while viewing the env recordings. | V | yes | RQ2 is labelled exploratory everywhere; limitation and leakage-checklist sentence rewritten. |
| 3 | F-03, R12 | Abstract, Sec. 4.2 | The RQ1 headline led with +7.78 (15 runs). The bootstrap covered seed 0 only. | P | yes | `analyse.py` now runs the bootstrap per seed: AST-CNN +4.02 / +7.86 / +3.20 AP, all CIs above 0. The abstract reports the range plus the run-level +7.8. |
| 4 | F-04 | Scope, limitations | Single site, plus 30 min off-site (recording 5). | V | disclosed | Scope sentence in intro; limitation kept. Fixing it needs new sites (B). |
| 5 | F-05, R3 | Table 7, Sec. 3.3, 4.5 | Context models see every field missing on env. | V | yes | `train.py:185-198`. **Disagreement:** Codex said the paper already disclosed this. A grep of the pre-fix `main.tex` found no disclosure, so Claude R3 is right. Now disclosed in method, results and Table 7. |
| 6 | F-06 | App. D | The label-shuffle check is not decisive (10/13 runs > 0.5, p = 0.09). | V | disclosed | The permutation test needs cached embeddings (B); listed in limitations. |
| 7 | F-07 | Sec. 4.1 | Repeated CV does not support inference over sites. | V | yes | Setup states that conclusions are conditional on the six recordings. |
| 8 | F-08 | Sec. 4.1, limitations | Early stopping on a saturated validation AP. | P | yes | `tables.md` best-vs-last: last-epoch is within 1.5 pp and higher for 10 of 12 variants. Context-vs-AST stays within ±0.5 but can flip sign (M2: +0.30 → -0.23), which is reported. CNN did not log it (B). |
| 9 | F-09, R8, R10 | `refs.bib`, related work | Unfinished references; missing related work. | P | partly | Fixed and verified 2026-12-14: Nakayama, Asensio, Heller, Kontogiannis 2026, Berg 2025. Fixed and verified 2026-12-15: Giladi (sole author Ran Giladi, DOI 10.1016/j.trd.2020.102527), Kaufman (DOI 10.1145/2382577.2382579), Caruana (DOI 10.1023/A:1007379606734), Vapnik (DOI 10.1016/j.neunet.2009.06.042). Open: Isherwood 2026 full text (closed access; ICMLA 2026 paper #240 and authors confirmed). |
| 10 | F-10, R12 | App. J | Text said 291 runs; there are 296 (now 311 with stage-3 rerun). | V | yes | `ls records/runs` count (311); paper and appendix updated (311 runs, ~61 GPU-h). |
| 11 | F-11 | `metaast/metrics.py:fnr_at_fpr` | Possible tie-handling bug in the fixed-FPR metric. | **C** | doc + test | The rule is `score > thr` for both FPR and misses, so it is consistent. Docstring clarified; `test_fnr_at_fpr_ties_use_one_rule` added. |
| 12 | R2 | Title, Sec. 4.4 | The calibration claim rested on 2 models. | V | yes | New `scripts/probe_deploy.py` covers the AST-512, EfficientAT and PaSST probes: env ECE 3.2-3.5 %, EM share error 2.9-3.2 points. Results in appendix H and `results/probe_deploy.md`. Still correlational. |
| 13 | R4 | Sec. 4.4, Fig. 7 | EM was compared only with the validation threshold. | V | yes | Comparison with a fixed 0.5 threshold added. False alarms at fixed 0.5 vs EM: AST 13 → 5/h; probes 12-20 → 3-9/h. F1 is similar (89.2 vs 89.1 for AST). |
| 14 | R5 | Contribution 3, Sec. 5 | "Well-bounded nulls" despite a failed positive control. | V | yes | Reworded as "no evidence of benefit". |
| 15 | R6 | Sec. 4.2, App. A | λ was described as validation-chosen (it was fixed). The ±1 margin was called post hoc (it was pre-registered). | V | yes | Proposal section 2; DECISIONS 19. |
| 16 | R7 | New App. I | Dropped or changed pre-registered analyses were not listed. | V | yes | "Deviations from the study plan" added, including the 4 primary comparisons. `analyse.py` primary section: all Holm = 1.0; Wilcoxon p ≥ 0.21. |
| 17 | R11 | Limitations | Missing threats to validity. | V | yes | Added: "ignore" segments dropped, unknown recording dates, checkpoint rule, site variance, open permutation test. |
| 18 | R13 | Sec. 4.2 vs App. J | Rerun noise given as "about 1 pp" in one place and 0.26 pp in another. | V | yes | Now: mean per-fold SD 0.26, up to 2.5 pp. |
| 19 | R14 | Author block | Institution and email missing. | P | yes | IIUC and corresponding email (`c231226@ugrad.iiuc.ac.bd`) added. |
| 20 | R15 | Fig. 8, Sec. 5 | Audibility CIs exist only for altitude. | V | disclosed | Marked as descriptive. |
| 21 | R16 | Sec. 3 | CNN recipe was described as the "same early stopping". | V | yes | `cnn_baseline.py`: Adam, patience 20, no SpecAugment; now stated. |
| 22 | R12 | Table 3 | Zero-shot row mixed 512- and 1024-frame runs; CNN held-out came from seed 0 only. | V | yes | Caption states both. |
| 23 | new | `analyse.py` summary | The SD type was not stated. | V | yes | Population SD; stated in code and paper. |

## Blocked or not done (optional or needs new data/GPU)
- **Shuffle permutation test.** Needs the cached embeddings, or a GPU run.
- **Positive control** with degraded audio or a non-saturated test (GPU).
- **Multi-site evaluation.** Needs new data.
- **Recording dates of the env set and flight overlap.** Kaggle check on the original metadata.
- **CNN last-epoch env AP.** Needs a rerun with logging.
- **Bibliography:** Isherwood 2026 full text (closed access; BEATs and dataset unconfirmed).
- **Optional listening check:** 30 segments in `results/env_errors_ast.csv`.
