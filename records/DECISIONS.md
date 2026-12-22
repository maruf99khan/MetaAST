# Decisions

Each entry: date (Dhaka) — decision — why — evidence.

1. **2026-12-03 — Context fields for M2/FiLM/late fusion: mic, location, hour, month (weather pending).** Superseded by 7.
   Why: leakage audit gate passed (mean validation ROC-AUC 0.581 <= 0.70), so rule 6.4 removed nothing.
   Evidence: `runs/2026-12-02_2017_leakage_audit/files/results/audit_gate.json`. To be re-checked once
   ERA5 weather is joined.
2. **2026-12-03 — Use the Kaggle copy of AeroSonicDB (gray8ed) instead of downloading from Zenodo.**
   Why: Kaggle notebooks read it directly. Verified 2026-12-03: all 1,895 wavs, sample_meta.csv and
   environment_class_mappings.csv are byte-identical to Zenodo record 10215080 (v1.1.2), which is the
   version to cite. The playbook's record 8371595 is v1.1.1 with identical data files.
   Evidence: `runs/2026-12-02_2129_zenodo_verify/`.
3. **2026-12-03 — CNN baseline reproduction runs on GPU.** CPU took 16 min per fold; results are not
   expected to depend on the device beyond floating-point noise.
4. **2026-12-03 — CNN-MFCC reproduction accepted as matching the published baseline.**
   Why: all three metrics within one published std (largest gap env −0.62). The baseline code is used
   unchanged for the MetaAST-protocol CNN comparison. Evidence: `runs/2026-12-02_2109_cnn_published_gpu/`.
5. **2026-12-03 — Treat `date`/`time` as local Adelaide time (Australia/Adelaide, DST-aware) for the weather join.**
   Why: the README does not say; clips span 06:00–23:00 with none 00:00–05:59, matching the YPAD night
   curfew (23:00–06:00 local). Under UTC the gap would fall in local daytime. Evidence: hour table in
   `runs/2026-12-02_2129_zenodo_verify/log.txt`.
6. **2026-12-03 — Keep `hour` in the approved context fields (audit rule followed), but flag it as a risk.**
   Why: background clips were only recorded 06:00–17:59 while aircraft clips run to 23:00, so hour >= 18
   implies aircraft by collection design. The audit mean passed (0.581) but `hour`'s worst fold is 0.79
   and the context group's worst fold 0.84. Plan: report it, and run M2 without `hour` (time/sensor field
   ablation) as a robustness check.
7. **2026-12-03 — Final context fields for M2/FiLM/late fusion: mic, location, hour, month, temperature_2m,
   relative_humidity_2m, wind_speed_10m, wind_direction_10m, precipitation (all nine).**
   Why: audit with ERA5 weather joined (1895/1895 clips matched) passes the gate: context_C mean validation
   ROC-AUC 0.575 (worst fold 0.836) <= 0.70; rule 6.4 not triggered. Highest single fields: hour 0.628,
   wind_speed_10m 0.574. Evidence: Kaggle run `2026-12-02_2137_leakage_audit_weather` (results/audit_gate.json).
8. **2026-12-08 — Keep the official background labels despite possible aircraft in ~5 of 50 listened clips.**
   Why: single-listener, uncertain ("maybe"); relabelling would break comparability with the published baselines.
   Report as a limitation and inspect model scores on the flagged clips. Evidence: `records/listening_50_background.md`.
9. **2026-12-08 — Run AST 5-fold (seed 0) before resolving the shuffle-labels check.**
   Why: deadline pressure (code evaluation 2026-12-09); no leak found in code review. Shuffle repeat with seeds 1, 2
   stays open; if it fails, AST results are rerun. Evidence: FINDINGS.md shuffle entry.
10. **2026-12-09 — Add pretraining-only baselines (zero-shot AudioSet head, frozen linear probe) before more fine-tuning runs.**
    Why: the AST checkpoint's AudioSet labels include aircraft classes, so AST vs a scratch CNN mixes pretraining and fine-tuning.
    Primary zero-shot score fixed in advance: max sigmoid over the six AudioSet aircraft classes. Evidence: review 2026-12-09.
11. **2026-12-09 — Judge M2/FiLM/late fusion on folds and held-out (context present vs forced missing), not on the env set.**
    Why: the env recordings carry no date, time, mic or location, so context models see all fields missing there.
12. **2026-12-09 — Primary RQ1 statistic: paired block bootstrap on the env set (proposal 6.3).** The per-fold mean difference
    (+8.3, seed 0) is reported alongside; it is larger because the bootstrap scores the average of the five fold models,
    which helps the CNN more. CNN seeds 1, 2 run first so the corrected t-test is also valid.
13. **2026-12-09 — Add a data-efficiency curve (AST vs CNN on 10/25/50 % of training clips, seed 0, same clips for both).**
    Why: cheap, practical for noise monitoring with few labels, and gives a second finding beyond "pretrained wins".
    PaSST/EfficientAT move to optional.
14. **2026-12-09 — Deterministic GPU kernels for all runs from now on; record last-epoch scores.**
    Why: M2 gave different results on identical reruns (STATUS item 5), and the saturated validation fold makes early stopping
    nearly arbitrary (review flaw 4). The last-epoch env AP is reported only, never used to choose anything.
15. **2026-12-09 — Save seed-0 checkpoints of the final M1/M2/FiLM/late runs (fp16) and keep them as a Kaggle dataset.**
    Why: the proposal promises checkpoints of the final models; GitHub cannot hold them, Kaggle working storage holds ~20
    checkpoints. AST seed-0 checkpoints were not kept; rerun AST fold models with `--save_ckpt` only if they are needed.
16. **2026-12-11 — New paper framing after the literature review: "in-domain is solved, deployment is not".** The main
    method contribution becomes label-free site adaptation for continuous recordings, in three stages: (1) per-site
    threshold / prior estimation with prior-shift EM, (2) HMM temporal smoothing, (3) self-training on one time-half of
    each recording, scored on the other half. The organising claim: these work only because the pretrained model stays
    calibrated under the shift; the CNN is the control. RQ1/RQ3/RQ4 results stay as the empirical backbone.
    Why: the review (records/LITERATURE_REVIEW.md) found RQ1 and the metadata nulls confirmatory; the threshold-transfer
    result was the one finding with no prior equivalent, and stages 1-2 already give AST 53 -> 10 false alarms/h and env
    AP 95.63 -> 96.99 without labels.
17. **2026-12-11 — Metadata becomes an evaluation lens (audibility by altitude / MTOW / engine type, scripts/audibility.py)**
    alongside the negative input results, and M2 gets a positive control (a synthetic label-correlated field) so that
    "gates stay closed" can be told apart from "the gate cannot open".
18. **2026-12-11 — Fixes required by the review before writing:** optional label-shuffle permutation test on cached
    embeddings (the 13 shuffle runs used 1 epoch, so no early-stopping leak; see FINDINGS 2026-12-12); 5-fold (seed-averaged) corrected t-test next to the 15-pair one;
    equivalence intervals for all null results; both CNN baselines reported (published protocol 90.70, MetaAST protocol
    87.85); block-length sweep for the bootstrap; Isherwood & Shepherd (ICMLA 2026) full-text check before claiming "first".
19. **2026-12-12 — All remaining GPU work in one T4 x2 commit: `overnight.py` queues C (GPU 0) and D (GPU 1), ~9.5 h each.**
    Order = priority: AST self-training seeds 1, 2 (stage 3 needs 3 seeds) -> CNN self-training control, seeds 0-2
    (`cnn_baseline.py --selftrain`, same protocol, Adam lr 1e-4, variant `cnn_mfcc_st`) -> M2 positive control -> M1+M2
    (final configuration, seed 0) -> M1 lambda 0.1 / 1.0 (playbook week 3) -> M2 ablations (layers all / 0-3 / 4-7, all-token,
    field groups sensor / time / weather; playbook week 6), all seed 0 x 5 folds. Sweeps, ablations and the control are
    development runs: validation and test-fold scores only, never the held-out split or env set (proposal 6.1).
    **Positive control design:** `train.py --pos_control 0.9` adds a synthetic categorical field equal to the clip label on
    90 % of clips (fixed draw, seed 0, independent of fold and training seed), added after the audit gate, never in "all".
    Read-out: gate values tanh(alpha) and test-fold clip AP with context present vs forced missing. If the gates open and
    AP drops when the field is removed, "gates stay closed" for the real fields means the real fields carry no usable signal.
    PaSST / EfficientAT stay optional (DECISIONS 13) and are not in this batch.
    Same evening: T4 x2 stayed queued for over an hour, so the same 80 jobs were split for one GPU (P100) into queues P1
    (self-training seeds 1-2, CNN control, positive control, M1+M2; ~9 h) and P2 (lambda sweep, ablations; ~10 h).
20. **2026-12-13 — Report stage 3 as "consistent but borderline", the positive control as inconclusive, and close the GPU work.**
    AST self-training improves env AP in 14/15 runs (+1.38, corrected p = 0.078), the CNN control does not (8/15). The positive
    control did not open the gates (AST at the ceiling): reported as a limitation, not as proof that gates can or cannot open.
    No further GPU runs are planned; PaSST / EfficientAT remain optional and unrun. Next: write the paper (8-10 pages ACL).
21. **2026-12-13 — Add frozen zero-shot + linear-probe baselines for EfficientAT mn10_as and PaSST (queue E, ~0.6 GPU-h, gonzo's Kaggle only).**
    Why: the AST-vs-CNN gap is mostly pretraining (frozen AST probe 94.4 vs fine-tuned 95.6 vs CNN 87.9); two more AudioSet
    models show whether that holds for other architectures. Frozen probes only, not fine-tuned (playbook week 2 asks for fine-tuned
    5 folds; that stays optional). `zeroshot.py --backbone efficientat|passt`: 16 kHz windows resampled to 32 kHz, each model's own
    front-end and AudioSet head for the zero-shot score (aircraft classes 335-340), pooled embedding for the probe.
22. **2026-12-13 — Re-run AST seed 0 x 5 folds for learning curves only (queue F, ~45 min, gonzo's Kaggle).**
    The course guideline (Lab Manual, section 7) asks for training/validation loss and accuracy curves; the earlier runs logged
    only training loss and validation AP, and stopped early after ~6 epochs on a saturated validation fold. `train.py` now also
    logs per epoch: val_loss (same positive-weighted BCE as training, main head, over validation windows), train_acc (augmented
    crops, threshold 0.5) and val_acc (clips, threshold 0.5 on mean window probability). Queue F runs a fixed 15 epochs with
    early stopping off (`--patience 100`); analyse.py labels them `ast_curves` so they never enter the main tables. Figures only.
    The paper targets the course length (10-12 pages, ACL format) first; a shorter 8-page cut can be made later for a venue.
23. **2026-12-13 — Fixes from the paper gap audit (/mnt/project-files/reports/MetaAST paper gap audit.md), all on cached scores.**
    (a) **Training prior corrected to 0.5.** Every model is trained with a class-balanced loss, so its scores correspond to a 50 %
    aircraft prior, not the 33 % clip share that `metaast/adapt.py` used for EM and the HMM. `adapt.SOURCE_PRIOR = 0.5`;
    the old value stays as `LEGACY_SOURCE_PRIOR` because the recorded stage-3 runs built their pseudo-labels with it (stated in
    the paper; no GPU re-run). `deploy_threshold.py --prior` reproduces the old tables exactly with 0.3298.
    (b) **Stage 3 is described as what it is:** one model adapted on one time-half of all six recordings together, with labelled
    source batches mixed in 1:1 (pooled transductive self-training with source replay), not per-site and not source-free.
    (c) **The env set is a deployment test, not a cross-site test.** Dataset paper (arXiv 2311.06368, Table 3 and text): location 2
    covers only the first 30 min of environment hour 5 (= our recording 5, hours numbered from 1), 9.13 % of the set, mostly road
    traffic; the rest is the training site. Recording 5 is reported separately as the only off-site evidence.
    (d) **Calibration measured directly and label-shift baselines added** (`scripts/calibration.py`, results/calibration.md):
    ECE / Brier / NLL on source test-fold and env windows; BBSE, classify-and-count and Platt+EM next to EM. Source test-fold
    windows are the labelled source set because the CNN runs cache no validation windows.
    (e) **Stage 3 reporting:** seed-averaged df-4 test, per-recording table and the causal direction (adapt on first half, score
    second) added to results/selftrain.md. The adaptation settings were chosen while looking at the same six recordings; the
    paper says so and labels stage 3 exploratory.
24. **2026-12-14 — Merge audit fixes (PR #53) and run Queue G (15 AST stage-3 runs with `--st_prior 0.5`).**
    Why: reconcile both audits (records/AUDIT_REGISTER_2026-12-14.md), add frozen-probe calibration (`scripts/probe_deploy.py`),
    per-seed block bootstrap, pre-registered primary comparisons, and rerun AST stage-3 self-training with the class-balanced
    prior 0.5 so stages 1-3 use one consistent prior. Evidence: commit `607466d` and runs `ast_st05_env_s{0,1,2}_f{1..5}`.
25. **2026-12-15 — Adopt the prior-0.5 stage-3 rerun as the paper's main stage-3 result and finalize paper for submission.**
    Why: the 15 prior-0.5 runs (`results/selftrain.md`) give +0.88 AP raw (13/15, p = 0.285, 90 % CI [-0.52, +2.28]) and +0.46
    after the HMM (10/15, p = 0.531, 90 % CI [-0.80, +1.71]): a small, non-significant gain, largest on the off-site recording 5
    (+1.71). The earlier 0.33-prior runs (+1.38 raw, p = 0.078) stay as a one-sentence sensitivity check. Also added the
    corresponding author email (`c231226@ugrad.iiuc.ac.bd`), verified DOIs for `kaufman2012leakage`, `caruana1997multitask`,
    `vapnik2009lupi`, and sole author/DOI for `giladi2020adsb`, and updated run count (311) and compute (~61 GPU-h).
    Evidence: `results/selftrain.md`, `results/tables.md`, `records/runs.csv`.
26. **2026-12-22 — Plan B publication upgrade: Platt window-prior fix, CNN prior-0.5 + last-epoch control, and confirmatory external evaluation on AeroSonicDB 3K (post-v1.1.2).**
    Why: (a) Code audit caught that source test-fold windows are 78.37 % aircraft (5x longer aircraft clips) vs 20.05 % on
    soundscapes, inflating unadjusted Platt env ECE for AST to 12.85 %; prior-shifting Platt to 0.5 (6.45 %) and target EM
    prior (4.49 %) fixes the explanation while CNN remains broken (28.48–31.12 %). (b) `scripts/cnn_baseline.py` now records
    `st_prior = 0.5` and `last_epoch` env AP so Table 6 and audit F-08 are closed cleanly. (c) Zenodo 12775560 (AeroSonicDB 3K)
    provides 7,573 strictly post-v1 clips (date > 2023-05-23: 11 unseen months, 1,541 unseen PDM microcontroller mic clips,
    143 clips from unseen locations 3–5) for an untouched confirmatory test of calibration and frozen Stage-1 EM without tuning,
    plus a 1,000-permutation shuffle test on cached AST-512 embeddings (audit F-06). Target venue: *Applied Acoustics*
    (Elsevier, subscription $0, `elsarticle`), backup *Acoustics Australia* / *SIVP* (Springer, subscription $0).
    Evidence: `results/calibration.md`, `scripts/eval_asdb3k.py`, `tests/test_eval_asdb3k.py`, `tests/test_calibration.py`.
27. **2026-12-22 — Pre-registered Q1 Closer Top-5 experiments (Notebooks 3A and 3B) following Notebook 2's AeroSonicDB 3K discovery.**
    Why: Notebook 2 (`95afdf7`) closed audits F-06 (1,000-perm shuffle p=0.001, real AUC 0.9401, perm mean 0.4946) and F-08 (CNN last-epoch 92.67%, st_prior=0.5 -0.66 pp), confirmed massive CNN collapse on 7,573 post-v1 3K clips (81.71% Clip AP overall, 62.76% unseen sites), and uncovered an unexpected hardware-shift calibration drift: fine-tuned AST keeps 99.82% Clip AP on unseen PDM mic 2 while its Raw ECE rises to 8.06% (11.8 pp EM error), whereas frozen PaSST (2.61% ECE, 3.0 pp) and 5M EfficientAT (5.32% ECE, 5.1 pp) hold calibration. To resolve all remaining Q1 reviewer objections without cherry-picking (every run reported regardless of outcome), we pre-register 5 follow-up studies:
    (1) Cross-continent zero-retraining eval on ESC-50 (global Freesound, 2.0% airplane prior) and UrbanSound8K (8,732 NYC street-noise clips, 0% aircraft false-alarm test);
    (2) Symmetric 3-backbone fine-tuning (EfficientAT 5M + PaSST 5 folds) + physical Welch PSD frequency-response diagnosis of mic 1 vs mic 2;
    (3) Label-free-on-target hardware calibration fixes: post-hoc source Temperature Scaling vs physics-motivated Mic-Tilt EQ + Band-Limiting augmentation & LP-FT during fine-tuning;
    (4) Controlled RMS SNR curve (+10 to -10 dB mixing held-out aircraft with off-site traffic) + explicitly labeled semi-synthetic 1-h continuous multi-site HMM stress test (unseen 3K mic 2 / loc 3-5 flyovers spliced into off-site/NYC background at 10% and 20% priors);
    (5) Edge deployment latency/RTF/RAM/FP16 benchmark across CNN-MFCC (40k), EfficientAT (5M), AST (86M), and PaSST (86M).
    Execution: Notebook 3A (`scripts/eval_q1_3a.py`, zero-retraining: #1, #2a PSD, #4, #5) and Notebook 3B (training: #2b, #3).
28. **2026-12-22 — Locked Q1 *Applied Acoustics* Manuscript Architecture (Grilling Rounds 1–2, Q1–Q10).**
    All 10 structural/methodological decisions locked before finalizing the manuscript:
    (Q1) Single sharp spine: Calibration Under Deployment and Hardware Shift (~75% of paper); tightened title removing metadata over-emphasis; ADS-B metadata fusion compressed into one ~1-page subsection (ablations moved to Supplementary Material).
    (Q2) Proposed deployment method is a clean 2-stage zero-weight-update pipeline (Stage 1 Prior-Shift EM -> Stage 2 HMM-6); Stage-3 self-training removed from `fig_method.tex` and kept strictly as a 1-paragraph negative check.
    (Q3) Pre-empt AeroSonicDB 3K 60% model-assisted background curation caveat with 3-part defense (v1 CNN still collapses to 81.7%; paired with 100% human-labeled ESC-50 & UrbanSound8K; disclosed explicitly in Limitations).
    (Q4) Main paper strictly budgeted to 12–14 pages (6 tables, 6–7 pure-vector figures); secondary tables/ablations/audit register moved to `paper_journal/supplementary.tex`.
    (Q5) Solo author for now (`Maruf Khan`); target *Applied Acoustics* (Elsevier, Q1, $0) first, pre-committed fallback *Acoustics Australia* / *SIVP* (Springer, Q2/Q3, $0).
    (Q6) Outcome-neutral rule locked for Notebook 3B: zero post-hoc tuning on 3K; report Branch A (fix works: >=2 pp mic-2 ECE drop with <=0.5 pp v1 AP cost) or Branch B (frozen multi-domain probes still beat augmented fine-tuning) honestly.
    (Q7) Semi-synthetic 1-h streams strictly bounded as a controlled EM/HMM stress test with explicit splice-boundary disclosure.
    (Q8) Added 2-min 16 kHz-vs-22.05 kHz CNN-MFCC resampling sanity control (`cnn_sr_check`) to verify 3K CNN collapse is not a resampling artifact.
    (Q9) Bridge acoustics engineering and ML vocabulary throughout (operational FA/h, FNR@5%FPR, Hz, dB/octave, RTF alongside AP/ECE).
    (Q10) Keep `main` branch untouched for university course submission; publish clean journal release `applied-acoustics-v1` with pure-vector TikZ Graphical Abstract (`paper_journal/fig_graphical_abstract.tex`).
29. **2026-12-22 — Three-layer zero-tolerance pre-flight verification gate and modular clean rerun plan (`q1_*_v2`).**
    Why: Independent adversarial code review caught 5 Critical + 1 High + 6 Medium bugs in the initial 3A/3B scripts before full completion:
    (1) LP-FT checkpoint-lock bug (`train_q1_3b.py`: LP warmup epochs hitting 99.8–100% AP locked out FT epochs + active backbone Dropout/BN during LP);
    (2) `ft_passt` FP32-locked forward & 5-fold GPU retention causing OOM/~9.5 h runtime + unscaled 10-s `s_patchout_t=40` on 5-s clips;
    (3) `ft_efficientat*` default 10-s `AugmentMelSTFT` SpecAugment/freq-warping corrupting MobileNetV3 BatchNorm2d stats + under-converged Fold 5 (`bs=32, ep=18`);
    (4) Q8 `cnn_sr_check` (`f8f2159`) proved 16 kHz→22.05 kHz resampling drops 22.05 kHz CNN AP by `-10.51 pp`, requiring matched 16 kHz `cnn_16k_fair` with identical 5-s waveform-crop framing + `last_epoch` diagnostic;
    (5) Physical PSD (`79259b9`) normalized by raw RMS before DC removal (dragging all 3 bands negative on PDM mic 2) and averaged log-dB without linear-mean conservation;
    (6) `record.py --push` silently discarded non-zero push exit codes; SNR Part-A sampled `offsite_bg` with replacement; Part-B spliced raw clips without uniform event scaling; zero-shot AudioSet heads ran invalid `prior_src=0.5` EM; `parse_fold_checkpoints` used lexicographic sort; checkpoint saving cast BN stats to FP16.
    Enforcement: Every patch is now gated by (Layer 1) 53/53 mathematical & invariant unit tests, (Layer 2) independent adversarial `reviewer` audit (`VERDICT: pass`, 0 Critical / 0 High / 0 Medium across all 6 axes), and (Layer 3) a 60-second real-GPU `--smoke_test` gate testing all 5 architectures at production batch sizes (`bs_ast=16, bs_eff=16, bs_passt=12`) before running 4 small modular Kaggle blocks (Block A ~20m, B ~35m, C ~45m, D ~45m).
    Evidence: `scripts/record.py`, `scripts/eval_q1_3a.py`, `scripts/train_q1_3b.py`, `tests/test_eval_q1_3a.py`, `tests/test_train_q1_3b.py`.
30. **2026-12-22 — Adopted Combined Final Execution Plan v4 (14 Milestones, M01–M14) reconciling Decisions 26–29 with independent local audit.**
    Why: Independent replay audit (`MetaAST_REVIEW.md` / `MetaAST_existing_data_review.md`, cross-verified against live `records/runs/` at `4275aa4`) revealed five non-negotiable scientific corrections:
    (1) **Calendar & mic confounding:** The 7,573 post-v1 3K clips span **56 distinct dates from 2023-11-14 to 2024-04-21 (6 calendar months, not 11)**, with 49 Mic-1 dates, 7 Mic-2 dates (all April 2024), and **0 shared dates** — causal physical-hardware and 1 kHz MCU clock attribution is withdrawn; differences are reported as recording-condition / microphone-group divergence.
    (2) **EM negative counterexample & v1 operating tradeoff:** On Mic 2, EM yields higher mean absolute window-share error than simple threshold counting (`CC`) across all 5 systems (`AST: 11.81 vs 5.69 pp`, `PaSST: 2.97 vs 2.19 pp`, `EffAT: 5.15 vs 3.33 pp`, `AST probe: 9.01 vs 5.71 pp`, `CNN: 41.95 vs 18.14 pp`) and raises FPR on all 5. On v1 continuous recordings, fixed-0.5 vs EM reduces AST FP windows/scored hour `13.27 -> 5.43` while increasing FNR `11.54% -> 15.97%` (kept strictly separate from the earlier validation-threshold `53 -> 5` baseline, and windows are never called alarm events).
    (3) **Unit alignment & decomposition:** Report clip-level AP, Brier, NLL, ECE, and reliability plots on matched units (AST clip ECE `4.07% -> 13.06%`), alongside the two **separate, non-additive** decompositions (97.6% standardized background Brier contribution at 32% mix; 28.4% raw inter-fit variance across 5 AST models) and the 5-fit same-architecture AST probability-mean ensemble baseline.
    (4) **v1 full-grid inference & saturation:** Re-infer all 4,320 nominal 5-s v1 windows chronologically before masking the 519 excluded positions (eliminating 125 bridged time gaps up to 50 s), and report `metaast/adapt.py` 6/7 stationary-mass saturation counts.
    (5) **Prior exposure & exploratory status:** All 3K analyses informed by already-observed 3K results (including Decision 27 follow-ups) are explicitly labeled exploratory on 3K rather than untouched independent confirmation. Decision 28 Q6 thresholds (`>=2.0 pp` mic-2 ECE gain, `<=0.5 pp` v1 AP cost) remain locked, evaluated separately against (a) historical seed-0 AST and (b) matched plain LP-FT AST.
    Scope & Experiment Allocation (existing recordings only; no airport visit or new collection):
    - **MUST-RUN:** Corrected full-grid v1 replay + 3K keyed prediction export (`M07`), reliability/instability analysis (`M08`), equal-duration/duration-only & filter/gain/bandwidth controls (`M09`), controlled disjoint prior-shift + BBSE comparison (`M10`), full-grid real v1 monitoring cost curves (`M11`), matched plain vs tilt AST 5 folds seed 0 + optional 2nd seed within 15 h GPU ceiling (`M12`), and 100-clip single-author blinded listening audit (35 Mic1-bg, 35 Mic2-bg, 15 Mic1-ac, 15 Mic2-ac) + analytical label-flip sensitivity bounds (`M06`).
    - **REUSE / SUPPLEMENT:** `q1_psd_v2` (`4275aa4`, with `10*log10` band-share contrasts + per-clip site/date check), in-flight Kaggle `metaast-q1-block-a` (`cnn_16k_fair_v2` + `snr_v2`, subject to M05 verification), in-flight `metaast-q1-block-b` (`ft_efficientat*`, supplementary unless matched), prior valid ADS-B & Stage-3 results (supplementary).
    - **CUT:** PaSST fine-tuning (frozen probe retained), extra synthetic streams, new ESC-50/US8K broad-transfer evaluations, edge-deployment claims.
    - **Reconciliation of Decision 29:** PaSST training batch 8 (commit `4f34883`) is noted as superseded by the PaSST-FT cut; full `pytest` (including `tests/test_record.py` Windows fixes) replaces the 53-test subset as the M02 green gate; v3's 51-row `check_handoff.py` ledger is retired in favor of the lightweight 14-milestone tracker in `STATUS.md`.
    Evidence: `STATUS.md`, `records/void_runs.txt`, `C:\dev\MetaAST\MetaAST_Antigravity_Handoff.zip`.
