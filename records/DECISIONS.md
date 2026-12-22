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
