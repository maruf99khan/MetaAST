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
