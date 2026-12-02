# Decisions

Each entry: date (Dhaka) — decision — why — evidence.

1. **2026-12-03 — Context fields for M2/FiLM/late fusion: mic, location, hour, month (weather pending).**
   Why: leakage audit gate passed (mean validation ROC-AUC 0.581 <= 0.70), so rule 6.4 removed nothing.
   Evidence: `runs/2026-12-02_2017_leakage_audit/files/results/audit_gate.json`. To be re-checked once
   ERA5 weather is joined.
2. **2026-12-03 — Use the Kaggle copy of AeroSonicDB (gray8ed) instead of downloading from Zenodo.**
   Why: Kaggle notebooks read it directly. Same 1,895 clips and 30 columns as the authors' description.
   Open: confirm it is v1.1.2 (Zenodo record number still unconfirmed).
3. **2026-12-03 — CNN baseline reproduction runs on GPU.** CPU took 16 min per fold; results are not
   expected to depend on the device beyond floating-point noise.
4. **2026-12-03 — CNN-MFCC reproduction accepted as matching the published baseline.**
   Why: all three metrics within one published std (largest gap env −0.62). The baseline code is used
   unchanged for the MetaAST-protocol CNN comparison. Evidence: `runs/2026-12-02_2109_cnn_published_gpu/`.
