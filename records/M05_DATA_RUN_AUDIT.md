# Milestone M05 — Canonical Data & Existing-Run Audit

## 1. AeroSonicDB 3K Post-v1 Structure (Verified Directly from Saved Keyed Clips)
- **Total strictly post-v1 clips (`date > 2023-05-23`):** `7573` (duplicates in fold 1: `0`)
- **Date span:** `2023-11-14` to `2024-04-21` (**56 distinct dates** across **6 calendar months**, NOT 11 months)
- **Microphone-date confounding:** Mic 1 = `49` dates, Mic 2 = `7` dates (`2024-04-12, 2024-04-13, 2024-04-14, 2024-04-15, 2024-04-16, 2024-04-17, 2024-04-21`), **shared Mic-1/Mic-2 dates = `0`** (April 2024 Site-0 Mic-1 dates are only `2024-04-01, 2024-04-02`)
- **Class counts:** background `0`: `5140`, aircraft `1`: `2433`
- **Mic × Class:** Mic 1 = `{'0': 4078, '1': 1954}`, Mic 2 = `{'0': 1062, '1': 479}`
- **Location counts:** `{'0': 7430, '3': 29, '4': 94, '5': 20}`

## 2. Acoustic PSD v2 Verification (`2026-12-22_1136_q1_psd_v2`)
- SHA-256: `f0dabc92e4fbbbec4cf1ca8fde7d143a96d1408ee94855e5ee09aeda8f8e5b12`
- Audible band-share sums (`60–7500 Hz`): `{'mic1_bg': 1.0, 'mic1_ac': 1.0, 'mic2_bg': 1.0, 'mic2_ac': 1.0}` (all sum to 1.0: `True`)

## 3. Run Eligibility & Quarantine Audit
- Total runs in `records/runs/`: `347` | Quarantined in `void_runs.txt`: `9`

| Run ID | Plan v4 Status | Notes |
|---|---|---|
| `2026-12-21_2214_eval3k_cnn_s0` | `QUARANTINED_VOID` | Listed in records/void_runs.txt; blocked by metaast.registry |
| `2026-12-21_2235_eval3k_cnn_s0` | `ELIGIBLE_SUPERSEDED_BY_M07_FLOAT64` | Valid clip preds (float32); M07 adds lossless float64 + full-grid v1 + disjoint calibrators |
| `2026-12-21_2355_eval3k_ast_s0` | `ELIGIBLE_SUPERSEDED_BY_M07_FLOAT64` | Valid clip preds (float32); M07 adds lossless float64 + full-grid v1 + disjoint calibrators |
| `2026-12-22_0101_eval3k_probe_ast` | `ELIGIBLE_SUPERSEDED_BY_M07_FLOAT64` | Valid clip preds (float32); M07 adds lossless float64 + full-grid v1 + disjoint calibrators |
| `2026-12-22_0201_eval3k_probe_efficientat` | `ELIGIBLE_SUPERSEDED_BY_M07_FLOAT64` | Valid clip preds (float32); M07 adds lossless float64 + full-grid v1 + disjoint calibrators |
| `2026-12-22_0205_eval3k_probe_passt` | `ELIGIBLE_SUPERSEDED_BY_M07_FLOAT64` | Valid clip preds (float32); M07 adds lossless float64 + full-grid v1 + disjoint calibrators |
| `2026-12-22_0712_q1_3a_psd` | `QUARANTINED_VOID` | Listed in records/void_runs.txt; blocked by metaast.registry |
| `2026-12-22_0725_q1_3b_temp_scale_ast` | `HISTORICAL_CHECK` | Non-void historical Q1 run |
| `2026-12-22_0730_q1_3a_bench` | `PRIMARY_ELIGIBLE` | Valid control/benchmark run (latency/FP16, SR control, matched 16 kHz CNN, or disjoint SNR/stream) |
| `2026-12-22_0733_q1_3a_external` | `QUARANTINED_VOID` | Listed in records/void_runs.txt; blocked by metaast.registry |
| `2026-12-22_0818_q1_3a_cnn_sr_check` | `PRIMARY_ELIGIBLE` | Valid control/benchmark run (latency/FP16, SR control, matched 16 kHz CNN, or disjoint SNR/stream) |
| `2026-12-22_0820_q1_3a_external_v2` | `ELIGIBLE_WITH_FIELD_QUARANTINE` | Raw ESC-50/US8K eligible; *_zeroshot EM fields quarantined |
| `2026-12-22_0900_q1_3b_ft_efficientat` | `QUARANTINED_VOID` | Listed in records/void_runs.txt; blocked by metaast.registry |
| `2026-12-22_0913_q1_3a_snr_stream` | `QUARANTINED_VOID` | Listed in records/void_runs.txt; blocked by metaast.registry |
| `2026-12-22_0914_q1_3b_ft_efficientat_mictilt` | `QUARANTINED_VOID` | Listed in records/void_runs.txt; blocked by metaast.registry |
| `2026-12-22_0933_q1_3b_ft_ast_mictilt` | `QUARANTINED_VOID` | Listed in records/void_runs.txt; blocked by metaast.registry |
| `2026-12-22_1136_q1_psd_v2` | `PRIMARY_ELIGIBLE` | DC-removed linear-mean audible PSD v2; all band shares sum to 1.0 |
| `2026-12-22_1234_q1_3b_ft_efficientat_mictilt_v2` | `SUPPLEMENTARY_EXPLORATORY` | Block B valid T4 run (unmatched lp_ep=0 vs lp_ep=2); secondary exploratory evidence |
| `2026-12-22_1234_q1_3b_ft_efficientat_v2` | `SUPPLEMENTARY_EXPLORATORY` | Block B valid T4 run (unmatched lp_ep=0 vs lp_ep=2); secondary exploratory evidence |
| `2026-12-22_1258_q1_3b_cnn_16k_fair_v2` | `PRIMARY_ELIGIBLE` | Valid control/benchmark run (latency/FP16, SR control, matched 16 kHz CNN, or disjoint SNR/stream) |
| `2026-12-22_1258_q1_snr_v2` | `PRIMARY_ELIGIBLE` | Valid control/benchmark run (latency/FP16, SR control, matched 16 kHz CNN, or disjoint SNR/stream) |
