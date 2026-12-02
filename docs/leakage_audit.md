# Week 1: data prep and leakage audit (CPU only)

All three scripts run on a Kaggle CPU notebook. Run them in this order; the
audit gates every GPU run.

```bash
D=/kaggle/input/aerosonicdb-v112
# 1. Leakage audit (about 30 s). Exit 0 = gate passed, 1 = context gate failed, 2 = split/wiring problem
python scripts/leakage_audit.py --meta $D/sample_meta.csv --out results

# 2. 16 kHz audio for AST (save /kaggle/working/wav16k as dataset aerosonicdb-wav16k)
python scripts/prepare_audio.py --meta $D/sample_meta.csv --audio_dir $D/audio \
    --out /kaggle/working/wav16k --workers 4

# 3. Weather (internet ON; save weather.csv as dataset aerosonicdb-weather)
python scripts/fetch_weather.py --meta $D/sample_meta.csv --locations $D/locations.json \
    --out /kaggle/working/weather.csv

# 4. Re-run the audit with weather joined, which is the version that gates M2
python scripts/leakage_audit.py --meta $D/sample_meta.csv \
    --weather /kaggle/working/weather.csv --out results
```

## What the audit does

Each feature group alone is fed to a small classifier (logistic regression for
duration-only, a 32-unit MLP otherwise) on the official folds: fold k is test,
fold k+1 is validation, the other three train. Only `train_test == "train"`
rows are used; the held-out test split is never touched. Default 3 seeds.

| Group | Class | Expected |
|---|---|---|
| duration_only, artefacts_all_B | B | ROC-AUC near 1.0 (proves the audit is wired) |
| aircraft_fields_A | A | ROC-AUC near 1.0 |
| context_C (mic, location, hour, month, weather) | C | low; **gate: mean validation ROC-AUC <= 0.70** |
| sensor_C, time_C, weather_C, field_* | C | low; used to rank culprits |

If `context_C` exceeds 0.70, rule 6.4 is applied automatically: the single
field with the highest validation ROC-AUC is removed and the group re-run,
until it passes. Every step is kept in the table, so both versions are
reported.

## Outputs

- `results/leakage_audit.csv`: the paper's audit table (group, class, fields, ROC-AUC, AP, verdict)
- `results/leakage_audit_folds.csv`: per fold and seed
- `results/audit_gate.json`: `passed`, `approved_context_fields` (the only
  fields M2/FiLM/late fusion may use), rule 6.4 history, and split checks:
  session overlap, duplicate filenames, clips shorter than 5 s, test dates
  after train dates, and hex_id overlap across folds.

## Facts taken from the dataset authors' code (github.com/aerosonicdb/AeroSonicDB-YPAD0523)

- Raw header includes `train-test`, `fold`, `filename`, `date` (YYYY-MM-DD),
  `time` (HH-MM-SS), `location`, `mic`, `class` (0/1), `subclass`, `offset`,
  `duration`, and the aircraft fields; 30 columns in total.
- Audio lives at `audio/{class}/{filename}`; the labelled region is
  `[offset, offset + duration]`.
- Background rows have `0` (not NaN) in `altitude` and `mtow`, and filenames
  start with the hex id (`000000` for background), so the filename alone
  leaks the label (Class B, `filename_hex`).
- The published MFCC baseline zero-pads the last partial 5-s segment of each
  clip, i.e. the padding shortcut the proposal removes.

## Assumptions to confirm on real data

- Column names `session` and `hex_id` (listed in the proposal, not visible in
  the authors' printout). The audit skips missing columns and prints a note.
- The `fold` value on test-split rows (anything non-numeric is fine).
- `--timezone Australia/Adelaide` in fetch_weather.py: the README must say
  whether date/time are local or UTC.
- `locations.json` structure; if it is not parsed, pass `--coords`.
- `--model era5` asks Open-Meteo for pure ERA5; use `--model ""` for its default blend.
- The gate uses the mean validation ROC-AUC over the 5 folds (the worst fold is also reported).
