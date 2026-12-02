#!/usr/bin/env python
"""Metadata leakage audit for AeroSonicDB (CPU only). Gates all GPU runs.

Usage (Kaggle CPU notebook or laptop):

    python scripts/leakage_audit.py \
        --meta /kaggle/input/aerosonicdb-v112/sample_meta.csv \
        [--weather /kaggle/input/aerosonicdb-weather/weather.csv] \
        --out results

Writes
    results/leakage_audit.csv        one row per feature group (paper table)
    results/leakage_audit_folds.csv  per fold and seed
    results/audit_gate.json          gate decision, approved context fields,
                                     split checks, hex_id overlap

Exit code 0 when the gate passes (possibly after rule 6.4), 1 when it does not,
2 when the split checks or the A/B wiring check fail. train.py should refuse
context variants unless audit_gate.json says passed and lists the fields.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaast import audit as A  # noqa: E402
from metaast import fields as F  # noqa: E402


def join_weather(df: pd.DataFrame, path: str) -> pd.DataFrame:
    w = F.normalise_columns(pd.read_csv(path))
    missing = [c for c in F.WEATHER_KEYS + F.WEATHER_FIELDS if c not in w.columns]
    if missing:
        raise SystemExit(f"weather file is missing columns: {missing}")
    w = w[F.WEATHER_KEYS + F.WEATHER_FIELDS].copy()
    w["location"] = w["location"].astype(str)
    w["date"] = pd.to_datetime(w["date"]).dt.strftime("%Y-%m-%d")
    w["hour"] = w["hour"].astype(int)
    left = df.copy()
    left["_loc"] = left["location"].astype(str)
    out = left.merge(w.rename(columns={"location": "_loc"}), on=["_loc", "date", "hour"],
                     how="left", validate="many_to_one").drop(columns="_loc")
    n_miss = int(out[F.WEATHER_FIELDS[0]].isna().sum())
    print(f"weather joined: {len(out) - n_miss}/{len(out)} clips matched")
    return out


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=Path(__file__).resolve().parents[1],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="sample_meta.csv")
    ap.add_argument("--weather", help="weather.csv from scripts/fetch_weather.py (optional)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--context", help="comma-separated context fields to audit "
                    "(default: mic,location,hour,month + weather if joined)")
    args = ap.parse_args(argv)

    df = F.load_meta(args.meta)
    print(f"loaded {len(df)} clips; columns: {', '.join(df.columns)}")
    expected = set(F.CLASS_A + ["filename", "class", "train_test", "fold", "session",
                                "location", "mic", "date", "time", "offset", "duration",
                                "file_length"])
    absent = sorted(expected - set(df.columns))
    if absent:
        print(f"NOTE: expected columns not found (skipped in the audit): {absent}")

    if args.weather:
        df = join_weather(df, args.weather)

    context = args.context.split(",") if args.context else None
    seeds = [int(s) for s in args.seeds.split(",")]

    checks = A.split_checks(df)
    res = A.run_audit(df, seeds=seeds, context_fields=context)

    os.makedirs(args.out, exist_ok=True)
    res.summary.to_csv(os.path.join(args.out, "leakage_audit.csv"), index=False, float_format="%.4f")
    res.per_fold.to_csv(os.path.join(args.out, "leakage_audit_folds.csv"), index=False, float_format="%.4f")
    gate = dict(res.gate, split_checks=checks, meta=os.path.abspath(args.meta),
                weather=bool(args.weather), commit=_git_commit())
    with open(os.path.join(args.out, "audit_gate.json"), "w") as fh:
        json.dump(gate, fh, indent=2, default=str)

    with pd.option_context("display.width", 200, "display.max_colwidth", 50):
        print(res.summary[["group", "class", "val_roc_auc", "test_roc_auc", "test_ap", "verdict"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(f"hex_ids in more than one fold/split: {checks.get('hex_ids_in_multiple_buckets')}"
          f" of {checks.get('hex_ids_aircraft')}")
    print(f"context gate: {'PASS' if res.gate.get('passed') else 'FAIL'}; "
          f"approved fields: {res.gate.get('approved_context_fields')}")

    if checks["hard_failures"] or not res.gate.get("wiring_ok"):
        print(f"STOP: split checks {checks['hard_failures']}, wiring_ok={res.gate.get('wiring_ok')}")
        return 2
    return 0 if res.gate.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
