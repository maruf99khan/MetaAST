#!/usr/bin/env python
"""Milestone M11: Real Continuous Monitoring Consequences on AeroSonicDB v1.1.2 (6 One-Hour Recordings).

Consumes lossless float64 full-grid 4,320-window v1 predictions from M07/M12 and computes:
  1. Blind full-grid chronological evaluation (infer first on all 4,320 windows, mask 519 ignored windows last)
     for raw 0.5, EM, median-5, offline HMM-6, and strictly causal forward-only HMM-6.
  2. Exact FP windows per scored hour (pooled & recording-mean), FNR, F1, AP, Brier, NLL.
  3. HMM stationary-mass saturation (> 6/7) and prior-clamp counts.
  4. Cost-ratio operating curves C(lambda) = FP_rate + lambda * FN_rate across lambda in {0.25, 0.5, 1, 2, 5, 10}.
  5. Leave-One-Recording-Out (LORO) sensitivity across all 6 recordings (including LORO causal prior transfer).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metaast import adapt, envset  # noqa: E402

COST_LAMBDAS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0)


def analyze_v1_fullgrid(v1_preds_path: Path, system_name: str) -> dict:
    df = pd.read_csv(v1_preds_path, dtype={"filename": str})
    folds = sorted(int(f) for f in df["fold"].unique())
    recs = sorted(df["filename"].unique().tolist())

    fold_evals = []
    for fid in folds:
        sub = df[df["fold"] == fid].copy()
        fold_evals.append(envset.evaluate_env_adaptation(sub, prior_src=adapt.SOURCE_PRIOR, event_windows=6.0))

    # Also evaluate 5-fold probability-mean ensemble on full 4,320-window grid
    ens_df = (
        df.groupby(["filename", "window_start"], as_index=False)
        .agg(label=("label", "first"), score=("score", "mean"))
    )
    ens_eval = envset.evaluate_env_adaptation(ens_df, prior_src=adapt.SOURCE_PRIOR, event_windows=6.0)

    # Aggregate pooled metrics across folds
    methods = ("raw_05", "em", "median", "hmm_offline", "hmm_causal")
    agg_pooled = {}
    cost_curves = {}
    for m in methods:
        agg_pooled[m] = {}
        for k in ("ap", "brier", "nll", "fp_win_per_scored_h_pooled", "fp_win_per_scored_h_rec_mean",
                  "fnr_pooled", "fnr_rec_mean", "f1_pooled"):
            vals = [fe["pooled"][m][k] for fe in fold_evals]
            agg_pooled[m][k] = {"mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals, ddof=0))}

        fpr_vals = [
            float(np.nanmean([r[m]["fpr"] for r in fe["per_recording"].values()]))
            for fe in fold_evals
        ]
        fnr_vals = [fe["pooled"][m]["fnr_rec_mean"] for fe in fold_evals]
        cost_curves[m] = {
            f"{lam:.2f}": {
                "mean": float(np.mean([fp + lam * fn for fp, fn in zip(fpr_vals, fnr_vals)])),
                "sd": float(np.std([fp + lam * fn for fp, fn in zip(fpr_vals, fnr_vals)], ddof=0)),
            }
            for lam in COST_LAMBDAS
        }

    # Leave-One-Recording-Out (LORO) sensitivity on the 5-fit ensemble + LORO causal prior transfer
    loro = {}
    for held_rec in recs:
        train_recs = ens_df[ens_df["filename"] != held_rec]
        held_df = ens_df[ens_df["filename"] == held_rec]
        _, loro_pi = adapt.em_prior(train_recs["score"].to_numpy(dtype=np.float64), prior_src=adapt.SOURCE_PRIOR)
        ev_held = envset.evaluate_env_adaptation(
            held_df, prior_src=adapt.SOURCE_PRIOR, event_windows=6.0, causal_prior=float(loro_pi)
        )
        ev_rem5 = envset.evaluate_env_adaptation(train_recs, prior_src=adapt.SOURCE_PRIOR, event_windows=6.0)
        loro[held_rec] = {
            "loro_transferred_prior": float(loro_pi),
            "held_rec_causal_hmm": ev_held["pooled"]["hmm_causal"],
            "held_rec_raw_05": ev_held["pooled"]["raw_05"],
            "remaining_5recs_pooled_raw_05": ev_rem5["pooled"]["raw_05"],
            "remaining_5recs_pooled_em": ev_rem5["pooled"]["em"],
            "remaining_5recs_pooled_hmm_offline": ev_rem5["pooled"]["hmm_offline"],
        }

    return {
        "system": system_name,
        "n_folds": len(folds),
        "n_total_windows": int(ens_eval["n_total_windows"]),
        "n_scored_windows": int(ens_eval["n_scored_windows"]),
        "n_ignored_windows": int(ens_eval["n_ignored_windows"]),
        "hmm_offline_clamped_total_across_folds": int(sum(fe["hmm_clamped_count"] for fe in fold_evals)),
        "hmm_offline_saturated_total_across_folds": int(sum(fe["hmm_saturated_count"] for fe in fold_evals)),
        "per_fold_aggregate": agg_pooled,
        "cost_curves_rec_mean": cost_curves,
        "ensemble_5fit_fullgrid": ens_eval,
        "loro_sensitivity": loro,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    v1_files = sorted(in_dir.rglob("*_v1_fullgrid_preds.csv"))
    v1_files = [p for p in v1_files if "zeroshot" not in p.name]
    if not v1_files:
        raise FileNotFoundError(f"No *_v1_fullgrid_preds.csv found under {in_dir}")

    all_res = {}
    md = [
        "# Milestone M11 — Real Continuous Monitoring Consequences (Full-Grid 4,320 Windows, Infer-First Mask-Last)",
        "",
        "| System | Method | AP % | FP win/scored h (pooled) | FP win/scored h (rec-mean) | FNR % (pooled) | F1 % | Brier | HMM Sat (of 5×6) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vf in v1_files:
        sname = vf.name.replace("_v1_fullgrid_preds.csv", "")
        res = analyze_v1_fullgrid(vf, sname)
        all_res[sname] = res
        sat = res["hmm_offline_saturated_total_across_folds"]
        for m in ("raw_05", "em", "median", "hmm_offline", "hmm_causal"):
            a = res["per_fold_aggregate"][m]
            md.append(
                f"| `{sname}` | `{m}` | {100*a['ap']['mean']:.2f} ± {100*a['ap']['sd']:.2f} | "
                f"{a['fp_win_per_scored_h_pooled']['mean']:.2f} | "
                f"{a['fp_win_per_scored_h_rec_mean']['mean']:.2f} | "
                f"{100*a['fnr_pooled']['mean']:.2f} | "
                f"{100*a['f1_pooled']['mean']:.2f} | "
                f"{a['brier']['mean']:.4f} | "
                f"{sat if m == 'hmm_offline' else '-'} |"
            )

    (out_dir / "m11_monitoring.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    (out_dir / "m11_monitoring.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
