#!/usr/bin/env python
"""Milestone M08: Full Reliability, Calibration & Inter-Fit Instability Analysis.

Consumes lossless float64 keyed 3K window predictions + disjoint source-fold calibrators from M07
(or matched M12 arms) and computes:
  1. Matched-unit Clip AP, Clip Brier, Clip NLL, Clip ECE (10/15/20 equal-mass bins), plus Window metrics.
  2. Reliability curve bin coordinates (15 equal-mass bins) for Mic 1 vs Mic 2.
  3. Standardized Brier class decomposition (background vs aircraft contribution across 5/20/32/50% shares).
  4. Exact inter-fit Brier variance decomposition across the 5 same-architecture fold models + 5-fit
     probability-mean ensemble metrics (kept strictly separate from standardized Brier class share!).
  5. Disjoint source-fold calibration comparison: raw vs temperature vs platt (applied offline to raw logits).
  6. Date / site / hour stratification & Leave-One-Date-Out (LODO) sensitivity.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metaast import calibration_fit, scorer  # noqa: E402

FNAME_RE = re.compile(r"^(?P<hex>[^_]+)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<hour>\d{2})-[\d-]+_(?P<loc>\d+)_(?P<mic>\d+)\.wav$")


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> list[dict]:
    """Deterministic tie-grouped equal-mass reliability bin coordinates."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    uniq_p, inv = np.unique(p, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    mean_y = np.bincount(inv, weights=y) / counts
    p_s = np.repeat(uniq_p, counts.astype(int))
    y_s = np.repeat(mean_y, counts.astype(int))
    bins = np.array_split(np.arange(len(y_s)), min(int(n_bins), len(y_s)))
    out = []
    for bi, idx in enumerate(bins):
        if len(idx) == 0:
            continue
        out.append({
            "bin": bi,
            "n": int(len(idx)),
            "mean_pred": float(p_s[idx].mean()),
            "emp_freq": float(y_s[idx].mean()),
            "abs_gap": float(abs(p_s[idx].mean() - y_s[idx].mean())),
        })
    return out


def parse_meta_from_filenames(fnames: pd.Series) -> pd.DataFrame:
    ext = fnames.astype(str).str.extract(FNAME_RE)
    if ext.isna().any().any():
        bad = fnames[ext.isna().any(axis=1)].head(5).tolist()
        raise ValueError(f"Unparsed 3K filenames: {bad}")
    return ext


def analyze_system(win_preds_path: Path, calibrators_path: Path | None, system_name: str) -> dict:
    """Run complete M08 reliability & instability suite for one 5-fold system."""
    wdf = pd.read_csv(win_preds_path, dtype={"filename": str})
    cals = calibration_fit.load_calibrator(calibrators_path) if (calibrators_path and calibrators_path.is_file()) else None
    folds = sorted(int(f) for f in wdf["fold"].unique())

    # Apply raw, disjoint-temperature, and disjoint-platt offline on exact float64 logits
    cal_methods = ["raw"]
    if cals and "logit" in wdf.columns:
        cal_methods.extend(["temperature", "platt"])

    results_by_cal: dict[str, dict] = {}
    for method in cal_methods:
        if method == "raw":
            w_scores = wdf["score"].to_numpy(dtype=np.float64)
        else:
            w_scores = np.empty(len(wdf), dtype=np.float64)
            for fid in folds:
                m = (wdf["fold"].to_numpy(dtype=int) == fid)
                w_scores[m] = calibration_fit.apply_calibrator(
                    wdf.loc[m, "logit"].to_numpy(dtype=np.float64), cals[f"fold_{fid}"], method
                )
        wtmp = wdf[["filename", "window_start", "label", "fold"]].copy()
        wtmp["p"] = w_scores

        # Aggregate clip mean score per (fold, filename)
        cdf = wtmp.groupby(["fold", "filename"], as_index=False).agg(label=("label", "first"), p=("p", "mean"))
        meta_c = parse_meta_from_filenames(cdf["filename"])
        cdf = pd.concat([cdf.reset_index(drop=True), meta_c.reset_index(drop=True)], axis=1)

        meta_w = parse_meta_from_filenames(wtmp["filename"])
        wtmp = pd.concat([wtmp.reset_index(drop=True), meta_w.reset_index(drop=True)], axis=1)

        slices = {
            "all_postv1": lambda d: np.ones(len(d), dtype=bool),
            "mic1": lambda d: (d["mic"] == "1").to_numpy(),
            "mic2": lambda d: (d["mic"] == "2").to_numpy(),
            "loc0": lambda d: (d["loc"] == "0").to_numpy(),
            "loc345": lambda d: d["loc"].isin(["3", "4", "5"]).to_numpy(),
        }

        slice_out = {}
        for sname, mask_fn in slices.items():
            fold_clip_metrics = []
            fold_win_metrics = []
            clip_mat = []
            y_ref = None
            fnames_ref = None
            for fid in folds:
                sub_c = cdf[(cdf["fold"] == fid) & mask_fn(cdf)].sort_values("filename", kind="mergesort")
                sub_w = wtmp[(wtmp["fold"] == fid) & mask_fn(wtmp)]
                yc = sub_c["label"].to_numpy(dtype=int)
                pc = sub_c["p"].to_numpy(dtype=np.float64)
                yw = sub_w["label"].to_numpy(dtype=int)
                pw = sub_w["p"].to_numpy(dtype=np.float64)
                fold_clip_metrics.append(scorer.score_binary_unit(yc, pc))
                fold_win_metrics.append(scorer.score_binary_unit(yw, pw))
                clip_mat.append(pc)
                if y_ref is None:
                    y_ref = yc
                    fnames_ref = sub_c["filename"].to_numpy()
                else:
                    assert np.array_equal(fnames_ref, sub_c["filename"].to_numpy())

            S = np.vstack(clip_mat)  # (K, N)
            if y_ref is None or len(y_ref) == 0:
                slice_out[sname] = {"valid": False, "n_clips": 0}
                continue
            ens_p = S.mean(axis=0)
            ens_clip = scorer.score_binary_unit(y_ref, ens_p)
            vdec = scorer.interfit_variance_decomposition(y_ref, S)

            def _agg(m_list: list[dict], key: str) -> dict:
                arr = np.array([m[key] for m in m_list], dtype=np.float64)
                return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=0)), "min": float(arr.min()), "max": float(arr.max())}

            def _agg_op(m_list: list[dict], opk: str, mk: str) -> dict:
                arr = np.array([m[opk][mk] for m in m_list], dtype=np.float64)
                return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=0)), "min": float(arr.min()), "max": float(arr.max())}

            slice_out[sname] = {
                "n_clips": int(len(y_ref)),
                "clip_per_fold": {
                    k: _agg(fold_clip_metrics, k)
                    for k in ("ap", "roc_auc", "brier", "nll", "ece", "cc_share_abs_err", "mean_p_share_abs_err", "em_share_abs_err")
                },
                "clip_ece_by_bins": {
                    b: {
                        "mean": float(np.mean([m["ece_by_bins"][b] for m in fold_clip_metrics])),
                        "sd": float(np.std([m["ece_by_bins"][b] for m in fold_clip_metrics], ddof=0)),
                    }
                    for b in ("10", "15", "20")
                },
                "clip_op_05": {mk: _agg_op(fold_clip_metrics, "op_05", mk) for mk in ("fpr", "fnr", "f1")},
                "clip_op_em": {mk: _agg_op(fold_clip_metrics, "op_em", mk) for mk in ("fpr", "fnr", "f1")},
                "win_per_fold": {
                    k: _agg(fold_win_metrics, k)
                    for k in ("ap", "brier", "nll", "ece", "cc_share_abs_err", "em_share_abs_err")
                },
                "win_op_05": {mk: _agg_op(fold_win_metrics, "op_05", mk) for mk in ("fpr", "fnr", "f1")},
                "win_op_em": {mk: _agg_op(fold_win_metrics, "op_em", mk) for mk in ("fpr", "fnr", "f1")},
                "ensemble_5fit_clip": ens_clip,
                "interfit_variance_decomp": vdec,
                "interfit_variance_share_of_mean_brier": float(
                    vdec["mean_interfit_variance"] / max(vdec["mean_individual_brier"], 1e-12)
                ),
                "reliability_curve_ens": reliability_curve(y_ref, ens_p, n_bins=15),
                "reliability_curve_per_fold_mean": [
                    reliability_curve(y_ref, S[k], n_bins=15) for k in range(len(folds))
                ],
            }

        # Standardized Brier class decomposition: Mic 2 vs Mic 1 (strictly separate from inter-fit variance!)
        brier_decomps = []
        for fid in folds:
            m1 = cdf[(cdf["fold"] == fid) & (cdf["mic"] == "1")]
            m2 = cdf[(cdf["fold"] == fid) & (cdf["mic"] == "2")]
            brier_decomps.append(
                scorer.standardized_brier_decomposition(
                    m1["label"].to_numpy(), m1["p"].to_numpy(),
                    m2["label"].to_numpy(), m2["p"].to_numpy(),
                )
            )
        # Also compute on 5-fit probability-mean ensemble
        ens_c = cdf.groupby("filename", as_index=False).agg(label=("label", "first"), p=("p", "mean"), mic=("mic", "first"), date=("date", "first"), loc=("loc", "first"), hour=("hour", "first"))
        em1 = ens_c[ens_c["mic"] == "1"]
        em2 = ens_c[ens_c["mic"] == "2"]
        brier_decomp_ens = scorer.standardized_brier_decomposition(
            em1["label"].to_numpy(), em1["p"].to_numpy(), em2["label"].to_numpy(), em2["p"].to_numpy()
        )

        # Leave-One-Date-Out (LODO) sensitivity on Mic 2 (7 dates) for 5-fit ensemble
        lodo_m2 = {}
        for dt in sorted(em2["date"].unique()):
            sub = em2[em2["date"] != dt]
            if sub["label"].nunique() == 2:
                sm = scorer.score_binary_unit(sub["label"].to_numpy(), sub["p"].to_numpy())
                lodo_m2[dt] = {"n_left_in": sm["n"], "clip_ap": sm["ap"], "clip_ece": sm["ece"], "clip_brier": sm["brier"]}

        # Per-date summary on Mic 2 (7 dates)
        per_date_m2 = {}
        for dt, g in em2.groupby("date"):
            per_date_m2[dt] = {
                "n": int(len(g)),
                "n_pos": int(g["label"].sum()),
                "brier": float(np.mean((g["p"] - g["label"]) ** 2)),
                "fpr_05": float(((g["p"] >= 0.5) & (g["label"] == 0)).sum() / max(1, int((g["label"] == 0).sum()))),
            }

        results_by_cal[method] = {
            "slices": slice_out,
            "standardized_brier_mic2_vs_mic1_per_fold": brier_decomps,
            "standardized_brier_mic2_vs_mic1_ens": brier_decomp_ens,
            "mic2_lodo_sensitivity_ens": lodo_m2,
            "mic2_per_date_ens": per_date_m2,
        }

    return {"system": system_name, "folds": folds, "by_calibration": results_by_cal}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_dir", required=True, help="Directory with M07/M12 *_3k_win_preds.csv.gz files")
    ap.add_argument("--out", required=True, help="Output directory for M08 JSON & Markdown reports")
    args = ap.parse_args(argv)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    win_files = sorted(in_dir.rglob("*_3k_win_preds.csv.gz"))
    if not win_files:
        raise FileNotFoundError(f"No *_3k_win_preds.csv.gz files found under {in_dir}")

    all_sys = {}
    md_lines = [
        "# Milestone M08 — Reliability, Calibration & Inter-Fit Instability Analysis",
        "",
        "| System | Cal | Slice | Clip AP % | Clip Brier | Clip ECE (15) % | 5-Fit Ens ECE % | Inter-Fit Var Share % | Clip FPR@0.5 (min–max) % | Win EM vs CC |err| pp |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for wf in win_files:
        sys_name = wf.name.replace("_3k_win_preds.csv.gz", "")
        cal_p = wf.with_name(f"{sys_name}_calibrators.json")
        res = analyze_system(wf, cal_p if cal_p.is_file() else None, sys_name)
        all_sys[sys_name] = res
        for cal_m, cdata in res["by_calibration"].items():
            for sl in ("mic1", "mic2"):
                s = cdata["slices"][sl]
                cp = s["clip_per_fold"]
                wp = s["win_per_fold"]
                fpr = s["clip_op_05"]["fpr"]
                md_lines.append(
                    f"| `{sys_name}` | `{cal_m}` | `{sl}` | "
                    f"{100*cp['ap']['mean']:.2f} ± {100*cp['ap']['sd']:.2f} | "
                    f"{cp['brier']['mean']:.4f} | "
                    f"{100*cp['ece']['mean']:.2f} ± {100*cp['ece']['sd']:.2f} | "
                    f"{100*s['ensemble_5fit_clip']['ece']:.2f} | "
                    f"{100*s['interfit_variance_share_of_mean_brier']:.1f} | "
                    f"{100*fpr['mean']:.2f} ({100*fpr['min']:.2f}–{100*fpr['max']:.2f}) | "
                    f"{100*wp['em_share_abs_err']['mean']:.2f} vs {100*wp['cc_share_abs_err']['mean']:.2f} |"
                )

    (out_dir / "m08_reliability_summary.json").write_text(json.dumps(all_sys, indent=2), encoding="utf-8")
    (out_dir / "m08_reliability_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
