#!/usr/bin/env python
"""Milestone M10: Controlled Prior-Shift & Background-Shift Experiments on Disjoint Mixtures.

Compares prevalence estimators and downstream decision adjustments under three controlled regimes:
  1. ``prevalence_only`` : Target mixtures drawn strictly from identical class-conditional distributions
     as source calibration (pure label shift, pi_target in {0.02, 0.05, 0.10, 0.20, 0.35, 0.50}).
  2. ``background_only`` : Target mixtures draw negatives from a shifted background distribution
     (e.g., Mic-2 background vs Mic-1 calibration) and positives from source.
  3. ``combined``        : Both prevalence AND background distribution shift simultaneously.

Methods compared on EVERY draw:
  * Threshold counting (CC) at 0.5
  * Mean predicted probability (mean_p)
  * Prior-shift EM (Saerens et al. 2002)
  * BBSE (Lipton et al. 2018) with condition number & infeasibility rate explicitly reported
  * Diagnostic Oracle (true target prior plugged into Bayes odds shift)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metaast import adapt, scorer  # noqa: E402

FNAME_RE = re.compile(r"^[^_]+_\d{4}-\d{2}-\d{2}_[\d-]+_(?P<loc>\d+)_(?P<mic>\d+)\.wav$")


def _bayes_shift(p: np.ndarray, pi_src: float, pi_tgt: float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pi_t = float(np.clip(pi_tgt, 1e-6, 1.0 - 1e-6))
    num = (pi_t / pi_src) * p
    den = num + ((1.0 - pi_t) / (1.0 - pi_src)) * (1.0 - p)
    return np.clip(num / den, 1e-6, 1.0 - 1e-6)


def run_prior_shift_experiment(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    p_pos_pool: np.ndarray,
    p_neg_pool: np.ndarray,
    target_priors: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.35, 0.50),
    n_target: int = 1000,
    n_repeats: int = 30,
    prior_src: float = 0.5,
    seed: int = 0,
) -> dict:
    """Evaluate CC, mean_p, EM, BBSE, and Oracle across repeated stratified target mixtures."""
    rng = np.random.default_rng(seed)
    out = {}
    for pi_true in target_priors:
        n_pos = max(1, int(round(n_target * pi_true)))
        n_neg = n_target - n_pos
        actual_pi = n_pos / n_target

        recs = {m: {"abs_err": [], "fpr": [], "fnr": [], "f1": [], "ece": []} for m in ("cc", "mean_p", "em", "bbse", "oracle")}
        bbse_infeasible = 0
        bbse_ill = 0
        bbse_conds = []

        for _ in range(n_repeats):
            sp = rng.choice(p_pos_pool, size=n_pos, replace=True)
            sn = rng.choice(p_neg_pool, size=n_neg, replace=True)
            y_t = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
            p_t = np.concatenate([sp, sn])

            cc_pi = float((p_t >= 0.5).mean())
            mp_pi = float(p_t.mean())
            _, em_pi = adapt.em_prior(p_t, prior_src=prior_src)
            bb = adapt.bbse_prior(p_t, y_cal, p_cal, threshold=0.5)
            bbse_conds.append(float(bb["cond_number"]))
            bbse_ill += int(bb["ill_conditioned"])
            bbse_infeasible += int(bb["infeasible"])
            bb_pi_eval = float(bb["clipped_prior_pos"]) if np.isfinite(bb["clipped_prior_pos"]) else float("nan")

            est_map = {
                "cc": cc_pi,
                "mean_p": mp_pi,
                "em": float(em_pi),
                "bbse": bb_pi_eval,
                "oracle": actual_pi,
            }
            for name, pi_hat in est_map.items():
                if not np.isfinite(pi_hat):
                    continue
                recs[name]["abs_err"].append(abs(pi_hat - actual_pi))
                p_adj = p_t if name == "cc" else _bayes_shift(p_t, prior_src, pi_hat)
                hat = p_adj >= 0.5
                recs[name]["fpr"].append(float((hat & (y_t == 0)).sum() / n_neg))
                recs[name]["fnr"].append(float((~hat & (y_t == 1)).sum() / n_pos))
                recs[name]["f1"].append(float(f1_score(y_t, hat, zero_division=0)))
                recs[name]["ece"].append(scorer.ece_equal_mass(y_t, p_adj, n_bins=15))

        pi_key = f"{pi_true:.2f}"
        out[pi_key] = {
            "actual_pi": float(actual_pi),
            "n_repeats": int(n_repeats),
            "bbse_ill_conditioned_rate": float(bbse_ill / n_repeats),
            "bbse_infeasible_rate": float(bbse_infeasible / n_repeats),
            "bbse_cond_median": float(np.nanmedian(bbse_conds)),
            "methods": {
                m: {
                    k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=0))} if v else {"mean": float("nan"), "sd": float("nan")}
                    for k, v in metrics_d.items()
                }
                for m, metrics_d in recs.items()
            },
        }
    return out


def run_from_keyed_3k(win_preds_path: Path, system_name: str, seed: int = 0) -> dict:
    """Build strictly disjoint Mic-1 calibration vs evaluation pools and Mic-2 shifted background pools."""
    wdf = pd.read_csv(win_preds_path, dtype={"filename": str})
    cdf = wdf.groupby("filename", as_index=False).agg(label=("label", "first"), score=("score", "mean"))
    ext = cdf["filename"].str.extract(FNAME_RE)
    cdf["mic"] = ext["mic"]

    m1 = cdf[cdf["mic"] == "1"].sort_values("filename", kind="mergesort").reset_index(drop=True)
    m2 = cdf[cdf["mic"] == "2"].sort_values("filename", kind="mergesort").reset_index(drop=True)

    # Strictly disjoint 50/50 split of Mic-1 clips into source-calibration vs target-eval pools
    rng = np.random.default_rng(seed)
    m1_pos = m1[m1["label"] == 1]["score"].to_numpy(dtype=np.float64)
    m1_neg = m1[m1["label"] == 0]["score"].to_numpy(dtype=np.float64)
    p_perm = rng.permutation(len(m1_pos))
    n_perm = rng.permutation(len(m1_neg))
    cal_pos, eval_pos = m1_pos[p_perm[: len(m1_pos) // 2]], m1_pos[p_perm[len(m1_pos) // 2 :]]
    cal_neg, eval_neg = m1_neg[n_perm[: len(m1_neg) // 2]], m1_neg[n_perm[len(m1_neg) // 2 :]]

    y_cal = np.concatenate([np.ones(len(cal_pos), dtype=int), np.zeros(len(cal_neg), dtype=int)])
    p_cal = np.concatenate([cal_pos, cal_neg])

    m2_neg = m2[m2["label"] == 0]["score"].to_numpy(dtype=np.float64)
    m2_pos = m2[m2["label"] == 1]["score"].to_numpy(dtype=np.float64)

    return {
        "system": system_name,
        "cal_counts": {"n_pos": int(len(cal_pos)), "n_neg": int(len(cal_neg))},
        "regimes": {
            "prevalence_only_mic1": run_prior_shift_experiment(y_cal, p_cal, eval_pos, eval_neg, seed=seed + 1),
            "background_shift_mic2_bg": run_prior_shift_experiment(y_cal, p_cal, eval_pos, m2_neg, seed=seed + 2),
            "combined_mic2_full": run_prior_shift_experiment(y_cal, p_cal, m2_pos, m2_neg, seed=seed + 3),
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    win_files = sorted(in_dir.rglob("*_3k_win_preds.csv.gz"))
    if not win_files:
        raise FileNotFoundError(f"No *_3k_win_preds.csv.gz found under {in_dir}")

    all_res = {}
    md = [
        "# Milestone M10 — Controlled Prior-Shift & Background-Shift Experiments (CC vs Mean-P vs EM vs BBSE vs Oracle)",
        "",
        "| System | Regime | True pi | CC |err| pp | Mean-P |err| pp | EM |err| pp | BBSE |err| pp (infeas %) | Oracle ECE % | EM ECE % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for wf in win_files:
        sname = wf.name.replace("_3k_win_preds.csv.gz", "")
        res = run_from_keyed_3k(wf, sname, seed=args.seed)
        all_res[sname] = res
        for reg, pmap in res["regimes"].items():
            for pk in ("0.05", "0.20", "0.35"):
                r = pmap[pk]
                m = r["methods"]
                md.append(
                    f"| `{sname}` | `{reg}` | {100*r['actual_pi']:.0f}% | "
                    f"{100*m['cc']['abs_err']['mean']:.2f} | "
                    f"{100*m['mean_p']['abs_err']['mean']:.2f} | "
                    f"{100*m['em']['abs_err']['mean']:.2f} | "
                    f"{100*m['bbse']['abs_err']['mean']:.2f} ({100*r['bbse_infeasible_rate']:.0f}%) | "
                    f"{100*m['oracle']['ece']['mean']:.2f} | "
                    f"{100*m['em']['ece']['mean']:.2f} |"
                )

    (out_dir / "m10_prior_shift.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    (out_dir / "m10_prior_shift.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
