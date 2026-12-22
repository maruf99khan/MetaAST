#!/usr/bin/env python
"""Milestone M06: Per-stratum breakdown, confidence sensitivity, and exact analytical label-flip bounds."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metaast import scorer  # noqa: E402

DEFAULT_SCORED = ROOT / "records" / "m06_audit_sheet_completed.csv"
DEFAULT_KEY = ROOT / "records" / "m06_audit_key_unsealed.csv"
DEFAULT_AUDIT_JSON = ROOT / "records" / "m06_audit_results.json"
DEFAULT_AST_PREDS = Path(
    r"C:\Users\ASUS\.gemini\antigravity\brain\963d7895-2664-4c16-801b-e9d8f248f537\scratch\kaggle_outputs\metaast-m07-replay\out_m07\ast_ckpt\q1_3b_temp_scale_ast_3k_raw_clip_preds.csv"
)


def _extract_mic(filename: str) -> str:
    stem = Path(str(filename)).stem
    return stem.rsplit("_", 1)[-1]


def _score_ensemble_metrics(y_m1: np.ndarray, p_m1: np.ndarray, y_m2: np.ndarray, p_m2: np.ndarray) -> dict:
    b1 = float(np.mean((p_m1 - y_m1) ** 2))
    b2 = float(np.mean((p_m2 - y_m2) ** 2))
    e1 = float(scorer.ece_equal_mass(y_m1, p_m1, n_bins=15))
    e2 = float(scorer.ece_equal_mass(y_m2, p_m2, n_bins=15))
    fpr1 = float(np.mean(p_m1[y_m1 == 0] >= 0.5)) if np.any(y_m1 == 0) else float("nan")
    fpr2 = float(np.mean(p_m2[y_m2 == 0] >= 0.5)) if np.any(y_m2 == 0) else float("nan")
    std_full = scorer.standardized_brier_decomposition(y_m1, p_m1, y_m2, p_m2, ref_shares=(0.32,))
    std = std_full["by_ref_share"]["0.32"]
    return {
        "mic1_brier": b1,
        "mic2_brier": b2,
        "mic1_ece15": e1,
        "mic2_ece15": e2,
        "mic1_fpr05": fpr1,
        "mic2_fpr05": fpr2,
        "std_brier_gap_32pct": float(std["signed_gap"]),
        "std_bg_term_32pct": float(std["bg_term"]),
        "std_ac_term_32pct": float(std["ac_term"]),
        "std_bg_fraction_32pct": float(std["bg_fraction"]) if std["bg_fraction"] is not None else 0.0,
    }


def compute_m06_sensitivity(
    scored_csv: Path,
    key_csv: Path,
    audit_json_path: Path,
    ast_preds_csv: Path,
) -> dict:
    sc = pd.read_csv(scored_csv, dtype={"audit_id": str})
    ky = pd.read_csv(key_csv, dtype={"audit_id": str, "filename": str, "mic": str})
    m = ky.merge(sc[["audit_id", "verdict", "confidence"]], on="audit_id", how="inner")
    if len(m) != len(ky):
        raise ValueError(f"Row mismatch: key={len(ky)} merged={len(m)}")

    m["verdict_norm"] = m["verdict"].astype(str).str.strip().str.lower()
    m["conf_norm"] = m["confidence"].astype(str).str.strip().str.lower()
    m["is_disc"] = np.where(
        m["label"].astype(int) == 0,
        m["verdict_norm"] == "audible",
        m["verdict_norm"] == "absent",
    ).astype(int)
    m["is_disc_hm"] = ((m["is_disc"] == 1) & (m["conf_norm"].isin(["high", "medium"]))).astype(int)

    # 1. Per-stratum breakdown
    strata_rows = []
    stratum_rates: dict[str, float] = {}
    for st, sh in m.groupby("stratum", sort=True):
        N_h = int(round(float(sh["stratum_N"].iloc[0])))
        n_h = int(len(sh))
        w_h = float(sh["inclusion_weight"].iloc[0])
        k_disc = int(sh["is_disc"].sum())
        k_disc_hm = int(sh["is_disc_hm"].sum())
        r_h = k_disc / max(1, n_h)
        stratum_rates[str(st)] = r_h
        conf_counts = sh["conf_norm"].value_counts().to_dict()
        strata_rows.append(
            {
                "stratum": str(st),
                "mic": str(sh["mic"].iloc[0]),
                "label": int(sh["label"].iloc[0]),
                "N_h": N_h,
                "n_h": n_h,
                "inclusion_weight": w_h,
                "discrepancy_count": k_disc,
                "discrepancy_count_high_med": k_disc_hm,
                "stratum_rate": r_h,
                "confidence_counts": {k: int(v) for k, v in conf_counts.items()},
            }
        )

    # Confidence breakdown overall
    conf_overall = {k: int(v) for k, v in m["conf_norm"].value_counts().to_dict().items()}
    hm_group_rates = {}
    for (mv, lv), gh in m.groupby([m["mic"].astype(str), m["label"].astype(int)]):
        w = gh["inclusion_weight"].to_numpy(dtype=np.float64)
        hm_group_rates[f"mic{mv}_y{lv}"] = float(np.sum(w * gh["is_disc_hm"].to_numpy(dtype=np.float64)) / np.sum(w))

    # 2. Load 5-fit ensemble clip predictions on 3K
    preds = pd.read_csv(ast_preds_csv, dtype={"filename": str})
    ens = (
        preds.groupby("filename", as_index=False)
        .agg(label=("label", "first"), score=("score", "mean"))
    )
    ens["mic"] = ens["filename"].map(_extract_mic)
    ens["band"] = [
        ("bg_high_ge05" if sc_v >= 0.5 else ("bg_mid_01_05" if sc_v >= 0.1 else "bg_low_lt01"))
        if int(lb) == 0
        else ("ac_low_lt05" if sc_v < 0.5 else ("ac_mid_05_09" if sc_v < 0.9 else "ac_high_ge09"))
        for lb, sc_v in zip(ens["label"].to_numpy(), ens["score"].to_numpy())
    ]
    ens["stratum"] = "mic" + ens["mic"].astype(str) + "_y" + ens["label"].astype(str) + "_" + ens["band"]

    m1_mask = ens["mic"] == "1"
    m2_mask = ens["mic"] == "2"
    y1 = ens.loc[m1_mask, "label"].to_numpy(dtype=np.float64)
    p1 = ens.loc[m1_mask, "score"].to_numpy(dtype=np.float64)
    y2 = ens.loc[m2_mask, "label"].to_numpy(dtype=np.float64)
    p2 = ens.loc[m2_mask, "score"].to_numpy(dtype=np.float64)

    audit_res = json.loads(audit_json_path.read_text(encoding="utf-8"))["by_group"]
    scenarios: dict[str, dict] = {}

    # Nominal
    scenarios["nominal"] = _score_ensemble_metrics(y1, p1, y2, p2)

    # Exact stratum-expected Brier & standardized Brier (analytical expectation over Bernoulli flip r_h)
    ens["r_h"] = ens["stratum"].map(stratum_rates).fillna(0.0)
    ens["p_true1_exp"] = np.where(ens["label"] == 0, ens["r_h"], 1.0 - ens["r_h"])
    ens["exp_brier"] = (ens["score"] ** 2) * (1.0 - ens["p_true1_exp"]) + ((1.0 - ens["score"]) ** 2) * ens["p_true1_exp"]
    b1_exp = float(ens.loc[m1_mask, "exp_brier"].mean())
    b2_exp = float(ens.loc[m2_mask, "exp_brier"].mean())
    # Expected MSE on nominal-neg and nominal-pos under stratum flips (analytical)
    scenarios["stratum_expected_brier"] = {
        "mic1_brier": b1_exp,
        "mic2_brier": b2_exp,
        "raw_brier_gap": b2_exp - b1_exp,
    }

    # Helper for group-level adversarial flips
    def _flip_group(y_arr: np.ndarray, p_arr: np.ndarray, n_flip_bg: int, n_flip_ac: int, mode: str) -> np.ndarray:
        y_new = y_arr.copy()
        bg_idx = np.where(y_arr == 0)[0]
        ac_idx = np.where(y_arr == 1)[0]
        if n_flip_bg > 0:
            order = np.argsort(p_arr[bg_idx])[::-1] if mode == "best" else np.argsort(p_arr[bg_idx])
            y_new[bg_idx[order[: min(n_flip_bg, len(bg_idx))]]] = 1.0
        if n_flip_ac > 0:
            order = np.argsort(p_arr[ac_idx]) if mode == "best" else np.argsort(p_arr[ac_idx])[::-1]
            y_new[ac_idx[order[: min(n_flip_ac, len(ac_idx))]]] = 0.0
        return y_new

    # Group-level best_case_ht_point
    y1_best_pt = _flip_group(
        y1, p1,
        int(round(audit_res["mic1_y0"]["N_group"] * audit_res["mic1_y0"]["weighted_error_rate_strict"])),
        int(round(audit_res["mic1_y1"]["N_group"] * audit_res["mic1_y1"]["weighted_error_rate_strict"])),
        "best",
    )
    y2_best_pt = _flip_group(
        y2, p2,
        int(round(audit_res["mic2_y0"]["N_group"] * audit_res["mic2_y0"]["weighted_error_rate_strict"])),
        int(round(audit_res["mic2_y1"]["N_group"] * audit_res["mic2_y1"]["weighted_error_rate_strict"])),
        "best",
    )
    scenarios["best_case_ht_point"] = _score_ensemble_metrics(y1_best_pt, p1, y2_best_pt, p2)

    # Group-level best_case_ci95_upper (flips mic2 up to 95% CI upper while keeping mic1 nominal or worst for max gap reduction)
    y1_ci_best = _flip_group(
        y1, p1,
        int(math.ceil(audit_res["mic1_y0"]["N_group"] * audit_res["mic1_y0"]["weighted_error_ci95_strict"][1])),
        int(math.ceil(audit_res["mic1_y1"]["N_group"] * audit_res["mic1_y1"]["weighted_error_ci95_strict"][1])),
        "best",
    )
    y2_ci_best = _flip_group(
        y2, p2,
        int(math.ceil(audit_res["mic2_y0"]["N_group"] * audit_res["mic2_y0"]["weighted_error_ci95_strict"][1])),
        int(math.ceil(audit_res["mic2_y1"]["N_group"] * audit_res["mic2_y1"]["weighted_error_ci95_strict"][1])),
        "best",
    )
    scenarios["best_case_ci95_upper"] = _score_ensemble_metrics(y1_ci_best, p1, y2_ci_best, p2)

    # Worst case CI95 upper
    y1_ci_worst = _flip_group(
        y1, p1,
        int(math.ceil(audit_res["mic1_y0"]["N_group"] * audit_res["mic1_y0"]["weighted_error_ci95_strict"][1])),
        int(math.ceil(audit_res["mic1_y1"]["N_group"] * audit_res["mic1_y1"]["weighted_error_ci95_strict"][1])),
        "worst",
    )
    y2_ci_worst = _flip_group(
        y2, p2,
        int(math.ceil(audit_res["mic2_y0"]["N_group"] * audit_res["mic2_y0"]["weighted_error_ci95_strict"][1])),
        int(math.ceil(audit_res["mic2_y1"]["N_group"] * audit_res["mic2_y1"]["weighted_error_ci95_strict"][1])),
        "worst",
    )
    scenarios["worst_case_ci95_upper"] = _score_ensemble_metrics(y1_ci_worst, p1, y2_ci_worst, p2)

    # Stratum-level best case (within each stratum h, flip round(N_h * r_h) most-favorable clips)
    ens_sb = ens.copy()
    ens_sb["y_flip"] = ens_sb["label"].to_numpy(dtype=np.float64)
    for st, sh in ens_sb.groupby("stratum"):
        r_h = stratum_rates.get(str(st), 0.0)
        k_flip = int(round(len(sh) * r_h))
        if k_flip <= 0:
            continue
        lbl = int(sh["label"].iloc[0])
        if lbl == 0:
            idx = sh.sort_values("score", ascending=False).index[:k_flip]
            ens_sb.loc[idx, "y_flip"] = 1.0
        else:
            idx = sh.sort_values("score", ascending=True).index[:k_flip]
            ens_sb.loc[idx, "y_flip"] = 0.0
    scenarios["stratum_best_case"] = _score_ensemble_metrics(
        ens_sb.loc[m1_mask, "y_flip"].to_numpy(dtype=np.float64),
        p1,
        ens_sb.loc[m2_mask, "y_flip"].to_numpy(dtype=np.float64),
        p2,
    )

    return {
        "n_audited": int(len(m)),
        "confidence_overall": conf_overall,
        "group_rates_high_med_only": hm_group_rates,
        "strata": strata_rows,
        "ast_5fit_ens_sensitivity": scenarios,
    }


def format_markdown(audit_res: dict, sens: dict) -> str:
    lines = [
        "# Milestone M06 — 100-Clip Blinded Listening Audit & Analytical Sensitivity Bounds",
        "",
        "## 1. Horvitz–Thompson Group Error Estimates",
        "| Group | N_group | n_sample | Raw Discrepancies | Weighted Error (Strict) | 95% CI | High+Med Only |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for grp, g in audit_res["by_group"].items():
        lo, hi = g["weighted_error_ci95_strict"]
        hm = sens["group_rates_high_med_only"].get(grp, 0.0)
        lines.append(
            f"| `{grp}` | {g['N_group']} | {g['n_sample']} | {g['raw_discrepancy_count']} | "
            f"{g['weighted_error_rate_strict']*100:.2f}% | [{lo*100:.2f}%, {hi*100:.2f}%] | {hm*100:.2f}% |"
        )
    lines += [
        "",
        "## 2. Per-Stratum Breakdown",
        "| Stratum | N_h | n_h | Weight | Discrepancies | High+Med | Stratum Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in sens["strata"]:
        lines.append(
            f"| `{s['stratum']}` | {s['N_h']} | {s['n_h']} | {s['inclusion_weight']:.2f} | "
            f"{s['discrepancy_count']} | {s['discrepancy_count_high_med']} | {s['stratum_rate']*100:.1f}% |"
        )
    lines += [
        "",
        "## 3. Analytical Label-Flip Sensitivity Bounds on `q1_3b_temp_scale_ast` (5-Fit Ensemble)",
        "| Scenario | Mic 1 ECE15 | Mic 2 ECE15 | Mic 1 Brier | Mic 2 Brier | Mic 2 FPR@0.5 | Std. Brier Gap (32%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, sc in sens["ast_5fit_ens_sensitivity"].items():
        if "mic2_ece15" not in sc:
            lines.append(
                f"| `{name}` | -- | -- | {sc['mic1_brier']:.4f} | {sc['mic2_brier']:.4f} | -- | (raw gap {sc['raw_brier_gap']:.4f}) |"
            )
        else:
            lines.append(
                f"| `{name}` | {sc['mic1_ece15']*100:.2f}% | {sc['mic2_ece15']*100:.2f}% | "
                f"{sc['mic1_brier']:.4f} | {sc['mic2_brier']:.4f} | {sc['mic2_fpr05']*100:.2f}% | {sc['std_brier_gap_32pct']:.4f} |"
            )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scored_csv", default=str(DEFAULT_SCORED))
    ap.add_argument("--key_csv", default=str(DEFAULT_KEY))
    ap.add_argument("--audit_json", default=str(DEFAULT_AUDIT_JSON))
    ap.add_argument("--ast_preds", default=str(DEFAULT_AST_PREDS))
    ap.add_argument("--out_json", default=str(ROOT / "records" / "m06_sensitivity_bounds.json"))
    ap.add_argument("--out_md", default=str(ROOT / "records" / "M06_BLINDED_AUDIT.md"))
    args = ap.parse_args(argv)

    sens = compute_m06_sensitivity(
        Path(args.scored_csv),
        Path(args.key_csv),
        Path(args.audit_json),
        Path(args.ast_preds),
    )
    audit_res = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
    md = format_markdown(audit_res, sens)

    Path(args.out_json).write_text(json.dumps(sens, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
