"""Automated claim, referential-integrity, and live-JSON numeric verifier for paper_journal/."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PJ = ROOT / "paper_journal"

BANNED_PATTERNS = [
    r"11 future months",
    r"11-month",
    r"1\\,kHz",
    r"\b1 kHz\b",
    r"-5\.59",
    r"341 FA/h",
    r"alarm events",
    r"\[TODO",
    r"Pending final commits",
]


def load_void_runs() -> list[str]:
    void_path = ROOT / "records" / "void_runs.txt"
    if not void_path.exists():
        return []
    out: list[str] = []
    for line in void_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(s.split()[0])
    return out


def check_tex_integrity(tex_path: Path, bib_keys: set[str]) -> list[str]:
    errors: list[str] = []
    text = tex_path.read_text(encoding="utf-8")

    for pat in BANNED_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            errors.append(f"{tex_path.name}: banned pattern matched: {pat!r}")

    for vid in load_void_runs():
        if vid in text:
            errors.append(f"{tex_path.name}: quarantined void run ID referenced: {vid}")

    # Check \begin{env} vs \end{env} balance
    begins = re.findall(r"\\begin\{([^}]+)\}", text)
    ends = re.findall(r"\\end\{([^}]+)\}", text)
    if len(begins) != len(ends):
        errors.append(f"{tex_path.name}: unbalanced begin/end ({len(begins)} vs {len(ends)})")

    # Check \includegraphics targets
    for inc in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        if not (PJ / inc).exists():
            errors.append(f"{tex_path.name}: missing figure {inc}")

    # Check \cite* keys against refs.bib
    for cite_grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", text):
        for key in cite_grp.split(","):
            k = key.strip()
            if k and k not in bib_keys:
                errors.append(f"{tex_path.name}: missing bib key {k!r}")

    # Check \ref labels within standalone file (plus \input files)
    combined = text
    for inp in re.findall(r"\\input\{([^}]+)\}", text):
        cand = PJ / (inp if inp.endswith(".tex") else f"{inp}.tex")
        if not cand.exists():
            errors.append(f"{tex_path.name}: missing \\input target {cand.name}")
        else:
            combined += "\n" + cand.read_text(encoding="utf-8")
    labels = set(re.findall(r"\\label\{([^}]+)\}", combined))
    for ref in re.findall(r"\\ref\{([^}]+)\}", text):
        if ref not in labels:
            errors.append(f"{tex_path.name}: undefined \\ref{{{ref}}}")

    return errors


def check_highlights(main_text: str) -> list[str]:
    errors: list[str] = []
    m = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", main_text, flags=re.DOTALL)
    if not m:
        return ["main.tex: missing highlights environment"]
    items = re.findall(r"\\item\s+(.+)", m.group(1))
    if len(items) < 3 or len(items) > 5:
        errors.append(f"main.tex: expected 3-5 highlights, got {len(items)}")
    for idx, it in enumerate(items, 1):
        plain = re.sub(r"\\texttt\{([^}]*)\}|\\textbf\{([^}]*)\}|\\[, ]|\\times|\\to|\$", lambda x: x.group(1) or x.group(2) or "", it)
        plain = plain.replace("--", "-").strip()
        if len(plain) > 85:
            errors.append(f"main.tex: highlight {idx} exceeds 85 chars ({len(plain)}): {plain}")
    return errors


def check_live_numbers(main_text: str) -> list[str]:
    errors: list[str] = []

    def require(substr: str, desc: str) -> None:
        if substr not in main_text:
            errors.append(f"main.tex: missing verified value {substr!r} ({desc})")

    # M05 audit
    m05 = json.loads((ROOT / "records" / "M05_DATA_RUN_AUDIT.json").read_text(encoding="utf-8"))
    ds = m05["asdb3k_postv1"]
    assert ds["n_clips"] == 7573
    assert ds["n_distinct_dates"] == 56
    assert ds["n_calendar_months"] == 6
    assert len(ds.get("shared_mic1_mic2_dates", [])) == 0
    require("7,573", "M05 3K post-v1 clip count")
    require("56 distinct dates", "M05 56 dates")
    require("zero shared dates", "M05 0 shared mic1/mic2 dates")

    # M08 baseline & M12
    m08 = json.loads((ROOT / "records" / "m08_out" / "m08_reliability_summary.json").read_text(encoding="utf-8"))
    ast_m2 = m08["q1_3b_temp_scale_ast"]["by_calibration"]["raw"]["slices"]["mic2"]
    require(f"{ast_m2['clip_per_fold']['ap']['mean']*100:.2f}", "M08 AST mic2 clip AP")
    require(f"{ast_m2['clip_per_fold']['ece']['mean']*100:.2f}", "M08 AST mic2 clip ECE")
    require(f"{ast_m2['interfit_variance_share_of_mean_brier']*100:.1f}", "M08 AST mic2 interfit var share")
    sb32 = m08["q1_3b_temp_scale_ast"]["by_calibration"]["raw"]["standardized_brier_mic2_vs_mic1_ens"]["by_ref_share"]["0.32"]
    require(f"{sb32['bg_fraction']*100:.1f}", "M08 AST mic2 standardized Brier bg fraction")

    passt_m2 = m08["probe_passt"]["by_calibration"]["raw"]["slices"]["mic2"]
    require(f"{passt_m2['clip_per_fold']['ece']['mean']*100:.2f}", "M08 PaSST mic2 clip ECE")
    require(f"{passt_m2['interfit_variance_share_of_mean_brier']*100:.1f}", "M08 PaSST mic2 interfit var share")

    m08_m12 = json.loads((ROOT / "records" / "m08_m12_out" / "m08_reliability_summary.json").read_text(encoding="utf-8"))
    mt_m2 = m08_m12["q1_3b_ft_ast_mictilt"]["by_calibration"]["raw"]["slices"]["mic2"]
    pl_m2 = m08_m12["q1_3b_ft_ast_plain"]["by_calibration"]["raw"]["slices"]["mic2"]
    require(f"{mt_m2['clip_per_fold']['ece']['mean']*100:.2f}", "M12 mictilt mic2 clip ECE")
    require(f"{pl_m2['clip_per_fold']['ece']['mean']*100:.2f}", "M12 plain mic2 clip ECE")

    # M09 controls
    m09_pl = json.loads((ROOT / "records/runs/2026-12-22_1557_m09_acoustic_controls_s0/files/m09/ft_ast_plain/m09_acoustic_controls.json").read_text(encoding="utf-8"))
    m09_mt = json.loads((ROOT / "records/runs/2026-12-22_1557_m09_acoustic_controls_s0/files/m09/ft_ast_mictilt/m09_acoustic_controls.json").read_text(encoding="utf-8"))
    require(f"{m09_pl['perturbations_v1_heldout']['tilt_m6db']['fpr_05']['mean']*100:.2f}", "M09 plain tilt_m6db FPR")
    require(f"{m09_mt['perturbations_v1_heldout']['tilt_m6db']['fpr_05']['mean']*100:.2f}", "M09 mictilt tilt_m6db FPR")
    require(f"{m09_pl['duration_only_3k']['cv5_roc_auc']['mean']*100:.2f}", "M09 duration-only 5-fold AUC")

    # M10 prior shift
    m10 = json.loads((ROOT / "records" / "m10_out" / "m10_prior_shift.json").read_text(encoding="utf-8"))
    bbse_p5 = m10["q1_3b_temp_scale_ast"]["regimes"]["prevalence_only_mic1"]["0.05"]["methods"]["bbse"]["abs_err"]["mean"] * 100
    require(f"{bbse_p5:.2f}", "M10 AST BBSE 5% pure prevalence err")

    # M11 full-grid monitoring
    m11 = json.loads((ROOT / "records" / "m11_out" / "m11_monitoring.json").read_text(encoding="utf-8"))
    assert m11["q1_3b_temp_scale_ast"]["n_total_windows"] == 4320
    assert m11["q1_3b_temp_scale_ast"]["n_scored_windows"] == 3801
    assert m11["q1_3b_temp_scale_ast"]["n_ignored_windows"] == 519
    ast_med_fp = m11["q1_3b_temp_scale_ast"]["per_fold_aggregate"]["median"]["fp_win_per_scored_h_pooled"]["mean"]
    require(f"{ast_med_fp:.2f}", "M11 AST median-5 FP win/scored h")
    assert m11["cnn_ckpt"]["hmm_offline_saturated_total_across_folds"] == 14
    require("14/30", "M11 CNN HMM saturations")

    # M06 blinded audit & analytical sensitivity bounds
    m06_res = json.loads((ROOT / "records" / "m06_audit_results.json").read_text(encoding="utf-8"))["by_group"]
    m06_sens = json.loads((ROOT / "records" / "m06_sensitivity_bounds.json").read_text(encoding="utf-8"))["ast_5fit_ens_sensitivity"]
    require(f"{m06_res['mic1_y0']['weighted_error_rate_strict']*100:.2f}", "M06 mic1_y0 HT rate")
    require(f"{m06_res['mic2_y0']['weighted_error_rate_strict']*100:.2f}", "M06 mic2_y0 HT rate")
    require(f"{m06_res['mic1_y1']['weighted_error_rate_strict']*100:.2f}", "M06 mic1_y1 HT rate")
    require(f"{m06_sens['nominal']['mic2_ece15']*100:.2f}", "M06 nominal mic2 ECE15")
    require(f"{m06_sens['stratum_best_case']['mic2_ece15']*100:.2f}", "M06 stratum_best_case mic2 ECE15")
    require(f"{m06_sens['worst_case_ci95_upper']['mic2_ece15']*100:.2f}", "M06 worst_case mic2 ECE15")

    # M09 historical seed-0 AST controls
    m09_hist_p = next((ROOT / "records" / "runs" / "2026-12-22_2123_m09_hist_ast_s0").rglob("m09_acoustic_controls.json"))
    m09_hist = json.loads(m09_hist_p.read_text(encoding="utf-8"))
    require(f"{m09_hist['perturbations_v1_heldout']['tilt_m6db']['fpr_05']['mean']*100:.2f}", "M09 hist AST tilt_m6db FPR")
    require(f"{m09_hist['perturbations_v1_heldout']['tilt_p6db']['ece']['mean']*100:.2f}", "M09 hist AST tilt_p6db ECE")
    require(f"{m09_hist['equal_duration_3k_5s']['center_crop_5s']['mic2']['ece']['mean']*100:.2f}", "M09 hist AST equal-dur mic2 ECE")

    # M12 confirmatory seed-1 ft_ast_plain
    m08_s1 = json.loads((ROOT / "records" / "m08_m12_s1_plain_out" / "m08_reliability_summary.json").read_text(encoding="utf-8"))
    s1_m2 = m08_s1["q1_3b_ft_ast_plain"]["by_calibration"]["raw"]["slices"]["mic2"]
    require(f"{s1_m2['clip_per_fold']['ece']['mean']*100:.2f}", "M12 seed-1 plain mic2 clip ECE")
    require(f"{s1_m2['win_per_fold']['ece']['mean']*100:.2f}", "M12 seed-1 plain mic2 win ECE")

    return errors


def main() -> int:
    bib_text = (PJ / "refs.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)", bib_text))

    all_errors: list[str] = []
    for tex in sorted(PJ.glob("*.tex")):
        all_errors.extend(check_tex_integrity(tex, bib_keys))

    main_text = (PJ / "main.tex").read_text(encoding="utf-8")
    all_errors.extend(check_highlights(main_text))
    all_errors.extend(check_live_numbers(main_text))

    pending_m06 = bool(re.search(r"M06\\?_PENDING\\?_HUMAN\\?_AUDIT", main_text))
    if all_errors:
        print("VERIFICATION FAILED:")
        for e in all_errors:
            print("  -", e)
        return 1

    print(f"VERIFICATION PASSED (0 errors; M06_PENDING_HUMAN_AUDIT={pending_m06})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
