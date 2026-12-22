#!/usr/bin/env python
"""Generate publication-grade vector PDF + 300-DPI PNG figures for M08, M09, M10, and M11.

Reads strictly from pinned verified outputs in ``records/`` (never fabricates or hardcodes numbers).
Outputs saved to ``paper_journal/figures/``:
  1. fig_m08_reliability_mic1_mic2.{pdf,png}
  2. fig_m09_perturbations.{pdf,png}
  3. fig_m10_prior_shift.{pdf,png}
  4. fig_m11_monitoring.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "records"
FIG_DIR = ROOT / "paper_journal" / "figures"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#4D4D4D"
C_AMBER = "#E69F00"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf & {stem}.png")


def build_fig_m08(m08_main: dict, m08_m12: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: 15-bin equal-mass reliability curves (5-fit ensemble) on Mic 1 vs Mic 2
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1.1, label="Perfect calibration")

    specs = [
        (m08_main["q1_3b_temp_scale_ast"]["by_calibration"]["raw"], "mic1", "AST (hist) Mic 1", C_SKY, "--", "o"),
        (m08_main["q1_3b_temp_scale_ast"]["by_calibration"]["raw"], "mic2", "AST (hist) Mic 2", C_ORANGE, "-", "s"),
        (m08_main["probe_passt"]["by_calibration"]["raw"], "mic2", "PaSST probe Mic 2", C_GREEN, "-", "^"),
        (m08_m12["q1_3b_ft_ast_mictilt"]["by_calibration"]["raw"], "mic2", "AST LP-FT+Tilt Mic 2", C_BLUE, "-", "D"),
    ]
    for cal_d, sl, lbl, col, ls, mk in specs:
        pts = cal_d["slices"][sl]["reliability_curve_ens"]
        xs = [p["mean_pred"] for p in pts]
        ys = [p["emp_freq"] for p in pts]
        ece = 100.0 * cal_d["slices"][sl]["ensemble_5fit_clip"]["ece"]
        ax.plot(xs, ys, linestyle=ls, marker=mk, markersize=4.5, lw=1.8, color=col, label=f"{lbl} (ECE {ece:.2f}%)")

    ax.set_xlabel("Mean predicted aircraft probability (equal-mass bin)")
    ax.set_ylabel("Empirical aircraft frequency")
    ax.set_title("A. 3K Clip Reliability Diagrams (15 Equal-Mass Bins)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel B: Mic-2 Clip ECE (%) across Raw vs Disjoint Temp vs Disjoint Platt
    ax = axes[1]
    sys_list = [
        ("AST\n(hist)", m08_main["q1_3b_temp_scale_ast"]),
        ("AST\nprobe", m08_main["probe_ast"]),
        ("EffAT\nprobe", m08_main["probe_efficientat"]),
        ("PaSST\nprobe", m08_main["probe_passt"]),
        ("AST\nLP-FT", m08_m12["q1_3b_ft_ast_plain"]),
        ("AST\n+Tilt", m08_m12["q1_3b_ft_ast_mictilt"]),
    ]
    x = np.arange(len(sys_list))
    w = 0.26
    for idx, (cal_m, lbl, col) in enumerate((("raw", "Raw", C_BLUE), ("temperature", "Source Temp", C_AMBER), ("platt", "Source Platt", C_ORANGE))):
        means = [100.0 * s[1]["by_calibration"][cal_m]["slices"]["mic2"]["clip_per_fold"]["ece"]["mean"] for s in sys_list]
        bars = ax.bar(x + (idx - 1) * w, means, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        for b, val in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.4, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0)

    # Annotate AST (hist) Mic-2 LODO range
    lodo_vals = [100.0 * v["clip_ece"] for v in m08_main["q1_3b_temp_scale_ast"]["by_calibration"]["raw"]["mic2_lodo_sensitivity_ens"].values()]
    ax.text(
        0.98, 0.96,
        f"AST (hist) Mic-2 LODO ECE:\n[{min(lodo_vals):.2f}%, {max(lodo_vals):.2f}%]",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in sys_list])
    ax.set_ylabel("3K Mic-2 Clip ECE (%) ↓")
    ax.set_title("B. Source-Only Recalibration Worsens OOD Mic 2")
    ax.set_ylim(0, 33.5)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    fig.tight_layout()
    _save(fig, "fig_m08_reliability_mic1_mic2")


def build_fig_m09(m09_plain: dict, m09_tilt: dict) -> None:
    keys = [
        ("bypass_0db", "Bypass 0 dB"),
        ("sham_rfft_roundtrip", "Sham rFFT"),
        ("resample_16_22_16", "Resample 22k"),
        ("gain_m12db", "Gain -12 dB"),
        ("gain_m6db", "Gain -6 dB"),
        ("gain_p6db", "Gain +6 dB"),
        ("hpf_150hz", "HPF 150 Hz"),
        ("hpf_300hz", "HPF 300 Hz"),
        ("lpf_4000hz", "LPF 4 kHz"),
        ("tilt_m6db", "Tilt -6 dB/oct"),
        ("tilt_m3db", "Tilt -3 dB/oct"),
        ("tilt_p3db", "Tilt +3 dB/oct"),
        ("tilt_p6db", "Tilt +6 dB/oct"),
    ]
    p_v1 = m09_plain["perturbations_v1_heldout"]
    t_v1 = m09_tilt["perturbations_v1_heldout"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    y = np.arange(len(keys))
    h = 0.36

    for ax, metric, xlabel, title in (
        (axes[0], "fpr_05", "Held-Out Source FPR@0.5 (%) ↓", "A. False-Positive Sensitivity to DSP Perturbations"),
        (axes[1], "ece", "Held-Out Source ECE (%) ↓", "B. Calibration Error (ECE) Under DSP Perturbations"),
    ):
        vp = [100.0 * p_v1[k][metric]["mean"] for k, _ in keys]
        vt = [100.0 * t_v1[k][metric]["mean"] for k, _ in keys]
        ax.barh(y + h / 2, vp, height=h, color=C_ORANGE, label="Matched AST LP-FT (Plain)")
        ax.barh(y - h / 2, vt, height=h, color=C_BLUE, label="Matched AST LP-FT + Mic-Tilt")
        for yi, a_v, b_v in zip(y, vp, vt):
            if a_v > 5.0 or b_v > 5.0:
                ax.text(a_v + 0.5, yi + h / 2, f"{a_v:.1f}%", va="center", fontsize=7.2, color=C_ORANGE)
                ax.text(b_v + 0.5, yi - h / 2, f"{b_v:.1f}%", va="center", fontsize=7.2, color=C_BLUE)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.25)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lbl for _, lbl in keys])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 44)
    axes[1].set_xlim(0, 37)
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    _save(fig, "fig_m09_perturbations")


def build_fig_m10(m10_data: dict) -> None:
    ast_reg = m10_data["q1_3b_temp_scale_ast"]["regimes"]
    priors = ["0.02", "0.05", "0.10", "0.20", "0.35", "0.50"]
    x_pct = [100.0 * float(p) for p in priors]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)
    methods = [
        ("cc", "Threshold Count (CC@0.5)", C_SKY, "--", "o"),
        ("mean_p", "Mean Probability", C_PURPLE, ":", "v"),
        ("em", "Prior-Shift EM", C_ORANGE, "-", "s"),
        ("bbse", "BBSE (Disjoint Cal)", C_GREEN, "-", "^"),
    ]
    for ax, reg_k, title in (
        (axes[0], "prevalence_only_mic1", "A. Pure Prevalence Shift (Same Mic-1 Conditionals)"),
        (axes[1], "background_shift_mic2_bg", "B. Background Shift (Mic-2 Negatives + Mic-1 Cal)"),
    ):
        pmap = ast_reg[reg_k]
        for mk, lbl, col, ls, marker in methods:
            errs = [100.0 * pmap[p]["methods"][mk]["abs_err"]["mean"] for p in priors]
            ax.plot(x_pct, errs, linestyle=ls, marker=marker, markersize=5, lw=1.9, color=col, label=lbl)
        ax.set_xlabel("True target aircraft prevalence (%)")
        ax.set_title(title)
        ax.set_xticks(x_pct)
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Mean absolute prevalence error (pp) ↓")
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    _save(fig, "fig_m10_prior_shift")


def build_fig_m11(m11_data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel A: FP win / scored h (pooled) vs FNR (%) across full-grid 4,320-window v1 strategies
    ax = axes[0]
    systems = [
        ("q1_3b_temp_scale_ast", "AST (hist)", C_ORANGE),
        ("probe_ast", "AST probe", C_SKY),
        ("probe_efficientat", "EffAT probe", C_AMBER),
        ("probe_passt", "PaSST probe", C_GREEN),
    ]
    strat_markers = [
        ("raw_05", "o", "Raw 0.5"),
        ("em", "s", "EM"),
        ("hmm_causal", "^", "HMM Causal"),
        ("hmm_offline", "D", "HMM Offline"),
        ("median", "*", "Median-5"),
    ]
    for sk, slbl, col in systems:
        agg = m11_data[sk]["per_fold_aggregate"]
        xs = [agg[m]["fp_win_per_scored_h_pooled"]["mean"] for m, _, _ in strat_markers]
        ys = [100.0 * agg[m]["fnr_pooled"]["mean"] for m, _, _ in strat_markers]
        ax.plot(xs, ys, color=col, alpha=0.45, lw=1.3)
        for (m, mk, mlbl), xv, yv in zip(strat_markers, xs, ys):
            ax.scatter([xv], [yv], color=col, marker=mk, s=(95 if mk == "*" else 52), zorder=4)
    # Legend proxies: colors for systems, markers for strategies
    for _, slbl, col in systems:
        ax.plot([], [], color=col, lw=2.2, label=slbl)
    for _, mk, mlbl in strat_markers:
        ax.scatter([], [], color=C_GREY, marker=mk, s=50, label=mlbl)

    ax.set_xlabel("False-positive windows per scored hour (pooled) ↓")
    ax.set_ylabel("False-negative rate (%) ↓")
    ax.set_title("A. Full-Grid v1 (4,320 Win): Operating Tradeoffs")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=7.3, loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Normalized cost C(lambda) = FPR + lambda * FNR for AST (hist)
    ax = axes[1]
    cc = m11_data["q1_3b_temp_scale_ast"]["cost_curves_rec_mean"]
    lambdas = ["0.25", "0.50", "1.00", "2.00", "5.00", "10.00"]
    lx = [float(l) for l in lambdas]
    for mk_name, lbl, col, ls, mk in (
        ("raw_05", "Raw 0.5", C_GREY, "--", "o"),
        ("em", "EM", C_ORANGE, "-", "s"),
        ("hmm_causal", "HMM Causal (no lookahead)", C_SKY, "-", "^"),
        ("hmm_offline", "HMM Offline", C_BLUE, "-", "D"),
        ("median", "Median-5", C_GREEN, "-", "*"),
    ):
        vals = [cc[mk_name][l]["mean"] for l in lambdas]
        ax.plot(lx, vals, linestyle=ls, marker=mk, markersize=(7.5 if mk == "*" else 5), lw=1.9, color=col, label=lbl)
    ax.set_xscale("log")
    ax.set_xticks(lx)
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel("Missed-aircraft cost weight λ (log scale)")
    ax.set_ylabel("Expected cost  FPR + λ · FNR ↓")
    ax.set_title("B. AST Cost Curves Across Miss Penalties (6 v1 Recs)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save(fig, "fig_m11_monitoring")


def main() -> int:
    m08_main = json.loads((REC / "m08_out" / "m08_reliability_summary.json").read_text(encoding="utf-8"))
    m08_m12 = json.loads((REC / "m08_m12_out" / "m08_reliability_summary.json").read_text(encoding="utf-8"))
    m09_base = REC / "runs" / "2026-12-22_1557_m09_acoustic_controls_s0" / "files" / "m09"
    m09_plain = json.loads((m09_base / "ft_ast_plain" / "m09_acoustic_controls.json").read_text(encoding="utf-8"))
    m09_tilt = json.loads((m09_base / "ft_ast_mictilt" / "m09_acoustic_controls.json").read_text(encoding="utf-8"))
    m10_data = json.loads((REC / "m10_out" / "m10_prior_shift.json").read_text(encoding="utf-8"))
    m11_data = json.loads((REC / "m11_out" / "m11_monitoring.json").read_text(encoding="utf-8"))

    build_fig_m08(m08_main, m08_m12)
    build_fig_m09(m09_plain, m09_tilt)
    build_fig_m10(m10_data)
    build_fig_m11(m11_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
