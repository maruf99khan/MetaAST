#!/usr/bin/env python
"""Generate Q1 journal vector figures strictly from pinned, non-quarantined run artifacts.

No loose globbing or stale-PDF fallback: every input run ID is resolved through
``metaast.registry.resolve_pinned_artifact`` (rejecting quarantined runs and hash mismatches).

Outputs (PDF + 200-DPI PNG for visual inspection):
  * asdb3k_shift.pdf     : AeroSonicDB 3K (7,573 post-v1 clips) Clip AP & Raw ECE across recording-condition slices.
  * psd_mic1_vs_mic2.pdf : Relative audible-band (60-7500 Hz) linear-mean PSD & band-share contrasts (mic 2 vs mic 1).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metaast.registry import resolve_pinned_artifact  # noqa: E402


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt

INK, MUTED, GRID = "#1F2933", "#5F6B7A", "#E4E7EB"
PAL = {
    "cnn_ckpt":          ("#D9822B", "s", "CNN-MFCC legacy (40k)"),
    "ast_ckpt":          ("#3A6EA5", "o", "AST fine-tuned (86M)"),
    "probe_ast":         ("#6B9AC4", "^", "AST frozen probe"),
    "probe_efficientat": ("#2A9D8F", "D", "EfficientAT probe (5M)"),
    "probe_passt":       ("#1F3A5F", "v", "PaSST frozen probe"),
}

# Exact pinned, non-quarantined artifact manifest (update explicitly when new approved runs land)
PINNED_ASDB3K = {
    "cnn_ckpt":          ("2026-12-21_2235_eval3k_cnn_s0", "eval3k_cnn/cnn_ckpt_3k_summary.json"),
    "ast_ckpt":          ("2026-12-21_2355_eval3k_ast_s0", "eval3k_ast/ast_ckpt_3k_summary.json"),
    "probe_ast":         ("2026-12-22_0101_eval3k_probe_ast", "eval3k_probe_ast/probe_ast_3k_summary.json"),
    "probe_efficientat": ("2026-12-22_0201_eval3k_probe_efficientat", "eval3k_probe_efficientat/probe_efficientat_3k_summary.json"),
    "probe_passt":       ("2026-12-22_0205_eval3k_probe_passt", "eval3k_probe_passt/probe_passt_3k_summary.json"),
}
PINNED_PSD = ("2026-12-22_1136_q1_psd_v2", "q1_psd_v2/psd_mic1_vs_mic2.csv", "q1_psd_v2/psd_summary.json")


def set_style() -> None:
    plt = _plt()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.2,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.6,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "pdf.fonttype": 42,
    })


def save_fig(fig, out: Path, name: str) -> None:
    plt = _plt()
    pdf = out / f"{name}.pdf"
    png = out / f"{name}.png"
    pdf.unlink(missing_ok=True)
    png.unlink(missing_ok=True)
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    plt.close(fig)
    print(f"wrote {pdf}")


def band_share_contrast_db(summary: dict, kind: str) -> dict[str, float]:
    """Compute exact 10*log10(mean_share_mic2 / mean_share_mic1) per audible band (distinct from per-bin dB mean)."""
    m1 = summary[f"mic1_{kind}"]
    m2 = summary[f"mic2_{kind}"]
    out = {}
    for b in ("band_60_500hz", "band_500_2000hz", "band_2000_7500hz"):
        out[b] = 10.0 * math.log10(float(m2[b]) / max(float(m1[b]), 1e-15))
    return out


def make_asdb3k_shift(records: Path, out: Path) -> None:
    data = {}
    for k, (run_id, rel) in PINNED_ASDB3K.items():
        path = resolve_pinned_artifact(records, run_id, rel)
        data[k] = json.loads(path.read_text(encoding="utf-8"))["aggregate"]

    slices = [
        ("mic1_temporal", "Mic 1 group\n49 dates\n(n=6,032)"),
        ("mic2_pdm_hardware", "Mic 2 group\n7 Apr dates\n(n=1,541)"),
        ("loc345_unseen_sites", "Sites 3–5\n(n=143)"),
        ("unseen_airframes", "Unseen hex\n+ all bg\n(n=6,133)"),
    ]
    x = np.arange(len(slices))
    offsets = np.linspace(-0.24, 0.24, len(PAL))

    fig, (ax1, ax2) = _plt().subplots(1, 2, figsize=(6.9, 2.55))
    for off, (mkey, (col, mk, label)) in zip(offsets, PAL.items()):
        ap_m = [100 * data[mkey][s]["clip_ap"]["mean"] for s, _ in slices]
        ap_s = [100 * data[mkey][s]["clip_ap"]["sd"] for s, _ in slices]
        ec_m = [100 * data[mkey][s]["raw_win_ece"]["mean"] for s, _ in slices]
        ec_s = [100 * data[mkey][s]["raw_win_ece"]["sd"] for s, _ in slices]
        ax1.errorbar(x + off, ap_m, yerr=ap_s, fmt=mk, color=col, markersize=4.8, capsize=2, elinewidth=1.0, label=label)
        ax2.errorbar(x + off, ec_m, yerr=ec_s, fmt=mk, color=col, markersize=4.8, capsize=2, elinewidth=1.0, label=label)

    for ax in (ax1, ax2):
        ax.axvspan(0.62, 1.38, color="#F0F4F8", zorder=0)
        ax.set_xticks(x, [lbl for _, lbl in slices])

    ax1.set_ylabel("Clip AP (%) — higher is better")
    ax1.set_ylim(50, 102)
    ax1.set_title("(a) Ranking across 3K groups", loc="left")

    ax2.set_ylabel("Inherited-window ECE (%) — lower is better")
    ax2.set_ylim(0, 32)
    ax2.set_title("(b) Raw window calibration (zero target tuning)", loc="left")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.2)
    save_fig(fig, out, "asdb3k_shift")


def make_psd_plot(records: Path, out: Path) -> None:
    run_id, csv_rel, json_rel = PINNED_PSD
    csv_path = resolve_pinned_artifact(records, run_id, csv_rel)
    json_path = resolve_pinned_artifact(records, run_id, json_rel)
    df = pd.read_csv(csv_path)
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    if summary.get("normalization") != "dc_removed_audible_band_60_7500hz":
        raise ValueError(f"Unexpected PSD schema: {summary.get('normalization')!r}")

    f = df["freq_hz"].to_numpy()
    m = (f >= 60.0) & (f <= 7500.0)
    f = f[m]

    fig, (ax1, ax2) = _plt().subplots(1, 2, figsize=(6.9, 2.5))
    series = [
        ("mic1_ac", "#3A6EA5", "-",  "Mic 1 aircraft (n=1,954)"),
        ("mic2_ac", "#2A9D8F", "--", "Mic 2 aircraft (n=479)"),
        ("mic1_bg", "#5F6B7A", "-",  "Mic 1 background (n=4,078)"),
        ("mic2_bg", "#D9822B", "--", "Mic 2 background (n=1,062)"),
    ]
    for tag, col, ls, lbl in series:
        y = df[f"{tag}_mean_lin_db"].to_numpy()[m]
        ax1.plot(f, y, color=col, linestyle=ls, label=lbl)
    ax1.set_xscale("log")
    ax1.set_xlim(60, 7500)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Relative power / 15.6 Hz bin (dB)")
    ax1.set_title("(a) Linear-mean relative PSD (60–7500 Hz sum = 1)", loc="left")
    ax1.legend(loc="lower left", frameon=False, fontsize=6.5)

    diff_bg = df["diff_mic2_minus_mic1_bg_lin_db"].to_numpy()[m]
    diff_ac = df["diff_mic2_minus_mic1_ac_lin_db"].to_numpy()[m]
    c_bg = band_share_contrast_db(summary, "bg")
    c_ac = band_share_contrast_db(summary, "ac")
    ax2.axvspan(500, 2000, color="#FFF3E0", zorder=0, label="500–2000 Hz mid-band")
    ax2.axhline(0.0, color=MUTED, linewidth=0.8, linestyle=":")
    ax2.plot(f, diff_ac, color="#2A9D8F", label="Aircraft (Mic 2 − Mic 1, lin-mean)")
    ax2.plot(f, diff_bg, color="#D9822B", label="Background (Mic 2 − Mic 1, lin-mean)")
    ax2.set_xscale("log")
    ax2.set_xlim(60, 7500)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Relative bin difference (dB)")
    ax2.set_title("(b) Relative spectral contrast (no shared dates)", loc="left")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=6.2)
    ax2.text(
        0.98, 0.04,
        f"Band-share ratio 500–2000 Hz:\nBG {c_bg['band_500_2000hz']:+.2f} dB | AC {c_ac['band_500_2000hz']:+.2f} dB",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.2, color="#8A4B08",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#D9822B", lw=0.5, alpha=0.92),
    )

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, out, "psd_mic1_vs_mic2")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", default="records")
    ap.add_argument("--out", default="paper_journal/figures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    rec = Path(a.records)
    make_asdb3k_shift(rec, out)
    make_psd_plot(rec, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
