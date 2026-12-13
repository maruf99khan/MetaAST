"""Every data figure of the paper, rebuilt from records/ (no number is typed by hand).

Figures (vector PDF, written to paper/figures/):
  curves.pdf         learning curves of AST (queue F: 5 folds, 15 fixed epochs): training / validation loss and accuracy
  per_recording.pdf  environmental AP per recording, AST vs CNN-MFCC (mean +- SD over 15 runs)
  data_eff.pdf       environmental AP vs share of training clips, AST vs CNN-MFCC
  reliability.pdf    reliability diagram on the environmental windows, AST vs CNN-MFCC (equal-mass bins, pooled runs)
  confusion.pdf      environmental confusion matrices (row-normalised, pooled over 15 runs) at the validation threshold
                     and at the label-free EM threshold, AST and CNN-MFCC
  audibility.pdf     window miss rate of aircraft clips by ADS-B altitude quartile, AST vs CNN-MFCC

Usage: python scripts/paper_figs.py --records records --out paper/figures
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
from calibration import ece  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metaast.adapt import SOURCE_PRIOR, em_prior  # noqa: E402

# Palette validated with the dataviz validator (light surface): lightness band, chroma, CVD and normal-vision separation pass.
# Orange is below 3:1 contrast, so every figure also labels series directly or with distinct markers.
C = {"ast": "#3A6EA5", "cnn_mfcc": "#D9822B", "third": "#2A9D8F"}
NAME = {"ast": "AST (fine-tuned)", "cnn_mfcc": "CNN-MFCC"}
INK, MUTED, GRID = "#1F2933", "#5F6B7A", "#E4E7EB"
COL_W, FULL_W = 3.3, 6.75  # ACL column / text width in inches


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"], "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


# ----------------------------------------------------------------------------------------------------------- curves
def curves(records: Path, out: Path) -> None:
    hist = []
    for js in sorted(glob.glob(str(records / "runs" / "*ast_curves_s0_f*" / "files" / "**" / "*.json"), recursive=True)):
        j = json.loads(Path(js).read_text())
        if "history" not in j or "val_loss" not in j["history"][0]:
            continue
        for h in j["history"]:
            hist.append({"fold": j["fold"], **{k: h[k] for k in ("epoch", "loss", "val_loss", "train_acc", "val_acc")}})
    if not hist:
        print("no learning-curve runs (ast_curves) found")
        return
    h = pd.DataFrame(hist)
    panels = [("loss", "Training loss"), ("val_loss", "Validation loss"),
              ("train_acc", "Training accuracy"), ("val_acc", "Validation accuracy")]
    fig, axs = plt.subplots(2, 2, figsize=(COL_W, 2.6), sharex=True)
    for ax, (k, title) in zip(axs.flat, panels):
        for _, g in h.groupby("fold"):
            ax.plot(g["epoch"] + 1, g[k], color=C["ast"], alpha=0.25, linewidth=0.8)
        m = h.groupby("epoch")[k].mean()
        ax.plot(m.index + 1, m.values, color=C["ast"], linewidth=1.8)
        ax.set_title(title, loc="left")
        if "acc" in k:
            ax.set_ylim(0.8, 1.005)
    for ax in axs[1]:
        ax.set_xlabel("Epoch")
    axs[0, 0].text(0.97, 0.9, "thin: folds 1-5\nthick: mean", transform=axs[0, 0].transAxes, ha="right", va="top",
                   fontsize=6, color=MUTED)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6)
    save(fig, out, "curves")


# --------------------------------------------------------------------------------------------- env predictions
def env_runs(records: Path, variant: str) -> list[tuple[dict, pd.DataFrame]]:
    df = analyse.collect(records)
    runs = []
    for _, r in df[df["variant"] == variant].iterrows():
        f = analyse._pred_file(r, "env")
        if f is None:
            continue
        runs.append((json.loads(Path(r["json"]).read_text()), pd.read_csv(f).sort_values(["filename", "window_start"])))
    return runs


def per_recording(records: Path, out: Path) -> None:
    from sklearn.metrics import average_precision_score

    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    recs = [f"{i}_AUDIO.wav" for i in range(1, 7)]
    x = np.arange(len(recs))
    for off, (v, marker) in zip((-0.12, 0.12), (("ast", "o"), ("cnn_mfcc", "s"))):
        aps = []
        for _, e in env_runs(records, v):
            aps.append([average_precision_score(e.loc[e["filename"] == r, "label"],
                                                e.loc[e["filename"] == r, "score"]) * 100 for r in recs])
        a = np.array(aps)
        ax.errorbar(x + off, a.mean(0), yerr=a.std(0, ddof=1), fmt=marker, color=C[v], markersize=4.5, capsize=2,
                    elinewidth=1, label=f"{NAME[v]} (n={len(a)})")
    ax.axvspan(3.6, 4.4, color=GRID, zorder=0)
    ax.text(4, 52, "off-site\naudio", ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.set_xticks(x, [str(i) for i in range(1, 7)])
    ax.set_xlabel("Environmental recording")
    ax.set_ylabel("AP (%)")
    ax.set_ylim(50, 101)
    ax.legend(loc="lower left", frameon=False)
    save(fig, out, "per_recording")


def data_eff(records: Path, out: Path) -> None:
    df = analyse.collect(records)
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    for v, marker in (("ast", "o"), ("cnn_mfcc", "s")):
        xs, ms, sds, ns = [], [], [], []
        for frac, lab in ((10, f"{v}_frac10"), (25, f"{v}_frac25"), (50, f"{v}_frac50"), (100, v)):
            g = df[df["variant"] == lab]
            vals = g["env_ap"].dropna() * 100 if "env_ap" in g else pd.Series(dtype=float)
            if len(vals):
                xs.append(frac)
                ms.append(vals.mean())
                sds.append(vals.std(ddof=1))
                ns.append(len(vals))
        ax.errorbar(xs, ms, yerr=sds, fmt=f"-{marker}", color=C[v], markersize=4.5, capsize=2, elinewidth=1,
                    label=NAME[v])
        ax.annotate(NAME[v], (xs[-1], ms[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7,
                    color=INK)
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    ax.minorticks_off()
    ax.set_xlim(8, 210)
    ax.set_xlabel("Training clips used (%)")
    ax.set_ylabel("Env. AP (%)")
    save(fig, out, "data_eff")


def reliability(records: Path, out: Path, n_bins: int = 15) -> None:
    fig, ax = plt.subplots(figsize=(COL_W * 0.62, COL_W * 0.62))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8, linestyle="--")
    for v, marker in (("ast", "o"), ("cnn_mfcc", "s")):
        runs = env_runs(records, v)
        y = np.concatenate([e["label"].to_numpy() for _, e in runs]).astype(float)
        p = np.concatenate([e["score"].to_numpy() for _, e in runs]).astype(float)
        order = np.argsort(p)
        bins = np.array_split(order, n_bins)
        ax.plot([p[b].mean() for b in bins], [y[b].mean() for b in bins], f"-{marker}", color=C[v], markersize=4,
                label=f"{NAME[v].split(' ')[0]}: ECE {100 * ece(y, p, n_bins):.1f}% (pooled)")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed aircraft share")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, fontsize=6, handlelength=1.5, borderaxespad=0)
    save(fig, out, "reliability")


def confusion(records: Path, out: Path) -> None:
    fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 1.75))
    k = 0
    for v in ("ast", "cnn_mfcc"):
        runs = env_runs(records, v)
        for mode in ("validation threshold", "label-free EM threshold"):
            cm = np.zeros((2, 2))
            for j, e in runs:
                thr_val = (j.get("threshold") or {}).get("segment", j.get("val", {}).get("window_threshold"))
                for _, g in e.groupby("filename"):
                    y, p = g["label"].to_numpy().astype(int), g["score"].to_numpy()
                    t = float(thr_val) if mode.startswith("validation") else em_prior(p, SOURCE_PRIOR)[0]
                    pr = (p >= t).astype(int)
                    for a in (0, 1):
                        for b in (0, 1):
                            cm[a, b] += np.sum((y == a) & (pr == b))
            rates = cm / cm.sum(1, keepdims=True)
            ax = axs[k]
            ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            for a in (0, 1):
                for b in (0, 1):
                    ax.text(b, a, f"{100 * rates[a, b]:.1f}%", ha="center", va="center", fontsize=7,
                            color="white" if rates[a, b] > 0.55 else INK)
            ax.set_xticks([0, 1], ["bg", "aircraft"])
            ax.set_yticks([0, 1], ["bg", "aircraft"] if k == 0 else ["", ""])
            ax.set_xlabel("Predicted")
            if k == 0:
                ax.set_ylabel("True")
            ax.set_title(f"{NAME[v].split(' ')[0]}\n{mode}", fontsize=7)
            for s in ax.spines.values():
                s.set_visible(False)
            k += 1
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, out, "confusion")


def audibility(records: Path, out: Path) -> None:
    files = sorted(glob.glob(str(records / "runs" / "*audibility*" / "files" / "**" / "audibility.csv"), recursive=True))
    if not files:
        print("no audibility run found")
        return
    a = pd.read_csv(files[-1])
    cats = list(pd.unique(a.sort_values("altitude")["altitude_bin"]))
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    x = np.arange(len(cats))
    for off, (v, marker) in zip((-0.12, 0.12), (("ast", "o"), ("cnn_mfcc", "s"))):
        g = a[a["variant"] == v].groupby("altitude_bin")["win_miss"].agg(["mean", "count", "std"]).reindex(cats)
        se = g["std"] / np.sqrt(g["count"])
        ax.errorbar(x + off, 100 * g["mean"], yerr=196 * se, fmt=f"-{marker}", color=C[v], markersize=4.5, capsize=2,
                    elinewidth=1, label=NAME[v])
    labels = ["<3100", "3100-3275", "3275-3500", ">3500"] if len(cats) == 4 else [str(c) for c in cats]
    ax.set_xticks(x, labels)
    ax.set_xlabel("ADS-B altitude quartile (ft)")
    ax.set_ylabel("Window miss rate (%)")
    ax.legend(loc="upper left", frameon=False)
    save(fig, out, "audibility")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", default="records")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    rec = Path(a.records)
    for fn in (curves, per_recording, data_eff, reliability, confusion, audibility):
        fn(rec, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
