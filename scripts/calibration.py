"""Calibration of the window scores, and label-shift estimation with standard baselines (paper gap audit, DECISIONS 23).

Question: does calibration explain why label-free prior-shift EM works for AST and fails for the CNN (Esuli et al. 2021:
EM needs calibrated posteriors)? Everything runs on cached window scores (CPU):

Labelled source windows = the run's own test fold (in-domain, held out from training; the CNN runs cache no validation
windows, so the test fold is used for both models). The environmental recordings are never used for fitting.

1. Calibration of the raw scores on the source test-fold windows and on the environmental set: ECE (15 equal-mass bins),
   Brier score and NLL. The val windows are scored at their own aircraft share; the models are trained with a class-balanced
   loss, so their scores are first mapped to that share (prior correction) before ECE is computed. "raw" rows show the
   scores as they are.
2. Per-site aircraft-share estimates (label-free) with
     em         prior-shift EM on raw scores, training prior 0.5 (class-balanced loss)
     platt_em   Platt scaling fitted on the source test-fold windows, then EM with their aircraft share
     bbse       black-box shift estimation (Lipton et al. 2018), binary form: confusion rates at threshold 0.5 measured on
                the source test-fold windows, q = (mean prediction - FPR) / (TPR - FPR), clipped to [0, 1]
     cc         classify and count at 0.5 (naive baseline)
   Scored by absolute error against the true share, and by F1 / FPR when deciding at the adjusted posterior 0.5.
3. HMM smoothing (stage 2) on Platt-calibrated scores vs raw scores: pooled env AP.

Usage: python scripts/calibration.py --variants ast cnn_mfcc --out results/calibration.md
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
from deploy_threshold import logit, metrics  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metaast.adapt import SOURCE_PRIOR, em_prior, hmm_posterior  # noqa: E402

EPS = 1e-6
N_BINS = 15


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> float:
    """Expected calibration error with equal-mass bins (Nixon et al. 2019)."""
    if len(p) == 0:
        return float("nan")
    order = np.argsort(p)
    err = 0.0
    for idx in np.array_split(order, min(n_bins, len(p))):
        if len(idx):
            err += len(idx) * abs(p[idx].mean() - y[idx].mean())
    return float(err / len(p))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def nll(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def shift_prior(p: np.ndarray, src: float, dst: float) -> np.ndarray:
    """Re-weight posteriors from prior src to prior dst (Saerens et al. 2002, eq. 2.4)."""
    a = (dst / src) * p
    b = ((1 - dst) / (1 - src)) * (1 - p)
    return a / (a + b)


class Platt:
    """Logistic regression on the logit of the score, fitted on labelled source validation windows."""

    def __init__(self, y: np.ndarray, p: np.ndarray):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return self.m.predict_proba(logit(p)[:, None])[:, 1]


def bbse_share(p_val: np.ndarray, y_val: np.ndarray, p_site: np.ndarray, thr: float = 0.5) -> float:
    tpr = float((p_val[y_val == 1] >= thr).mean())
    fpr = float((p_val[y_val == 0] >= thr).mean())
    if tpr - fpr < 1e-3:
        return float("nan")
    return float(np.clip(((p_site >= thr).mean() - fpr) / (tpr - fpr), 0.0, 1.0))


def threshold_for_share(src: float, t: float) -> float:
    """Score threshold at which the posterior re-weighted from src to t equals 0.5."""
    t = float(np.clip(t, EPS, 1 - EPS))
    return 1.0 / (1.0 + (t / src) / ((1 - t) / (1 - src)))


def run(variants: list[str], records: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = analyse.collect(records)
    cal_rows, share_rows, hmm_rows = [], [], []
    for _, r in df[df["variant"].isin(variants)].iterrows():
        fe, fv = analyse._pred_file(r, "env"), analyse._pred_file(r, "clips")
        if fe is None or fv is None:
            continue
        v = pd.read_csv(fv)
        v = v[v["split"].isin(["test", "test_fold"])]  # labelled source windows cached for every model
        if v.empty:
            continue
        yv, pv = v["label"].to_numpy().astype(int), v["score"].to_numpy().astype(float)
        e = pd.read_csv(fe).sort_values(["filename", "window_start"])
        ye, pe = e["label"].to_numpy().astype(int), e["score"].to_numpy().astype(float)
        platt = Platt(yv, pv)
        val_share = float(yv.mean())
        key = {"variant": r["variant"], "fold": r["fold"], "seed": r["seed"]}
        ys, raw_post, cal_post = [], [], []
        pe_raw_em, pe_platt_em = [], []
        for site, g in e.groupby("filename"):
            y, p = g["label"].to_numpy().astype(int), g["score"].to_numpy().astype(float)
            pc = platt(p)
            thr_em, t_em = em_prior(p, SOURCE_PRIOR)
            thr_pe, t_pe = em_prior(pc, val_share)
            t_bb = bbse_share(pv, yv, p)
            t_cc = float((p >= 0.5).mean())
            for m, t, q, thr in (("em", t_em, p, thr_em), ("platt_em", t_pe, pc, thr_pe),
                                 ("bbse", t_bb, p, threshold_for_share(SOURCE_PRIOR, t_bb) if np.isfinite(t_bb) else 0.5),
                                 ("cc", t_cc, p, 0.5)):
                share_rows.append({**key, "site": site, "method": m, "true": float(y.mean()), "est": t,
                                   "abs_err": abs(t - float(y.mean())), **metrics(y, q, thr)})
            ys.append(y)
            pe_raw_em.append(shift_prior(p, SOURCE_PRIOR, t_em))
            pe_platt_em.append(shift_prior(pc, val_share, t_pe))
            raw_post.append(hmm_posterior(p, SOURCE_PRIOR, 6.0, site_prior=t_em)[0])
            cal_post.append(hmm_posterior(pc, val_share, 6.0, site_prior=t_pe)[0])
        yc = np.concatenate(ys)
        pe_platt = platt(pe)
        pe_platt_bal = shift_prior(pe_platt, val_share, SOURCE_PRIOR)
        for name, qv, qe, ye_eval in (
            ("raw", pv, pe, ye),
            ("prior-corrected", shift_prior(pv, SOURCE_PRIOR, val_share), None, ye),
            ("raw + em", None, np.concatenate(pe_raw_em), yc),
            ("platt", platt(pv), pe_platt, ye),
            ("platt (bal 0.5)", shift_prior(platt(pv), val_share, SOURCE_PRIOR), pe_platt_bal, ye),
            ("platt + em", None, np.concatenate(pe_platt_em), yc),
        ):
            row = {**key, "scores": name}
            if qv is not None:
                row.update(val_ece=ece(yv, qv), val_brier=brier(yv, qv), val_nll=nll(yv, qv))
            if qe is not None:
                row.update(env_ece=ece(ye_eval, qe), env_brier=brier(ye_eval, qe), env_nll=nll(ye_eval, qe))
            cal_rows.append(row)
        hmm_rows.append({**key, "raw_ap": average_precision_score(ye, pe),
                         "hmm6_raw_ap": average_precision_score(yc, np.concatenate(raw_post)),
                         "hmm6_platt_ap": average_precision_score(yc, np.concatenate(cal_post))})
    return pd.DataFrame(cal_rows), pd.DataFrame(share_rows), pd.DataFrame(hmm_rows)


def report(cal: pd.DataFrame, share: pd.DataFrame, hmm: pd.DataFrame) -> str:
    def ms(s: pd.Series, k: float = 100.0, d: int = 2) -> str:
        s = s.dropna()
        return f"{k * s.mean():.{d}f} ± {k * s.std(ddof=1):.{d}f}" if len(s) > 1 else (f"{k * s.mean():.{d}f}" if len(s) else "")

    out = ["## Calibration of window scores (mean ± SD over runs)", "",
           "ECE: 15 equal-mass bins, in %. Brier and NLL x100. 'src' = labelled source windows (the run's test fold). "
           "'prior-corrected' maps the class-balanced scores to the source aircraft share; 'platt' is fitted on the same "
           "source windows, so its src columns are in-sample.", "",
           "| Variant | Scores | src ECE | src Brier | src NLL | env ECE | env Brier | env NLL | runs |",
           "|---|---|---|---|---|---|---|---|---|"]
    for (v, s), g in cal.groupby(["variant", "scores"], sort=False):
        out.append(f"| {v} | {s} | {ms(g['val_ece'])} | {ms(g['val_brier'])} | {ms(g['val_nll'])} | "
                   f"{ms(g.get('env_ece', pd.Series(dtype=float)))} | {ms(g.get('env_brier', pd.Series(dtype=float)))} | "
                   f"{ms(g.get('env_nll', pd.Series(dtype=float)))} | {len(g)} |")
    out += ["", "## Label-free aircraft-share estimation per recording (mean over runs x 6 recordings)", "",
            "| Variant | Method | abs. error of share (points) | FPR % | FNR % | F1 % | false alarms / h | runs x sites |",
            "|---|---|---|---|---|---|---|---|"]
    for (v, m), g in share.groupby(["variant", "method"], sort=False):
        out.append(f"| {v} | {m} | {100 * g['abs_err'].mean():.1f} | {100 * g['fpr'].mean():.1f} | "
                   f"{100 * g['fnr'].mean():.1f} | {100 * g['f1'].mean():.1f} | {g['fa_per_h'].mean():.0f} | {len(g)} |")
    out += ["", "Per recording: true aircraft share vs estimates (%, mean over runs):", "",
            "| Variant | Recording | true | em | platt_em | bbse | cc |", "|---|---|---|---|---|---|---|"]
    piv = share.groupby(["variant", "site", "method"])["est"].mean().unstack()
    tru = share.groupby(["variant", "site"])["true"].mean()
    for (v, s), row in piv.iterrows():
        out.append(f"| {v} | {s} | {100 * tru[(v, s)]:.1f} | " + " | ".join(
            f"{100 * row.get(m, np.nan):.1f}" for m in ("em", "platt_em", "bbse", "cc")) + " |")
    out += ["", "## Stage 2 (HMM, 30-s events) on raw vs Platt-calibrated scores: pooled env AP % (mean ± SD over runs)", "",
            "| Variant | raw | HMM on raw | HMM on Platt | runs |", "|---|---|---|---|---|"]
    for v, g in hmm.groupby("variant", sort=False):
        out.append(f"| {v} | {ms(g['raw_ap'])} | {ms(g['hmm6_raw_ap'])} | {ms(g['hmm6_platt_ap'])} | {len(g)} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["ast", "cnn_mfcc"])
    ap.add_argument("--records", default="records")
    ap.add_argument("--out", default="results/calibration.md")
    a = ap.parse_args(argv)
    cal, share, hmm = run(a.variants, Path(a.records))
    if cal.empty:
        print("no runs with both validation and environmental predictions found")
        return 1
    md = report(cal, share, hmm)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md + "\n")
    share.to_csv(out.with_name(out.stem + "_shares.csv"), index=False)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
