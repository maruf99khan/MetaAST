"""Label-free threshold adaptation for deployment on continuous recordings (paper contribution 1).

Problem: a decision threshold chosen on the in-domain validation fold transfers badly to real continuous audio (the CNN
reaches ~48 % false-alarm rate on the environmental set). Here every environmental recording is treated as one deployment
site. Each method sees only that recording's UNLABELED scores (plus source-side quantities such as the validation threshold
and the training prior); labels are used only to score the result.

Methods
  val      threshold chosen on the validation fold (what a deployed model would use today)
  half     plain 0.5
  em       prior-shift EM (Saerens, Latinne & Decaestecker 2002): estimate the site's aircraft prior from unlabeled
           posteriors, re-weight them, decide at adjusted posterior 0.5
  gmm      2-component Gaussian mixture on logit scores of the site; threshold where the high component's posterior = 0.5
  otsu     Otsu's between-class-variance threshold on logit scores of the site
  oracle   best-F1 threshold using the site's labels (upper bound, not reachable in deployment)

Output: markdown table (mean over runs and sites) with FPR, FNR, F1 and false alarms per hour, plus a per-site CSV.

Usage: python scripts/deploy_threshold.py --variants ast cnn_mfcc --out results/deploy_threshold.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metaast.adapt import SOURCE_PRIOR, em_prior, hmm_posterior  # noqa: E402

WINDOW_SEC = 5.0
EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def em_prior_threshold(p: np.ndarray, prior_src: float, iters: int = 200, tol: float = 1e-8) -> tuple[float, float]:
    """Saerens et al. (2002) prior-shift EM; see metaast.adapt.em_prior. Returns (score threshold, target prior)."""
    return em_prior(p, prior_src, iters, tol)


def gmm_threshold(p: np.ndarray, seed: int = 0) -> float:
    """Two-component 1-D GMM on logits; threshold = point between the means where the upper component's posterior is 0.5."""
    from sklearn.mixture import GaussianMixture

    z = logit(p).reshape(-1, 1)
    g = GaussianMixture(2, random_state=seed, n_init=3).fit(z)
    hi = int(np.argmax(g.means_.ravel()))
    lo_m, hi_m = float(g.means_.ravel().min()), float(g.means_.ravel().max())
    grid = np.linspace(lo_m, hi_m, 2001).reshape(-1, 1)
    post = g.predict_proba(grid)[:, hi]
    k = int(np.argmin(np.abs(post - 0.5)))
    return float(1 / (1 + np.exp(-grid[k, 0])))


def otsu_threshold(p: np.ndarray, bins: int = 256) -> float:
    z = logit(p)
    hist, edges = np.histogram(z, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w = hist.astype(float) / hist.sum()
    w0 = np.cumsum(w)
    m0 = np.cumsum(w * mids)
    mt = m0[-1]
    w1 = 1 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 - m0) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = -1
    return float(1 / (1 + np.exp(-mids[int(np.argmax(between))])))


def oracle_threshold(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, EPS)
    return float(thr[int(np.argmax(f1[:-1]))]) if len(thr) else 0.5


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    hours = len(y) * WINDOW_SEC / 3600
    return {"thr": thr,
            "fpr": fp / max((y == 0).sum(), 1),
            "fnr": fn / max((y == 1).sum(), 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "fa_per_h": fp / hours}


PRIOR = SOURCE_PRIOR  # set by --prior; the effective training prior of the scores (0.5 under class-balanced loss)


def source_prior(j: dict) -> float:
    """Training prior the scores correspond to. All models use a class-balanced loss, so this is 0.5 (see adapt.py)."""
    return PRIOR


def run(variants: list[str], records: Path) -> pd.DataFrame:
    df = analyse.collect(records)
    rows = []
    for _, r in df[df["variant"].isin(variants)].iterrows():
        f = analyse._pred_file(r, "env")
        if f is None:
            continue
        j = json.loads(Path(r["json"]).read_text())
        thr_val = (j.get("threshold") or {}).get("segment", j.get("val", {}).get("window_threshold"))
        if thr_val is None:
            continue
        e = pd.read_csv(f)
        for site, g in e.groupby("filename"):
            y, p = g["label"].to_numpy().astype(int), g["score"].to_numpy().astype(float)
            thr_em, t_hat = em_prior_threshold(p, source_prior(j))
            thrs = {"val": float(thr_val), "half": 0.5, "em": thr_em, "gmm": gmm_threshold(p),
                    "otsu": otsu_threshold(p), "oracle": oracle_threshold(y, p)}
            for m, t in thrs.items():
                rows.append({"variant": r["variant"], "fold": r["fold"], "seed": r["seed"], "site": site,
                             "method": m, "true_prior": float(y.mean()), "em_prior": t_hat, **metrics(y, p, t)})
    return pd.DataFrame(rows)


def table(res: pd.DataFrame) -> str:
    order = ["val", "half", "em", "gmm", "otsu", "oracle"]
    out = ["## Label-free threshold adaptation per recording (mean over runs x 6 recordings)", "",
           "| Variant | Method | FPR % | FNR % | F1 % | False alarms / h | runs x sites |", "|---|---|---|---|---|---|---|"]
    for v, gv in res.groupby("variant"):
        for m in order:
            g = gv[gv["method"] == m]
            if g.empty:
                continue
            out.append(f"| {v} | {m} | {100 * g['fpr'].mean():.1f} | {100 * g['fnr'].mean():.1f} | {100 * g['f1'].mean():.1f} | "
                       f"{g['fa_per_h'].mean():.0f} | {len(g)} |")
    em = res[res["method"] == "em"]
    if not em.empty:
        out += ["", "EM prior estimate vs true aircraft share per recording (mean over runs):", "",
                "| Variant | Recording | true % | EM estimate % |", "|---|---|---|---|"]
        for (v, s), g in em.groupby(["variant", "site"]):
            out.append(f"| {v} | {s} | {100 * g['true_prior'].mean():.1f} | {100 * g['em_prior'].mean():.1f} |")
    return "\n".join(out)


def temporal(variants: list[str], records: Path, durations=(3, 6, 12)) -> str:
    """Stage 2: temporal smoothing of each site's window scores, still label-free.
    med5 = median filter (5 windows) on logits, decided at the site's EM threshold; hmmD = HMM posterior with an assumed
    mean aircraft event of D windows (5 s each), decided at 0.5. AP is pooled over the 6 sites per run."""
    from scipy.ndimage import median_filter
    from sklearn.metrics import average_precision_score

    df = analyse.collect(records)
    rows = []
    for _, r in df[df["variant"].isin(variants)].iterrows():
        f = analyse._pred_file(r, "env")
        if f is None:
            continue
        e = pd.read_csv(f).sort_values(["filename", "window_start"])
        outs: dict[str, list] = {}
        ys = []
        for _, g in e.groupby("filename"):
            y, p = g["label"].to_numpy().astype(int), g["score"].to_numpy().astype(float)
            ys.append(y)
            thr, pi = em_prior(p, PRIOR)
            outs.setdefault("raw (EM thr)", []).append((p, thr))
            outs.setdefault("med5 (EM thr)", []).append((1 / (1 + np.exp(-median_filter(logit(p), 5))), thr))
            for d in durations:
                outs.setdefault(f"hmm{d}", []).append((hmm_posterior(p, PRIOR, d, site_prior=pi)[0], 0.5))
        yc = np.concatenate(ys)
        for m, lst in outs.items():
            ms = [metrics(y, q, t) for y, (q, t) in zip(ys, lst)]
            rows.append({"variant": r["variant"], "method": m,
                         "ap": average_precision_score(yc, np.concatenate([q for q, _ in lst])),
                         **{k: np.mean([x[k] for x in ms]) for k in ("fpr", "fnr", "f1", "fa_per_h")}})
    t = pd.DataFrame(rows)
    out = ["## Temporal smoothing per site (label-free; mean over runs)", "",
           "| Variant | Method | env AP % | FPR % | FNR % | F1 % | False alarms / h |", "|---|---|---|---|---|---|---|"]
    for (v, m), g in t.groupby(["variant", "method"], sort=False):
        out.append(f"| {v} | {m} | {100 * g['ap'].mean():.2f} | {100 * g['fpr'].mean():.1f} | {100 * g['fnr'].mean():.1f} | "
                   f"{100 * g['f1'].mean():.1f} | {g['fa_per_h'].mean():.1f} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["ast", "cnn_mfcc"])
    ap.add_argument("--records", default="records")
    ap.add_argument("--out", default="results/deploy_threshold.md")
    ap.add_argument("--prior", type=float, default=SOURCE_PRIOR,
                    help="training prior of the scores (0.5 = class-balanced loss; 0.33 = old, wrong value)")
    a = ap.parse_args(argv)
    global PRIOR
    PRIOR = a.prior
    res = run(a.variants, Path(a.records))
    if res.empty:
        print("no runs with environmental predictions found")
        return 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    md = table(res) + "\n\n" + temporal(a.variants, Path(a.records))
    Path(a.out).write_text(md + "\n")
    res.to_csv(Path(a.out).with_suffix(".csv"), index=False)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
