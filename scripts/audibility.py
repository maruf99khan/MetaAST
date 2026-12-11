"""Audibility curves: which aircraft does each detector hear? (paper contribution 2: metadata as an evaluation lens)

ADS-B metadata did not help as a model input (RQ3/RQ4 negative). Here it is used to explain detection instead: every
cross-validation aircraft clip is scored once per seed by the model whose test fold contains it (out-of-fold
predictions), and miss rates are broken down by altitude, maximum take-off weight (MTOW), engine type and engine count.

Per clip: score = mean over seeds of the clip's max window score; missed = score < 0.5. Per window: share of 5-s windows
below 0.5 (sensitive to the aircraft fading in and out of the crop).
Also fits a logistic regression of 'clip missed' on log10(altitude) per model to give one slope per detector.

Needs sample_meta.csv (on Kaggle: /kaggle/working/data/sample_meta.csv after scripts/kaggle_setup.py).
Usage: python scripts/audibility.py --meta /kaggle/working/data/sample_meta.csv --variants ast cnn_mfcc \
           --out results/audibility.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import analyse  # noqa: E402
from metaast import fields as F  # noqa: E402

TEST_SPLITS = {"test", "test_fold"}
MTOW_BINS = [0, 5700, 50000, np.inf]  # kg: light (< 5.7 t), medium, heavy (ICAO-style split)
MTOW_LABELS = ["light <5.7 t", "medium 5.7-50 t", "heavy >50 t"]


def out_of_fold_scores(variant: str, records: Path) -> pd.DataFrame:
    """Window scores of aircraft clips from each run's own test fold, all seeds stacked."""
    df = analyse.collect(records)
    parts = []
    for _, r in df[df["variant"] == variant].iterrows():
        f = analyse._pred_file(r, "clips")
        if f is None:
            continue
        p = pd.read_csv(f)
        p = p[p["split"].isin(TEST_SPLITS) & (p["label"] == 1)]
        parts.append(p.assign(seed=r["seed"], fold=r["fold"]))
    if not parts:
        return pd.DataFrame(columns=["filename", "window_start", "score", "seed", "fold"])
    return pd.concat(parts, ignore_index=True)


def clip_table(win: pd.DataFrame) -> pd.DataFrame:
    per_seed = win.groupby(["filename", "seed"]).agg(clip=("score", "max"), win_miss=("score", lambda s: float((s < 0.5).mean())))
    return per_seed.groupby("filename").mean().reset_index()


def add_bins(clips: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    m = meta[[c for c in [F.FILENAME, "altitude", "mtow", "engtype", "engnum"] if c in meta]].copy()
    d = clips.merge(m, left_on="filename", right_on=F.FILENAME, how="left")
    alt = pd.to_numeric(d.get("altitude"), errors="coerce")
    d["altitude_bin"] = pd.qcut(alt, 4, duplicates="drop").astype(str) if alt.notna().sum() >= 8 else "n/a"
    mt = pd.to_numeric(d.get("mtow"), errors="coerce")
    d["mtow_bin"] = pd.cut(mt, MTOW_BINS, labels=MTOW_LABELS).astype(str)
    d["engtype"] = d.get("engtype", pd.Series(index=d.index, dtype=object)).fillna("unknown").astype(str)
    d["engnum"] = pd.to_numeric(d.get("engnum"), errors="coerce").fillna(-1).astype(int).astype(str).replace("-1", "unknown")
    d["log_alt"] = np.log10(alt.clip(lower=1))
    return d


def altitude_slope(d: pd.DataFrame) -> tuple[float, float, int]:
    """Logistic regression 'missed ~ log10(altitude)': slope (log-odds per 10x altitude) and its bootstrap SE."""
    from sklearn.linear_model import LogisticRegression

    x = d[["log_alt"]].to_numpy()
    y = (d["clip"] < 0.5).astype(int).to_numpy()
    ok = np.isfinite(x[:, 0])
    x, y = x[ok], y[ok]
    if y.sum() < 2 or (1 - y).sum() < 2:
        return float("nan"), float("nan"), int(len(y))

    def fit(xx, yy):
        return float(LogisticRegression(C=1e6, max_iter=1000).fit(xx, yy).coef_[0, 0])

    rng = np.random.default_rng(0)
    boots = []
    for _ in range(200):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boots.append(fit(x[i], y[i]))
    return fit(x, y), float(np.std(boots)) if boots else float("nan"), int(len(y))


def report(per_variant: dict[str, pd.DataFrame]) -> str:
    out = ["## Audibility: miss rates of aircraft clips by ADS-B metadata (out-of-fold, mean over seeds)", "",
           "Clip missed = mean-over-seeds max window score < 0.5. Window miss = share of 5-s windows < 0.5.", ""]
    for key, title in [("altitude_bin", "Altitude (quartiles, ft)"), ("mtow_bin", "MTOW"), ("engtype", "Engine type"),
                       ("engnum", "Engine count")]:
        out += [f"### {title}", "", "| Group | n clips | " + " | ".join(f"{v} clip miss % | {v} window miss %" for v in per_variant) + " |",
                "|---|---|" + "---|---|" * len(per_variant)]
        groups = sorted(set().union(*[set(d[key].unique()) for d in per_variant.values()]))
        for g in groups:
            n = max(int((d[key] == g).sum()) for d in per_variant.values())
            cells = []
            for d in per_variant.values():
                s = d[d[key] == g]
                cells.append(f"{100 * (s['clip'] < 0.5).mean():.1f} | {100 * s['win_miss'].mean():.1f}" if len(s) else "- | -")
            out.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
        out.append("")
    out += ["### Miss probability vs altitude (logistic slope, log-odds per 10x altitude)", "", "| Variant | slope | bootstrap SE | n clips |", "|---|---|---|---|"]
    for v, d in per_variant.items():
        b, se, n = altitude_slope(d)
        out.append(f"| {v} | {b:.2f} | {se:.2f} | {n} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--variants", nargs="+", default=["ast", "cnn_mfcc"])
    ap.add_argument("--records", default=str(ROOT / "records"))
    ap.add_argument("--out", default=str(ROOT / "results" / "audibility.md"))
    a = ap.parse_args(argv)
    meta = F.load_meta(a.meta)
    per_variant = {}
    for v in a.variants:
        win = out_of_fold_scores(v, Path(a.records))
        if win.empty:
            print(f"no out-of-fold predictions for {v}")
            continue
        per_variant[v] = add_bins(clip_table(win), meta)
    if not per_variant:
        return 1
    md = report(per_variant)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md + "\n")
    pd.concat([d.assign(variant=v) for v, d in per_variant.items()]).to_csv(Path(a.out).with_suffix(".csv"), index=False)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
