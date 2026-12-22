#!/usr/bin/env python
"""Stage 3 results (label-free self-training; one model adapted on half of every recording, with labelled source batches
mixed in 1:1, i.e. pooled transductive self-training with source replay): source vs self-trained environmental AP, raw and with the
label-free HMM decision (paper contribution 3). The HMM here uses the corrected training prior 0.5 (adapt.SOURCE_PRIOR);
the recorded runs built their pseudo-labels with the old 0.33 (adapt.LEGACY_SOURCE_PRIOR), for AST and the CNN control, over every recorded fold x seed.

Reads records/runs/*/files/**/*_env_selftrain_pred.csv (score_src = source model, score = adapted model; every window
is scored by a model that never saw it) and the run JSONs for n_train / n_test. Writes results/selftrain.md.
Paired corrected repeated-CV t-test (Nadeau & Bengio) on the fold x seed differences, as in analyse.py.

  python scripts/selftrain_table.py --out results/selftrain.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metaast import adapt, metrics, stats  # noqa: E402

# (glob, st_prior): st_prior None = runs before 2026-12-13 (pseudo-labels used the 0.33 dataset prior), 0.5 = corrected
GROUPS = {"AST (pseudo-label prior 0.33)": ("ast_f*_s*_env_selftrain_pred.csv", None),
          "AST (pseudo-label prior 0.5)": ("ast_f*_s*_env_selftrain_pred.csv", 0.5),
          "CNN-MFCC": ("cnn_mfcc_st_f*_s*_env_selftrain_pred.csv", None),
          "CNN-MFCC (pseudo-label prior 0.5)": ("cnn_mfcc_f*_s*_env_selftrain_pred.csv", 0.5)}


def hmm_ap(df: pd.DataFrame, col: str) -> float:
    """Env AP of the per-recording HMM posterior (unlabeled scores only), over both halves of every recording."""
    parts = []
    for _, g in df.sort_values(["filename", "window_start"]).groupby("filename"):
        post, _ = adapt.hmm_posterior(g[col].to_numpy())
        parts.append(pd.DataFrame({"label": g["label"].to_numpy(), "post": post}))
    p = pd.concat(parts)
    return metrics.average_precision(p["label"], p["post"])


def collect(records: Path, pattern: str, st_prior: float | None = None) -> pd.DataFrame:
    rows = []
    for csv in sorted(records.glob(f"runs/*/files/**/{pattern}")):
        js = csv.with_name(csv.name.replace("_env_selftrain_pred.csv", ".json"))
        if not js.exists():
            continue
        j = json.loads(js.read_text())
        if "selftrain" not in j:
            continue
        run_prior = j.get("args", {}).get("st_prior", j.get("selftrain", {}).get("settings", {}).get("st_prior"))
        if run_prior != st_prior:
            continue
        df = pd.read_csv(csv)
        r = {"fold": int(j["fold"]), "seed": int(j["seed"]), "n_train": int(j["n_train"]), "n_test": int(j["n_test"]),
             "raw_src": metrics.average_precision(df["label"], df["score_src"]),
             "raw_st": metrics.average_precision(df["label"], df["score"]),
             "hmm_src": hmm_ap(df, "score_src"), "hmm_st": hmm_ap(df, "score")}
        # Per recording and per direction (half A = first half in time, B = second; AtoB = adapt on the past, score the
        # future, the only direction a deployed system could run). Raw scores only.
        for rec, g in df.groupby("filename"):
            if g["label"].nunique() == 2:
                r[f"src@{rec}"] = metrics.average_precision(g["label"], g["score_src"])
                r[f"st@{rec}"] = metrics.average_precision(g["label"], g["score"])
        for sp, g in (df.groupby("split") if "split" in df.columns else []):
            r[f"src@{sp}"] = metrics.average_precision(g["label"], g["score_src"])
            r[f"st@{sp}"] = metrics.average_precision(g["label"], g["score"])
        rows.append(r)
    out = pd.DataFrame(rows)
    return out.sort_values(["seed", "fold"]).drop_duplicates(["seed", "fold"], keep="last") if len(out) else out


def row(name: str, df: pd.DataFrame, src: str, st: str, label: str) -> str:
    d = (df[st] - df[src]).to_numpy() * 100
    seeds = sorted(df["seed"].unique())
    t = stats.corrected_repeated_cv_ttest(d, int(df["n_train"].mean()), int(df["n_test"].mean()), k=5, r=len(seeds))
    ci = stats.corrected_ci(d, int(df["n_train"].mean()), int(df["n_test"].mean()), k=5, r=len(seeds))
    return (f"| {name} | {label} | {df[src].mean()*100:.2f} | {df[st].mean()*100:.2f} | {d.mean():+.2f} | "
            f"{int((d > 0).sum())}/{len(d)} | {t['p']:.4f} | [{ci['lo']:+.2f}, {ci['hi']:+.2f}] |")


def fold_mean_row(name: str, df: pd.DataFrame, src: str, st: str, label: str) -> str:
    """Stricter test (DECISIONS 18): average the seeds within each fold first, then the corrected t-test with df = 4."""
    g = df.groupby("fold")[[src, st]].mean()
    d = (g[st] - g[src]).to_numpy() * 100
    t = stats.corrected_repeated_cv_ttest(d, int(df["n_train"].mean()), int(df["n_test"].mean()), k=5, r=1)
    ci = stats.corrected_ci(d, int(df["n_train"].mean()), int(df["n_test"].mean()), k=5, r=1)
    return (f"| {name} | {label}, seed-averaged folds (df 4) | {g[src].mean()*100:.2f} | {g[st].mean()*100:.2f} | "
            f"{d.mean():+.2f} | {int((d > 0).sum())}/{len(d)} | {t['p']:.4f} | [{ci['lo']:+.2f}, {ci['hi']:+.2f}] |")


def breakdown(name: str, df: pd.DataFrame) -> list[str]:
    """Per recording and per direction: mean raw AP over runs, source vs self-trained, and runs improved."""
    out = []
    keys = sorted({c.split("@", 1)[1] for c in df.columns if c.startswith("src@")})
    for k in keys:
        a, b = df[f"src@{k}"], df[f"st@{k}"]
        ok = a.notna() & b.notna()
        d = (b[ok] - a[ok]) * 100
        out.append(f"| {name} | {k} | {a[ok].mean()*100:.2f} | {b[ok].mean()*100:.2f} | {d.mean():+.2f} | "
                   f"{int((d > 0).sum())}/{int(ok.sum())} |")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", default="records")
    p.add_argument("--out", default="results/selftrain.md")
    a = p.parse_args(argv)
    lines = ["# Stage 3: label-free self-training (generated by scripts/selftrain_table.py)", "",
             "One model per fold x seed, adapted on one time-half of all six recordings together, with labelled source "
             "batches mixed in 1:1 (pooled transductive self-training with source replay; not per-site, not source-free). "
             "HMM rows use the corrected training prior 0.5.", "",
             "Environmental AP in points; every window scored by a model that never saw it. Paired corrected "
             "repeated-CV t-test over fold x seed pairs, 90 % corrected CI of the mean difference.", "",
             "| Model | Decision | Source AP | Self-trained AP | Mean diff | Wins | p | 90 % CI |", "|---|---|---|---|---|---|---|---|"]
    per_site = ["", "## Per recording and per direction (raw scores, mean over runs)", "",
                "Recording 5 contains the dataset's only off-site audio (its first 30 min, location 2, mostly road traffic); "
                "the other recordings are from the training site. env_st_AtoB = adapt on the first half, score the second "
                "(causal); BtoA = the reverse.", "",
                "| Model | Recording / direction | Source AP | Self-trained AP | Mean diff | Runs improved |",
                "|---|---|---|---|---|---|"]
    per_seed = ["", "## Per seed (mean over 5 folds)", "", "| Model | Seed | raw src | raw self-trained | HMM src | HMM self-trained |", "|---|---|---|---|---|---|"]
    for name, (pat, prior) in GROUPS.items():
        df = collect(Path(a.records), pat, prior)
        if df.empty:
            continue
        lines += [row(name, df, "raw_src", "raw_st", "raw score"), row(name, df, "hmm_src", "hmm_st", "+ HMM"),
                  fold_mean_row(name, df, "raw_src", "raw_st", "raw score"),
                  fold_mean_row(name, df, "hmm_src", "hmm_st", "+ HMM")]
        per_site += breakdown(name, df)
        for s, g in df.groupby("seed"):
            per_seed.append(f"| {name} | {s} | {g['raw_src'].mean()*100:.2f} | {g['raw_st'].mean()*100:.2f} | "
                            f"{g['hmm_src'].mean()*100:.2f} | {g['hmm_st'].mean()*100:.2f} |")
        lines.append(f"<!-- {name}: {len(df)} runs -->")
    text = "\n".join(lines + per_site + per_seed) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
