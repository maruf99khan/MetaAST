#!/usr/bin/env python
"""Collect every recorded run and produce the results tables with the pre-registered statistics.

Reads records/runs/*/files/**/*.json written by scripts/train.py and scripts/cnn_baseline.py --protocol metaast.
Skips smoke tests (--tiny), the label-shuffle checks, and runs with fewer than 25 epochs allowed (timing runs).
When a (variant, fold, seed) was run more than once, the latest run that has the metric is used.

  python scripts/analyse.py                      # tables to stdout
  python scripts/analyse.py --baseline cnn_mfcc  # paired tests of every variant against the CNN
  python scripts/analyse.py --out results/tables.md

Paired tests use the corrected repeated-CV t-test (Nadeau & Bengio) on the fold x seed differences, with n_train and n_test
taken from the run JSON files (clips), and Holm correction over the comparisons shown. A comparison is only tested when both
variants have all 5 folds for the same seeds. The environmental-set block bootstrap needs the *_env_pred.csv files and is
reported by --bootstrap (seed 0 predictions of the two variants, 1-minute blocks).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metaast import stats  # noqa: E402

METRICS = {"env_ap": "Environmental AP", "cv_clip_ap": "Test-fold clip AP"}


def _label(j: dict) -> str:
    """Variant label; robustness runs (hex-grouped folds, dropped fields, ablations) get their own rows."""
    v, args = j["variant"], j.get("args", {})
    if args.get("fold_scheme") == "hex":
        v += "_hexfolds"
    fields = str(args.get("fields", "all"))
    if fields in ("sensor", "time", "weather"):
        v += f"_fields-{fields}"  # field-group ablation (playbook week 6)
    elif fields != "all":
        v += "_nohour" if "hour" not in fields.split(",") and "time" not in fields.split(",") else "_fieldsubset"
    if float(args.get("pos_control", 0) or 0) > 0:
        v += f"_posctrl{int(round(100 * float(args['pos_control'])))}"
    if j["variant"] in ("m1", "m1m2") and abs(float(args.get("lam", 0.3)) - 0.3) > 1e-9:
        v += f"_lam{float(args['lam']):g}"
    frac = j.get("train_frac", args.get("train_frac", 1.0)) or 1.0
    if float(frac) < 1:
        v += f"_frac{int(round(100 * float(frac)))}"
    for flag, tag in (("no_gate", "_nogate"), ("all_tokens", "_alltokens"), ("selftrain", "_st")):
        if args.get(flag):
            v += tag
            if flag == "selftrain" and args.get("st_prior") is not None:
                v += f"{float(args['st_prior']) * 100:02.0f}"  # _st50: pseudo-label prior 0.5 (unflagged _st runs used 0.33)
    if int(args.get("patience", 5) or 5) != 5:
        v += "_curves"  # fixed-length learning-curve runs (no early stopping); figures only, not the main tables
    if args.get("layers", "8,9,10,11") not in ("8,9,10,11", "all") or args.get("layers") == "all":
        v += f"_layers{args['layers']}".replace(",", "-")
    return v


def void_runs(root: Path) -> set[str]:
    f = root / "void_runs.txt"
    if not f.exists():
        return set()
    return {ln.split("#")[0].strip() for ln in f.read_text().splitlines() if ln.split("#")[0].strip()}


def _row(j: dict, path: Path):
    """Normalise one run JSON (train.py or cnn_baseline metaast protocol) to a table row, or None."""
    if "fold" not in j or "seed" not in j or j.get("tiny"):
        return None
    args = j.get("args", {})
    if args.get("shuffle_labels") or args.get("tiny"):
        return None
    run_name = path.parts[path.parts.index("runs") + 1]
    if "_ckpt/" in str(args.get("out", "")) or "_ckpt" in run_name:
        return None  # weight-keeping / confirmatory checkpoint reruns: never overwrite main tables
    if "variant" in j and "args" in j and int(args.get("epochs", 25)) < 25:
        return None  # timing / debugging run
    if j.get("protocol") == "metaast":  # CNN-MFCC under the MetaAST protocol
        cv, env = j.get("cv", {}).get("clip_mean", {}), j.get("env", {})
    else:
        cv, env = j.get("test_fold", {}).get("clip", {}), j.get("env", {})
    if "ap" not in cv:
        return None
    variant = _label(j) if "args" in j else j["variant"]
    if "args" not in j and "selftrain" in j and variant == "cnn_mfcc":
        sp = j["selftrain"].get("settings", {}).get("st_prior")
        variant = f"cnn_mfcc_st{int(round(float(sp) * 100)):02d}" if sp is not None else "cnn_mfcc_st"
    return {"variant": variant, "fold": int(j["fold"]), "seed": int(j["seed"]),
            "env_ap": float(env["ap"]) if "ap" in env else np.nan, "cv_clip_ap": float(cv["ap"]),
            "n_train": int(j["n_train"]), "n_test": int(j["n_test"]), "run": run_name,
            "best_epoch": j.get("best_epoch", np.nan), "json": str(path),
            "env_ap_last": float(j.get("last_epoch", {}).get("env_ap", env.get("ap", np.nan)) if "ap" in env else np.nan)
            if "last_epoch" in j else np.nan}


def collect(root: Path) -> pd.DataFrame:
    rows = []
    void = void_runs(root)
    for p in sorted(root.glob("runs/*/files/**/*.json")):
        if p.parts[p.parts.index("runs") + 1] in void:
            continue
        try:
            j = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        r = _row(j, p) if isinstance(j, dict) else None
        if r:
            rows.append(r)
    if not rows:
        return pd.DataFrame(columns=["variant", "fold", "seed", "env_ap", "cv_clip_ap", "n_train", "n_test", "run"])
    df = pd.DataFrame(rows).sort_values("run")
    out = []
    for _, g in df.groupby(["variant", "fold", "seed"]):
        out.append(g.sort_values("run").iloc[-1] if g["env_ap"].isna().all() else g[g["env_ap"].notna()].iloc[-1])
    return pd.DataFrame(out).reset_index(drop=True)


def shuffle_section(root: Path) -> str:
    """Label-shuffle sanity runs: scrambled training labels should give test-fold ROC-AUC scattered around 0.5."""
    rows = []
    for p in sorted(root.glob("runs/*/files/**/*.json")):
        try:
            j = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(j, dict) and j.get("args", {}).get("shuffle_labels") and "test_fold" in j:
            c = j["test_fold"]["clip"]
            rows.append((int(j["seed"]), float(c["roc_auc"]), float(c["ap"])))
    if not rows:
        return ""
    rows = sorted(dict(((s, (s, a, b)) for s, a, b in rows)).values())
    auc = np.array([r[1] for r in rows])
    lines = ["Label-shuffle check (AST fold 1, 1 epoch, training labels permuted; chance ROC-AUC 0.5):", "",
             "| Seed | Test-fold ROC-AUC | Test-fold clip AP |", "|---|---|---|"]
    lines += [f"| {s} | {a:.3f} | {b:.3f} |" for s, a, b in rows]
    lines.append(f"\nMean ROC-AUC {auc.mean():.3f}, {int((auc > 0.5).sum())} of {len(auc)} seeds above 0.5 "
                 f"(a leak-free pipeline scatters on both sides; two-sided sign test p = "
                 f"{binomtest(int((auc > 0.5).sum()), len(auc), 0.5).pvalue:.3f}).")
    return "\n".join(lines)


def summary_table(df: pd.DataFrame) -> str:
    lines = ["| Variant | Runs (folds x seeds) | Environmental AP | Test-fold clip AP |", "|---|---|---|---|"]
    for v, g in df.groupby("variant"):
        def ms(col):
            x = g[col].dropna().to_numpy() * 100
            return f"{x.mean():.2f} ± {x.std():.2f} (n={len(x)})" if len(x) else "n/a"  # population SD (ddof 0)
        lines.append(f"| {v} | {len(g)} ({g['fold'].nunique()} x {g['seed'].nunique()}) | {ms('env_ap')} | {ms('cv_clip_ap')} |")
    return "\n".join(lines)


def paired(df: pd.DataFrame, a: str, b: str, metric: str):
    """Corrected t-test of metric(a) - metric(b) over matching (fold, seed) pairs; None if incomplete."""
    ga = df[df["variant"] == a].dropna(subset=[metric]).set_index(["fold", "seed"])
    gb = df[df["variant"] == b].dropna(subset=[metric]).set_index(["fold", "seed"])
    keys = ga.index.intersection(gb.index)
    seeds = sorted({s for _, s in keys})
    if not seeds or any(sum(1 for f, s in keys if s == sd) != 5 for sd in seeds):
        return None
    d = np.array([ga.loc[k, metric] - gb.loc[k, metric] for k in keys])
    res = stats.corrected_repeated_cv_ttest(d, int(ga.loc[keys, "n_train"].mean()), int(ga.loc[keys, "n_test"].mean()),
                                            k=5, r=len(seeds))
    res.update(a=a, b=b, metric=metric, n_pairs=len(d), seeds=seeds, wins=int((d > 0).sum()))
    return res


def comparison_table(df: pd.DataFrame, baseline: str, metric: str) -> str:
    res = [paired(df, v, baseline, metric) for v in sorted(df["variant"].unique()) if v != baseline]
    res = [r for r in res if r]
    if not res:
        return f"_No variant has all 5 folds for matching seeds against `{baseline}` on {METRICS[metric]}._"
    adj = stats.holm([r["p"] for r in res])
    lines = [f"Paired differences on {METRICS[metric]} vs `{baseline}` (corrected repeated-CV t-test, Holm over {len(res)}):", "",
             "| Variant | Mean diff (AP points) | Wins / pairs | Seeds | t | p | Holm p |", "|---|---|---|---|---|---|---|"]
    for r, ap in zip(res, adj):
        lines.append(f"| {r['a']} | {r['mean_diff'] * 100:+.2f} | {r['wins']}/{r['n_pairs']} | {len(r['seeds'])} | "
                     f"{r['t']:.2f} | {r['p']:.4f} | {ap:.4f} |")
    if any(len(r["seeds"]) < 3 for r in res):
        lines.append("\n_Fewer than 3 seeds: the test has few degrees of freedom; treat as indicative, not as the pre-registered test._")
    return "\n".join(lines)


def robust_stats_section(df: pd.DataFrame, baseline: str, metric: str = "env_ap", margin: float = 0.01) -> str:
    """Review 2026-12-11: (a) the 15 fold x seed pairs share 5 splits, so also test the 5 seed-averaged fold differences
    (k = 5, r = 1); (b) null results need equivalence intervals, not p-values: 90 % corrected CI vs a +-1 AP margin (TOST)."""
    rows = []
    for v in sorted(df["variant"].unique()):
        if v == baseline:
            continue
        ga = df[df["variant"] == v].dropna(subset=[metric]).set_index(["fold", "seed"])
        gb = df[df["variant"] == baseline].dropna(subset=[metric]).set_index(["fold", "seed"])
        keys = ga.index.intersection(gb.index)
        if len({f for f, _ in keys}) < 5:
            continue
        d = pd.Series({k: ga.loc[k, metric] - gb.loc[k, metric] for k in keys})
        dfold = d.groupby(level=0).mean().to_numpy()
        n_tr, n_te = int(ga.loc[keys, "n_train"].mean()), int(ga.loc[keys, "n_test"].mean())
        r_seeds = len({s for _, s in keys})
        t15 = stats.corrected_repeated_cv_ttest(d.to_numpy(), n_tr, n_te, k=5, r=r_seeds) if len(d) == 5 * r_seeds else None
        t5 = stats.corrected_repeated_cv_ttest(dfold, n_tr, n_te, k=5, r=1)
        ci = stats.corrected_ci(dfold, n_tr, n_te, k=5, r=1)
        rows.append((v, len(d), t15["p"] if t15 else float("nan"), t5["p"], ci))
    if not rows:
        return ""
    out = [f"## Robust statistics vs `{baseline}` on {METRICS.get(metric, metric)} (review 2026-12-11)", "",
           f"p (15 pairs) = corrected t-test over fold x seed; p (5 folds) = same test on seed-averaged folds (df 4). "
           f"Equivalent = 90% corrected CI inside +-{margin * 100:.0f} AP point (TOST, alpha 0.05).", "",
           "| Variant | pairs | mean diff | p (15 pairs) | p (5 folds) | 90% CI (5 folds) | equivalent at +-1 AP |",
           "|---|---|---|---|---|---|---|"]
    for v, n, p15, p5, ci in rows:
        eq = "yes" if (ci["lo"] > -margin and ci["hi"] < margin) else "no"
        out.append(f"| {v} | {n} | {ci['mean'] * 100:+.2f} | {p15:.4f} | {p5:.4f} | [{ci['lo'] * 100:+.2f}, {ci['hi'] * 100:+.2f}] | {eq} |")
    return "\n".join(out)


PRIMARY = (("m1", "ast"), ("m2", "ast"), ("m2", "film"), ("m2", "late"))  # proposal 6.3: the four primary comparisons


def primary_section(df: pd.DataFrame) -> str:
    """Audit 2026-12-14: the proposal (6.3) names four primary comparisons, Holm-corrected among themselves, and asks for
    Wilcoxon signed-rank tests over the 15 fold x seed pairs as a supplement. The per-baseline tables above use a wider
    Holm family (every variant), so this section reports the pre-registered family on its own."""
    from scipy.stats import wilcoxon

    out = []
    for m in METRICS:
        res = [r for a, b in PRIMARY if (r := paired(df, a, b, m))]
        if len(res) != len(PRIMARY):
            continue
        adj = stats.holm([r["p"] for r in res])
        out += [f"### {METRICS[m]}", "",
                "| Comparison | Mean diff (AP points) | Wins / pairs | p (corrected t) | Holm p (4) | Wilcoxon p (15 pairs) |",
                "|---|---|---|---|---|---|"]
        for r, h in zip(res, adj):
            ga = df[df["variant"] == r["a"]].dropna(subset=[m]).set_index(["fold", "seed"])
            gb = df[df["variant"] == r["b"]].dropna(subset=[m]).set_index(["fold", "seed"])
            keys = ga.index.intersection(gb.index)
            d = np.array([ga.loc[k, m] - gb.loc[k, m] for k in keys])
            w = wilcoxon(d).pvalue if np.any(d != 0) else float("nan")
            out.append(f"| {r['a']} vs {r['b']} | {r['mean_diff'] * 100:+.2f} | {r['wins']}/{r['n_pairs']} | {r['p']:.4f} | "
                       f"{h:.4f} | {w:.4f} |")
        out.append("")
    if not out:
        return ""
    return "\n".join(["## Pre-registered primary comparisons (proposal 6.3; audit 2026-12-14)", "",
                       "Context variants see every field as missing on the environmental set (the recordings carry no "
                       "metadata), so for M2, FiLM and late fusion only the test-fold rows test the use of context.", "",
                       *out])


def _pred_file(row, kind: str) -> Path | None:
    """The prediction file written next to a run's JSON: kind 'env' -> *_env_pred.csv, 'clips' -> *_pred.csv.
    Duplicate copies were removed by record.py dedupe, so the file sits in the same run folder as its JSON."""
    j = Path(row["json"])
    f = j.with_name(j.stem + ("_env_pred.csv" if kind == "env" else "_pred.csv"))
    return f if f.exists() else None


def bootstrap_section(df: pd.DataFrame, a: str, b: str, seed: int = 0) -> str:
    """Uses exactly the runs chosen by collect() (void runs excluded, robustness variants kept apart)."""
    def load(v):
        rows = df[(df["variant"] == v) & (df["seed"] == seed)]
        return {int(r["fold"]): f for _, r in rows.iterrows() if (f := _pred_file(r, "env")) is not None}
    la, lb = load(a), load(b)
    folds = sorted(set(la) & set(lb))
    if len(folds) < 5:
        return f"_Block bootstrap needs env predictions for all 5 folds of both variants (have {len(folds)})._"
    ya, sa, sb = [], [], []
    key = ["filename", "window_start"]
    for f in folds:
        pa, pb = pd.read_csv(la[f]), pd.read_csv(lb[f])
        m = pa.merge(pb, on=key, suffixes=("_a", "_b")).sort_values(key)
        ya.append(m["label_a"].to_numpy()); sa.append(m["score_a"].to_numpy()); sb.append(m["score_b"].to_numpy())
    # average the five fold models' scores per segment so one ensemble per variant is compared
    y = ya[0]
    rec = pa.merge(pb, on=key).sort_values(key)["filename"].to_numpy()
    r = stats.block_bootstrap_ap_diff(y, np.mean(sa, 0), np.mean(sb, 0), groups=rec)
    out = (f"Block bootstrap (1-minute blocks within recordings, seed {seed}, 5-fold-model average) AP({a}) - AP({b}) on the "
           f"environmental set: {r['diff'] * 100:+.2f} points, 95% CI [{r['ci95'][0] * 100:+.2f}, {r['ci95'][1] * 100:+.2f}] "
           f"({r['n_boot']} resamples).")
    sweep = []
    for blk in (6, 12, 24, 60):  # 30 s, 1, 2, 5 min (review: block length must be justified)
        rb = stats.block_bootstrap_ap_diff(y, np.mean(sa, 0), np.mean(sb, 0), block=blk, n_boot=2000, groups=rec)
        sweep.append(f"{blk * 5} s: [{rb['ci95'][0] * 100:+.2f}, {rb['ci95'][1] * 100:+.2f}]")
    return out + " Block-length sweep (95% CI, 2,000 resamples): " + "; ".join(sweep) + "."


def per_recording_section(df: pd.DataFrame) -> str:
    """Environmental AP of each of the six recordings, mean over the runs of each variant."""
    from metaast import metrics

    rows = []
    for _, r in df.iterrows():
        f = _pred_file(r, "env")
        if f is None:
            continue
        e = pd.read_csv(f)
        for rec, g in e.groupby("filename"):
            if g["label"].nunique() == 2:
                rows.append({"variant": r["variant"], "recording": rec, "ap": metrics.average_precision(g["label"], g["score"]),
                             "pos_rate": g["label"].mean()})
    if not rows:
        return ""
    t = pd.DataFrame(rows).groupby(["recording", "variant"]).agg(ap=("ap", "mean"), sd=("ap", "std"), n=("ap", "size"),
                                                                 pos=("pos_rate", "first")).reset_index()
    variants = sorted(t["variant"].unique())
    out = ["## Environmental AP per recording (mean ± std over runs)", "",
           "| Recording | aircraft share | " + " | ".join(variants) + " |", "|---|---|" + "---|" * len(variants)]
    for rec, g in t.groupby("recording"):
        cells = []
        for v in variants:
            x = g[g["variant"] == v]
            cells.append(f"{100 * x['ap'].iloc[0]:.2f} ± {100 * (x['sd'].iloc[0] if x['n'].iloc[0] > 1 else 0):.2f}" if len(x) else "")
        out.append(f"| {rec} | {100 * g['pos'].iloc[0]:.0f}% | " + " | ".join(cells) + " |")
    return "\n".join(out)


FLAGGED_BACKGROUND = {  # records/listening_50_background.md: background clips where gonzo heard a possible aircraft
    "000000_2023-03-01_13-35-06_1_1.wav": "maybe", "000000_2022-12-12_14-56-41_0_1.wav": "maybe",
    "000000_2023-04-28_11-08-41_0_1.wav": "maybe", "000000_2023-04-15_09-00-12_0_1.wav": "maybe",
    "000000_2023-04-24_12-04-09_1_1.wav": "clear"}


def flagged_section(df: pd.DataFrame, variant: str = "ast") -> str:
    """Clip scores of the listening-flagged background clips: percentile among all background clips scored by the
    same model (test fold or held-out). A high percentile supports 'the model hears an aircraft that the label misses'."""
    rows = []
    for _, r in df[df["variant"] == variant].iterrows():
        f = _pred_file(r, "clips")
        if f is None:
            continue
        p = pd.read_csv(f)
        p = p[p["split"].isin(["test", "heldout"])]
        c = p.groupby("filename").agg(label=("label", "first"), score=("score", "mean"))
        bg = c[c["label"] == 0]
        for fn, how in FLAGGED_BACKGROUND.items():
            if fn in bg.index:
                rows.append({"clip": fn, "heard": how, "score": bg.loc[fn, "score"],
                             "pct": 100 * (bg["score"] < bg.loc[fn, "score"]).mean()})
    if not rows:
        return ""
    t = pd.DataFrame(rows).groupby(["clip", "heard"]).agg(score=("score", "mean"), pct=("pct", "mean"), n=("pct", "size"))
    out = [f"## Listening-flagged background clips ({variant}): mean clip score and percentile among background clips", "",
           "| Clip | heard | mean score | percentile | models |", "|---|---|---|---|---|"]
    for (clip, how), x in t.iterrows():
        out.append(f"| {clip} | {how} | {x['score']:.3f} | {x['pct']:.0f} | {int(x['n'])} |")
    return "\n".join(out)


def epoch_section(df: pd.DataFrame) -> str:
    """Best (early-stopping) epochs per variant: a saturated validation fold shows up as many best epochs of 0-2."""
    if "best_epoch" not in df or df["best_epoch"].isna().all():
        return ""
    out = ["## Early-stopping best epochs", "", "| Variant | best epochs (fold order, per seed) | share at epoch <= 2 |", "|---|---|---|"]
    for v, g in df.dropna(subset=["best_epoch"]).groupby("variant"):
        eps = [", ".join(str(int(e)) for e in gs.sort_values("fold")["best_epoch"]) for _, gs in g.groupby("seed")]
        out.append(f"| {v} | {' / '.join(eps)} | {100 * (g['best_epoch'] <= 2).mean():.0f}% |")
    if "env_ap_last" in df and df["env_ap_last"].notna().any():
        out += ["", "Environmental AP of the best-epoch vs the last-epoch model (runs from 2026-12-09 on):", "",
                "| Variant | best epoch | last epoch | runs |", "|---|---|---|---|"]
        for v, g in df.dropna(subset=["env_ap_last", "env_ap"]).groupby("variant"):
            out.append(f"| {v} | {100 * g['env_ap'].mean():.2f} | {100 * g['env_ap_last'].mean():.2f} | {len(g)} |")
    return "\n".join(out)


def _thr_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> tuple[float, float]:
    pred = p >= thr
    fpr = float(pred[y == 0].mean()) if (y == 0).any() else np.nan
    fnr = float((~pred[y == 1]).mean()) if (y == 1).any() else np.nan
    return fpr, fnr


def threshold_section(df: pd.DataFrame) -> str:
    """Does a cutoff chosen on the validation fold still work on the real-world set? (review: threshold transfer)

    For each run: false-alarm rate (FPR) and miss rate (FNR) on the environmental set at the run's validation-chosen
    segment threshold, and at a plain 0.5. The FNR at 5% FPR is the oracle operating point (not reachable without env labels).
    """
    rows = []
    for _, r in df.iterrows():
        f = _pred_file(r, "env")
        if f is None:
            continue
        try:
            j = json.loads(Path(r["json"]).read_text())
        except (OSError, ValueError):
            continue
        thr = (j.get("threshold") or {}).get("segment", j.get("val", {}).get("window_threshold"))
        if thr is None:
            continue
        e = pd.read_csv(f)
        y, p = e["label"].to_numpy().astype(int), e["score"].to_numpy().astype(float)
        fpr_v, fnr_v = _thr_metrics(y, p, float(thr))
        fpr_h, fnr_h = _thr_metrics(y, p, 0.5)
        rows.append({"variant": r["variant"], "thr": float(thr), "fpr_v": fpr_v, "fnr_v": fnr_v, "fpr_h": fpr_h, "fnr_h": fnr_h,
                     "fnr5": j.get("env", {}).get("fnr_at_5fpr", np.nan)})
    if not rows:
        return ""
    t = pd.DataFrame(rows)
    out = ["## Threshold transfer to the environmental set (mean over runs, %)", "",
           "| Variant | val threshold (median, range) | FPR at val thr | FNR at val thr | FPR at 0.5 | FNR at 0.5 | FNR at 5% FPR (oracle) | runs |",
           "|---|---|---|---|---|---|---|---|"]
    for v, g in t.groupby("variant"):
        out.append(f"| {v} | {g['thr'].median():.3g} ({g['thr'].min():.2g}-{g['thr'].max():.2g}) | {100 * g['fpr_v'].mean():.1f} | "
                   f"{100 * g['fnr_v'].mean():.1f} | {100 * g['fpr_h'].mean():.1f} | {100 * g['fnr_h'].mean():.1f} | "
                   f"{100 * g['fnr5'].mean():.1f} | {len(g)} |")
    return "\n".join(out)


def crop_noise_section(df: pd.DataFrame, variant: str = "ast") -> str:
    """Label noise in long aircraft clips: share of 5-s windows of aircraft clips (test fold + held-out) that the model
    scores below 0.5, by position in the clip. Many low windows in the first/last third support 'aircraft not audible for the
    whole clip', i.e. weak labels for random training crops."""
    parts = []
    for _, r in df[df["variant"] == variant].iterrows():
        f = _pred_file(r, "clips")
        if f is None:
            continue
        p = pd.read_csv(f)
        p = p[(p["split"].isin(["test", "heldout"])) & (p["label"] == 1)].copy()
        if p.empty:
            continue
        end = p.groupby("filename")["window_start"].transform("max")
        p["pos"] = np.where(end > 0, p["window_start"] / end.replace(0, np.nan), 0.5)
        p["third"] = pd.cut(p["pos"].fillna(0.5), [-0.01, 1 / 3, 2 / 3, 1.01], labels=["first", "middle", "last"])
        parts.append(p.assign(low=p["score"] < 0.5))
    if not parts:
        return ""
    a = pd.concat(parts)
    by = a.groupby("third", observed=True)["low"].mean()
    clip_low = a.groupby(["filename"])["low"].mean()
    return (f"## Aircraft windows scored below 0.5 ({variant}, test fold + held-out, all runs)\n\n"
            f"Overall {100 * a['low'].mean():.1f}% of {len(a)} windows; by position in the clip: first third "
            f"{100 * by.get('first', np.nan):.1f}%, middle {100 * by.get('middle', np.nan):.1f}%, last third "
            f"{100 * by.get('last', np.nan):.1f}%. Aircraft clips with at least half their windows low: "
            f"{100 * (clip_low >= 0.5).mean():.1f}% of {len(clip_low)}.")


def env_errors(df: pd.DataFrame, variant: str = "ast", k: int = 15) -> pd.DataFrame:
    """Environmental segments the model gets most wrong, averaged over all its runs: false alarms (label 0, high score)
    and misses (label 1, low score). Used to pick segments for listening."""
    fs = [f for _, r in df[df["variant"] == variant].iterrows() if (f := _pred_file(r, "env")) is not None]
    if not fs:
        return pd.DataFrame()
    e = pd.concat([pd.read_csv(f) for f in fs]).groupby(["filename", "window_start", "label"], as_index=False)["score"].mean()
    fa = e[e["label"] == 0].nlargest(k, "score").assign(kind="false alarm")
    miss = e[e["label"] == 1].nsmallest(k, "score").assign(kind="miss")
    return pd.concat([fa, miss]).reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", default=str(Path(__file__).resolve().parents[1] / "records"))
    p.add_argument("--baseline", default="ast", help="variant the others are compared with")
    p.add_argument("--bootstrap", nargs=2, metavar=("A", "B"), help="block bootstrap of AP(A) - AP(B) on the environmental set")
    p.add_argument("--out")
    p.add_argument("--env_errors", help="write the most-wrong environmental segments (AST) to this CSV, for listening")
    a = p.parse_args(argv)
    root = Path(a.records)
    df = collect(root)
    parts = ["# Results (generated by scripts/analyse.py)", "", summary_table(df), ""]
    for m in METRICS:
        parts += [comparison_table(df, a.baseline, m), ""]
    sh = shuffle_section(root)
    if sh:
        parts += [sh, ""]
    if a.bootstrap:
        # DECISIONS 12 named the seed-0 bootstrap primary; the audit (2026-12-14) added seeds 1 and 2 because the
        # 5-fold-model ensemble differs from seed to seed, so one seed's ensemble is not a stable estimate on its own.
        for sd in sorted(df.loc[df["variant"] == a.bootstrap[0], "seed"].unique()):
            parts += [bootstrap_section(df, *a.bootstrap, seed=int(sd)), ""]
    for sec in (primary_section(df), *[robust_stats_section(df, b) for b in dict.fromkeys([a.baseline, "ast"])],
                per_recording_section(df), threshold_section(df), flagged_section(df), crop_noise_section(df),
                epoch_section(df)):
        if sec:
            parts += [sec, ""]
    if a.env_errors:
        err = env_errors(df)
        Path(a.env_errors).parent.mkdir(parents=True, exist_ok=True)
        err.to_csv(a.env_errors, index=False)
    text = "\n".join(parts)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
