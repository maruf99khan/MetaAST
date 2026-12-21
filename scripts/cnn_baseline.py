#!/usr/bin/env python
"""CNN-MFCC baseline: reproduce the published numbers, then run it under the MetaAST protocol.

--protocol published  (the Week 1 reproduction gate)
    Copies the authors' recipe (report-results-2023 branch): non-overlapping 5-s
    segments with the last stub zero-padded, 5-fold CV over the official folds
    (train on 4, score the 5th), 50 epochs, batch 216, Adam 1e-3, balanced class
    weights, no validation split. AP is computed over segments. Each fold's model
    is scored on the test split and the environmental set. Published targets
    (mean +- std over the 5 fold models, in %):
        CV 99.14 +- 0.63, test 98.60 +- 0.51, environmental 91.32 +- 1.82

--protocol metaast    (what goes into the paper's tables next to AST)
    Same network and optimiser, run under proposal section 6.1: test fold k,
    validation fold k%5+1, train on the other three; one random 5-s crop per
    clip per epoch; no padding; early stopping and the F1 threshold on the
    validation fold; clips scored with 5-s windows at a 2.5-s hop (mean, and max
    as secondary); test split and env set scored once with the best checkpoint.
    Writes {variant}_f{fold}_s{seed}.json, _pred.csv (windows of the test fold),
    _test_pred.csv and _env_pred.csv.

Examples
  python scripts/cnn_baseline.py --protocol published --data_dir /kaggle/input/aerosonicdb-v112 --out runs/cnn_pub
  python scripts/cnn_baseline.py --protocol metaast --fold 1 --seed 0 --data_dir ... --out runs/cnn_mfcc
  python scripts/cnn_baseline.py --tiny --data_dir ...      # CPU smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metaast import adapt, envset, fields, metrics, features as fx  # noqa: E402
from metaast.io import run_name, write_run, git_commit  # noqa: E402
from metaast.models.cnn_mfcc import CNNMFCC, build_optimizer  # noqa: E402

PUBLISHED = {"cv": (99.14, 0.63), "test": (98.60, 0.51), "env": (91.32, 1.82)}
# Column names after fields.normalise_columns ("train-test" -> "train_test").
COL = {"file": fields.FILENAME, "label": fields.LABEL, "fold": fields.FOLD, "split": fields.SPLIT,
       "offset": fields.OFFSET, "duration": fields.DURATION}


# ----------------------------------------------------------------------------- data
def read_meta(path: str) -> pd.DataFrame:
    # Only the columns needed to cut audio; no metadata reaches the model.
    df = fields.normalise_columns(pd.read_csv(path))
    missing = [c for c in COL.values() if c not in df.columns]
    if missing:
        raise KeyError(f"sample_meta.csv lacks {missing}; columns are {list(df.columns)}")
    df[COL["label"]] = fields.label_of(df)
    df[COL["split"]] = df[COL["split"]].astype(str).str.strip().str.lower()
    df[COL["fold"]] = df[COL["fold"]].astype(str)
    return df


def _clip_audio(data_dir, row):
    path = fx.clip_path(data_dir, row[COL["label"]], row[COL["file"]])
    return fx.load_audio(path, row[COL["offset"]], row[COL["duration"]])


def cached(path, build):
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=True))
    d = build()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, **d)
    return d


def published_features(df, data_dir):
    X, y, fold, fname = [], [], [], []
    for i, (_, r) in enumerate(df.iterrows()):
        segs = fx.published_segments(_clip_audio(data_dir, r))
        X.append(segs)
        y += [r[COL["label"]]] * len(segs)
        fold += [str(r[COL["fold"]])] * len(segs)
        fname += [r[COL["file"]]] * len(segs)
        if i % 200 == 0:
            print(f"  features {i}/{len(df)}", flush=True)
    return {"X": np.concatenate(X), "y": np.array(y), "fold": np.array(fold), "fname": np.array(fname)}


def clip_mfccs(df, data_dir):
    out = {}
    for i, (_, r) in enumerate(df.iterrows()):
        out[r[COL["file"]]] = fx.mfcc(_clip_audio(data_dir, r))
        if i % 200 == 0:
            print(f"  features {i}/{len(df)}", flush=True)
    return out


# ----------------------------------------------------------------------------- model helpers
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def balanced_weights(y):
    # sklearn compute_class_weight('balanced'): n / (n_classes * count_c)
    n, pos = len(y), int(np.sum(y))
    return n / (2 * (n - pos)), n / (2 * pos)


def train_step(model, opt, xb, yb, w0, w1, dev):
    model.train()
    xb = torch.as_tensor(xb, dtype=torch.float32, device=dev)
    yb = torch.as_tensor(yb, dtype=torch.float32, device=dev)
    w = torch.where(yb > 0.5, torch.tensor(w1, device=dev), torch.tensor(w0, device=dev))
    loss = (F.binary_cross_entropy_with_logits(model(xb), yb, reduction="none") * w).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(loss)


@torch.no_grad()
def predict(model, X, dev, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=dev))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def env_predict_fn(model, dev):
    def fn(waves):
        return predict(model, np.stack([fx.mfcc(w)[:fx.FRAMES_PER_SEGMENT] for w in waves]), dev)
    return fn


def ap(y, p):
    return metrics.average_precision(y, p)


# ----------------------------------------------------------------------------- published protocol
def run_published(a):
    df = read_meta(a.meta or os.path.join(a.data_dir, "sample_meta.csv"))
    if a.tiny:
        df = df.groupby([COL["split"], COL["label"]]).head(6)
    tr = df[df[COL["split"]] == "train"]
    te = df[df[COL["split"]] == "test"]
    cache = a.cache or os.path.join(a.out, "cache")
    tag = "tiny_" if a.tiny else ""
    D = cached(os.path.join(cache, f"{tag}pub_train.npz"), lambda: published_features(tr, a.data_dir))
    T = cached(os.path.join(cache, f"{tag}pub_test.npz"), lambda: published_features(te, a.data_dir))
    dev = device()
    folds = sorted(set(D["fold"]))
    print(f"train segments {len(D['y'])} (folds {folds}), test segments {len(T['y'])}, device {dev}")
    res = {"cv": [], "test": [], "env": []}
    env_frames = []
    for seed in a.seeds:
        for k in folds:
            set_seed(seed)
            trn, hold = D["fold"] != k, D["fold"] == k
            Xtr, ytr = D["X"][trn], D["y"][trn]
            w0, w1 = balanced_weights(ytr)
            model = CNNMFCC().to(dev)
            opt = build_optimizer(model)
            rng = np.random.default_rng(seed)
            t0 = time.time()
            for ep in range(a.epochs):
                idx = rng.permutation(len(ytr))
                for i in range(0, len(idx), a.batch_size):
                    b = idx[i:i + a.batch_size]
                    train_step(model, opt, Xtr[b], ytr[b], w0, w1, dev)
            cv = ap(D["y"][hold], predict(model, D["X"][hold], dev))
            tst = ap(T["y"], predict(model, T["X"], dev))
            envdf = envset.score_env(env_predict_fn(model, dev), a.data_dir, sr=fx.SAMPLE_RATE) if not a.skip_env else None
            env = envset.env_metrics(envdf)["ap"] if envdf is not None else float("nan")
            if envdf is not None:
                env_frames.append(envdf.assign(fold=k, seed=seed))
            for key, v in (("cv", cv), ("test", tst), ("env", env)):
                res[key].append(v)
            print(f"seed {seed} fold {k}: CV AP {cv*100:.2f}  test AP {tst*100:.2f}  env AP {env*100:.2f}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
    summary = {"protocol": "published", "epochs": a.epochs, "batch_size": a.batch_size, "seeds": a.seeds,
               "per_fold": res, "published": PUBLISHED}
    print("\n             ours (mean +- std)     published")
    for key in ("cv", "test", "env"):
        v = np.array(res[key]) * 100
        m, s = float(np.nanmean(v)), float(np.nanstd(v))  # population std, as the authors used
        summary[key] = {"mean": m, "std": s}
        pm, ps = PUBLISHED[key]
        flag = "" if abs(m - pm) <= max(2 * ps, 1.0) else "   <-- outside tolerance"
        print(f"  {key:5s}  {m:6.2f} +- {s:4.2f}        {pm:6.2f} +- {ps:4.2f}{flag}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "cnn_published_repro.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if env_frames:
        pd.concat(env_frames).to_csv(os.path.join(a.out, "cnn_published_repro_env_pred.csv"), index=False)


# ----------------------------------------------------------------------------- MetaAST protocol
def windows_df(clips, files, labels, model, dev):
    rows = []
    for f, lab in zip(files, labels):
        W, starts = fx.frame_windows(clips[f])
        p = predict(model, W, dev)
        rows += [(f, float(s), int(lab), float(q)) for s, q in zip(starts, p)]
    return pd.DataFrame(rows, columns=["filename", "window_start", "label", "score"])


def clip_scores(wdf):
    g = wdf.groupby("filename")
    return pd.DataFrame({"label": g["label"].first(), "mean": g["score"].mean(), "max": g["score"].max()})


def detection_metrics(y, p, threshold=None):
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    if threshold is None:
        return {"ap": metrics.average_precision(y, p), "roc_auc": metrics.roc_auc(y, p),
                "fnr_at_5fpr": metrics.fnr_at_fpr(y, p, 0.05)}
    return metrics.summary(y, p, threshold)


def selftrain_env(model, src_state, edf, a, clips, files, ytr, w0, w1, dev, name):
    """Label-free self-training per site for the CNN (mirror of train.selftrain_env). Environmental labels are used only
    to report the result and the pseudo-label accuracy."""
    seg = envset.SEGMENT_SECONDS
    mf = {(f, float(s_idx * seg)): fx.mfcc(w)[:fx.FRAMES_PER_SEGMENT]
          for f, s_idx, _, w in envset.iter_env_segments(a.data_dir, sr=fx.SAMPLE_RATE)}
    env = edf.sort_values(["filename", "window_start"]).reset_index(drop=True)
    missing = [k for k in zip(env["filename"], env["window_start"].astype(float)) if k not in mf]
    if missing:
        raise RuntimeError(f"{len(missing)} scored env windows have no MFCC (first: {missing[0]})")
    mid = env.groupby("filename")["window_start"].transform("median")
    env["half"] = np.where(env["window_start"] < mid, "A", "B")

    def score(keys):
        return predict(model, np.stack([mf[k] for k in keys]), dev) if keys else np.zeros(0)

    report, parts = {}, []
    for adapt_half, eval_half in (("A", "B"), ("B", "A")):
        model.load_state_dict(src_state)
        opt = torch.optim.Adam(model.parameters(), lr=a.st_lr)
        ad = env[env["half"] == adapt_half]
        keys = list(zip(ad["filename"], ad["window_start"].astype(float)))
        p_now = ad["score"].to_numpy()
        rng = np.random.default_rng((a.seed, ord(adapt_half)))
        rounds = []
        for rnd in range(a.st_rounds):
            q = np.zeros(len(ad))
            keep = np.zeros(len(ad), dtype=bool)
            for f in ad["filename"].unique():
                m = (ad["filename"] == f).to_numpy()
                q[m], keep[m] = adapt.pseudo_labels(p_now[m], conf=a.st_conf, event_windows=a.st_event)
            y_true = ad["label"].to_numpy()
            kept = np.flatnonzero(keep)
            n_pos = int((q[kept] > 0.5).sum())
            rounds.append({"round": rnd, "n_pseudo": int(len(kept)), "n_pseudo_pos": n_pos,
                           "pseudo_acc": float(((q[kept] > 0.5) == (y_true[kept] == 1)).mean()) if len(kept) else float("nan")})
            if len(kept) == 0:
                break
            pw = torch.tensor((len(kept) - n_pos) / max(1, n_pos), device=dev)
            model.train()
            for _ in range(a.st_epochs):
                order = rng.permutation(kept)
                for i in range(0, len(order), a.batch_size):
                    idx = order[i:i + a.batch_size]
                    xt = torch.as_tensor(np.stack([mf[keys[j]] for j in idx]), dtype=torch.float32, device=dev)
                    qt = torch.as_tensor(q[idx], dtype=torch.float32, device=dev)
                    src = rng.integers(0, len(files), size=len(idx))
                    xs = torch.as_tensor(np.stack([fx.random_frame_crop(clips[files[j]], rng) for j in src]),
                                         dtype=torch.float32, device=dev)
                    ys = torch.as_tensor(ytr[src], dtype=torch.float32, device=dev)
                    ws = torch.where(ys > 0.5, torch.tensor(w1, device=dev), torch.tensor(w0, device=dev))
                    loss = (F.binary_cross_entropy_with_logits(model(xt), qt, pos_weight=pw)
                            + (F.binary_cross_entropy_with_logits(model(xs), ys, reduction="none") * ws).mean())
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            p_now = score(keys)
        ev = env[env["half"] == eval_half]
        p_ev = score(list(zip(ev["filename"], ev["window_start"].astype(float))))
        parts.append(ev.assign(score_src=ev["score"].to_numpy(), score=p_ev, split=f"env_st_{adapt_half}to{eval_half}"))
        y_ev = ev["label"].to_numpy()
        key = f"{adapt_half}to{eval_half}"
        report[key] = {"rounds": rounds, "eval_ap_source": ap(y_ev, ev["score"].to_numpy()), "eval_ap_adapted": ap(y_ev, p_ev)}
        print(f"[{name}] self-train {adapt_half}->{eval_half}: AP {report[key]['eval_ap_source']:.4f} -> "
              f"{report[key]['eval_ap_adapted']:.4f}  pseudo {rounds}", flush=True)
    st = pd.concat(parts, ignore_index=True)
    report["env_ap_source"] = ap(st["label"], st["score_src"])
    report["env_ap_adapted"] = ap(st["label"], st["score"])
    report["settings"] = {k: getattr(a, k) for k in ("st_rounds", "st_epochs", "st_conf", "st_lr", "st_event")}
    report["settings"]["st_prior"] = float(adapt.SOURCE_PRIOR)
    print(f"[{name}] self-train env AP (each half scored by a model adapted on the other half): "
          f"{report['env_ap_source']:.4f} -> {report['env_ap_adapted']:.4f}", flush=True)
    model.load_state_dict(src_state)
    return report, st


def run_metaast(a):
    df = read_meta(a.meta or os.path.join(a.data_dir, "sample_meta.csv"))
    if a.tiny:
        df = df.groupby([COL["split"], COL["label"], COL["fold"]]).head(3)
    cache = a.cache or os.path.join(a.out, "cache")
    clips = cached(os.path.join(cache, ("tiny_" if a.tiny else "") + "clip_mfcc.npz"),
                   lambda: clip_mfccs(df, a.data_dir))
    tr_all = df[df[COL["split"]] == "train"]
    folds = sorted(tr_all[COL["fold"]].unique(), key=lambda v: int(float(v)))
    kf = [f for f in folds if int(float(f)) == a.fold][0]
    vf = [f for f in folds if int(float(f)) == a.fold % 5 + 1][0]
    trn = tr_all[~tr_all[COL["fold"]].isin([kf, vf])]
    if a.train_frac < 1:
        from metaast.data import subsample_train
        trn = subsample_train(trn, a.train_frac, seed=a.seed, label_col=COL["label"], key_col=COL["file"])
    val = tr_all[tr_all[COL["fold"]] == vf]
    tst = tr_all[tr_all[COL["fold"]] == kf]
    held = df[df[COL["split"]] == "test"]
    name = run_name(a.variant, a.fold, a.seed)
    dev = device()
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = CNNMFCC().to(dev)
    opt = build_optimizer(model)
    files, ytr = trn[COL["file"]].to_numpy(), trn[COL["label"]].to_numpy()
    w0, w1 = balanced_weights(ytr)
    best, best_state, best_ep, bad, log = -1.0, None, -1, 0, []
    t0 = time.time()
    for ep in range(a.epochs):
        idx = rng.permutation(len(files))
        losses = []
        for i in range(0, len(idx), a.batch_size):
            b = idx[i:i + a.batch_size]
            xb = np.stack([fx.random_frame_crop(clips[files[j]], rng) for j in b])
            losses.append(train_step(model, opt, xb, ytr[b], w0, w1, dev))
        vdf = windows_df(clips, val[COL["file"]], val[COL["label"]], model, dev)
        vap = ap(clip_scores(vdf)["label"], clip_scores(vdf)["mean"])
        log.append({"epoch": ep, "loss": float(np.mean(losses)), "val_clip_ap": vap})
        print(f"epoch {ep:3d} loss {np.mean(losses):.4f} val clip AP {vap*100:.2f}", flush=True)
        if vap > best + 1e-6:
            best, best_ep, bad = vap, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    epoch_s = (time.time() - t0) / len(log)

    vdf = windows_df(clips, val[COL["file"]], val[COL["label"]], model, dev)
    vclip = clip_scores(vdf)
    thr_clip = metrics.best_f1_threshold(vclip["label"].to_numpy(), vclip["mean"].to_numpy())
    thr_win = metrics.best_f1_threshold(vdf["label"].to_numpy(), vdf["score"].to_numpy())

    def block(wdf):
        c = clip_scores(wdf)
        y = c["label"].to_numpy()
        return {"clip_mean": detection_metrics(y, c["mean"].to_numpy(), thr_clip),
                "clip_max": detection_metrics(y, c["max"].to_numpy()),
                "window": detection_metrics(wdf["label"].to_numpy(), wdf["score"].to_numpy(), thr_win)}

    tdf = windows_df(clips, tst[COL["file"]], tst[COL["label"]], model, dev).assign(split="test_fold")
    summary = {"name": name, "commit": git_commit(), "protocol": "metaast", "variant": a.variant, "fold": a.fold, "val_fold": a.fold % 5 + 1, "seed": a.seed,
               "train_frac": a.train_frac, "n_train": int(len(trn)), "n_val": int(len(val)), "n_test": int(len(tst)),
               "best_epoch": best_ep, "epoch_seconds": epoch_s,
               "val": {"clip_ap": best, "threshold": thr_clip, "window_threshold": thr_win},
               "cv": block(tdf), "log": log}
    if a.score_final:
        hdf = windows_df(clips, held[COL["file"]], held[COL["label"]], model, dev).assign(split="test_split")
        summary["test_split"] = block(hdf)
        os.makedirs(a.out, exist_ok=True)
        hdf.to_csv(os.path.join(a.out, f"{name}_test_pred.csv"), index=False)
        if not a.skip_env:
            edf = envset.score_env(env_predict_fn(model, dev), a.data_dir, sr=fx.SAMPLE_RATE)
            summary["env"] = envset.env_metrics(edf, threshold=thr_win)
            edf.to_csv(os.path.join(a.out, f"{name}_env_pred.csv"), index=False)
            # Log last-epoch env AP for early-stopping sensitivity (audit F-08)
            model.load_state_dict(last_state)
            edf_last = envset.score_env(env_predict_fn(model, dev), a.data_dir, sr=fx.SAMPLE_RATE)
            summary["last_epoch"] = {"epoch": len(log) - 1,
                                     "env_ap": envset.env_metrics(edf_last, threshold=thr_win)["ap"]}
            model.load_state_dict(best_state)
            if a.selftrain:
                src_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                summary["selftrain"], st_df = selftrain_env(model, src_state, edf, a, clips, files, ytr, w0, w1, dev, name)
                st_df.to_csv(os.path.join(a.out, f"{name}_env_selftrain_pred.csv"), index=False)
    write_run(a.out, name, summary, tdf)
    torch.save(model.state_dict(), os.path.join(a.out, f"{name}.pt"))
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}, indent=2))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", choices=["published", "metaast"], default="published")
    p.add_argument("--data_dir", required=True, help="unzipped AeroSonicDB v1.1.2 (audio/, env_audio/, CSVs)")
    p.add_argument("--meta", help="sample_meta.csv (default: <data_dir>/sample_meta.csv)")
    p.add_argument("--out", default="runs/cnn_mfcc")
    p.add_argument("--cache", help="feature cache directory (default: <out>/cache)")
    p.add_argument("--variant", default="cnn_mfcc")
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="published protocol only")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--patience", type=int, default=20, help="metaast protocol: early-stopping patience")
    p.add_argument("--score_final", action="store_true",
                   help="metaast protocol: also score the held-out test split and env set (final configs only)")
    p.add_argument("--skip_env", action="store_true")
    p.add_argument("--train_frac", type=float, default=1.0,
                   help="metaast protocol: keep this fraction of training clips, stratified by label")
    p.add_argument("--selftrain", action="store_true",
                   help="metaast protocol with --score_final: label-free self-training on the env set (CNN control)")
    p.add_argument("--st_rounds", type=int, default=2, help="pseudo-label / fine-tune rounds per half")
    p.add_argument("--st_epochs", type=int, default=2, help="passes over the pseudo-labelled windows per round")
    p.add_argument("--st_conf", type=float, default=0.9, help="keep windows with HMM posterior > conf or < 1-conf")
    p.add_argument("--st_lr", type=float, default=1e-4, help="Adam learning rate during self-training (training: 1e-3)")
    p.add_argument("--st_event", type=float, default=6.0, help="assumed mean aircraft event length in 5-s windows")
    p.add_argument("--tiny", action="store_true", help="few clips, 2 epochs: CPU smoke test")
    a = p.parse_args(argv)
    if a.protocol == "published":
        a.epochs = a.epochs or 50
        a.batch_size = a.batch_size or 216
    else:
        a.epochs = a.epochs or 300
        a.batch_size = a.batch_size or 32
    if a.tiny:
        a.epochs = 2
    if a.selftrain and (a.protocol != "metaast" or not a.score_final or a.skip_env):
        p.error("--selftrain needs --protocol metaast --score_final and the env set")
    return a


def main(argv=None):
    a = parse_args(argv)
    (run_published if a.protocol == "published" else run_metaast)(a)


if __name__ == "__main__":
    main()
