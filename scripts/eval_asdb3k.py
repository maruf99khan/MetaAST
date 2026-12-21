#!/usr/bin/env python
"""Confirmatory external evaluation on AeroSonicDB 3K (post-v1.1.2 unseen clips: date > 2023-05-23).

Evaluates v1.1.2-trained models WITHOUT any retraining or hyperparameter tuning on 3K:
  * Temporal shift      : 11 unseen months (2023-05-24 .. 2024-04-21), mic 1 (6,032 clips)
  * Hardware shift      : brand-new embedded PDM microcontroller mic, mic 2 (1,541 clips)
  * Unseen site shift   : locations 3, 4, 5 unseen in v1.1.2 (143 clips)
  * Unseen airframes    : aircraft hex_ids absent from v1.1.2 + all background

Frozen deployment protocol (identical to v1.1.2, zero tuning on 3K):
  * 5-s sliding windows, 2.5-s hop; clip score = mean window score
  * Calibration: 15 equal-mass-bin ECE, Brier, NLL (raw and EM-adjusted)
  * Stage 1 EM: frozen SOURCE_PRIOR = 0.5 -> estimated aircraft share, |share err|, FPR/FNR/F1 at 0.5 vs EM

Also optionally runs the 1,000-permutation label-shuffle test on cached v1.1.2 AST-512 frozen embeddings
(closes audit register item F-06).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metaast import adapt, metrics  # noqa: E402
from metaast import features as fx  # noqa: E402
from metaast.segments import SR, window_starts  # noqa: E402
import calibration  # noqa: E402

V1_MAX_DATE = "2023-05-23"


def load_postv1_meta(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" not in df.columns or "filename" not in df.columns or "class" not in df.columns:
        raise ValueError(f"postv1_meta.csv missing required columns; got {list(df.columns)}")
    dt = pd.to_datetime(df["date"], errors="coerce")
    bad = dt.isna() | (dt <= pd.Timestamp(V1_MAX_DATE))
    if bad.any():
        raise ValueError(f"Leakage guard: {int(bad.sum())} rows have date <= {V1_MAX_DATE} or NaT")
    df = df.copy()
    df["label"] = pd.to_numeric(df["class"], errors="raise").astype(int)
    if "location" not in df.columns or "mic" not in df.columns:
        parts = df["filename"].astype(str).str.replace(".wav", "", regex=False).str.split("_")
        df["location"] = parts.str[-2]
        df["mic"] = parts.str[-1]
    df["location"] = df["location"].astype(str)
    df["mic"] = df["mic"].astype(str)
    if "hex_id" in df.columns:
        df["hex_id"] = df["hex_id"].astype(str)
    return df.reset_index(drop=True)


def iter_tar_wavs(tar_dir: str | Path, meta: pd.DataFrame):
    """Yield (row_idx, row_dict, float32_16k_mono_array) streaming from fold_*_postv1.tar."""
    tar_dir = Path(tar_dir)
    by_name = {str(r["filename"]): i for i, r in meta.iterrows()}
    tars = sorted(tar_dir.glob("fold_*_postv1.tar"))
    if not tars:
        raise FileNotFoundError(f"No fold_*_postv1.tar files found in {tar_dir}")
    seen = set()
    for tp in tars:
        with tarfile.open(tp, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = os.path.basename(member.name)
                idx = by_name.get(base)
                if idx is None or base in seen:
                    continue
                raw = tf.extractfile(member).read()
                with wave.open(io.BytesIO(raw), "rb") as w:
                    sr = w.getframerate()
                    ch = w.getnchannels()
                    sw = w.getsampwidth()
                    if sw != 2:
                        raise ValueError(f"{base}: expected 16-bit PCM WAV, got sampwidth={sw}")
                    frames = w.readframes(w.getnframes())
                arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                if sr != SR:
                    g = int(np.gcd(sr, SR))
                    arr = resample_poly(arr, SR // g, sr // g).astype(np.float32)
                seen.add(base)
                yield idx, meta.iloc[idx].to_dict(), arr


def slice_metrics(y_win: np.ndarray, p_win: np.ndarray, clip_ids: np.ndarray,
                  y_clip: np.ndarray, p_clip: np.ndarray,
                  prior_src: float = adapt.SOURCE_PRIOR) -> dict:
    """Compute discrimination, calibration, and frozen Stage-1 EM metrics on one evaluation slice."""
    y_win = np.asarray(y_win, dtype=int)
    p_win = np.clip(np.asarray(p_win, dtype=float), 1e-6, 1.0 - 1e-6)
    y_clip = np.asarray(y_clip, dtype=int)
    p_clip = np.clip(np.asarray(p_clip, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y_win) == 0 or len(np.unique(y_win)) < 2 or len(np.unique(y_clip)) < 2:
        return {"n_clips": int(len(y_clip)), "n_windows": int(len(y_win)), "valid": False}

    thr_em, pi_em = adapt.em_prior(p_win, prior_src=prior_src)
    p_win_em = calibration.shift_prior(p_win, prior_src, pi_em)
    true_win_share = float(y_win.mean())
    cc_share = float((p_win >= 0.5).mean())

    def op(thr: float):
        hat = p_win >= thr
        pos = y_win == 1
        neg = y_win == 0
        fpr = float((hat & neg).sum() / max(1, neg.sum()))
        fnr = float((~hat & pos).sum() / max(1, pos.sum()))
        f1 = float(f1_score(y_win, hat, zero_division=0))
        return {"fpr": fpr, "fnr": fnr, "f1": f1}

    return {
        "valid": True,
        "n_clips": int(len(y_clip)),
        "n_pos_clips": int(y_clip.sum()),
        "n_windows": int(len(y_win)),
        "true_win_share": true_win_share,
        "win_ap": float(average_precision_score(y_win, p_win)),
        "clip_ap": float(average_precision_score(y_clip, p_clip)),
        "win_roc_auc": float(roc_auc_score(y_win, p_win)),
        "clip_roc_auc": float(roc_auc_score(y_clip, p_clip)),
        "win_fnr_at_5fpr": float(metrics.fnr_at_fpr(y_win, p_win, 0.05)),
        "raw_win_ece": calibration.ece(y_win, p_win),
        "em_win_ece": calibration.ece(y_win, p_win_em),
        "raw_win_brier": calibration.brier(y_win, p_win),
        "em_win_brier": calibration.brier(y_win, p_win_em),
        "raw_win_nll": calibration.nll(y_win, p_win),
        "em_share_est": float(pi_em),
        "em_share_abs_err": abs(float(pi_em) - true_win_share),
        "cc_share_abs_err": abs(cc_share - true_win_share),
        "em_thr": float(thr_em),
        "op_05": op(0.5),
        "op_em": op(thr_em),
    }


def evaluate_slices(win_df: pd.DataFrame, meta: pd.DataFrame,
                    v1_hex_ids: set[str] | None = None) -> dict[str, dict]:
    """Evaluate all predefined confirmatory slices for one fold's window predictions."""
    m = win_df.merge(meta[["filename", "label", "location", "mic"] + (["hex_id"] if "hex_id" in meta.columns else [])],
                     on="filename", how="left", suffixes=("", "_m"))
    if "label_m" in m.columns:
        m["label"] = m["label_m"]
    clips = m.groupby("filename", sort=False).agg(
        label=("label", "first"),
        score=("score", "mean"),
        location=("location", "first"),
        mic=("mic", "first"),
        **({"hex_id": ("hex_id", "first")} if "hex_id" in m.columns else {}),
    ).reset_index()

    masks = {
        "all_postv1": np.ones(len(m), dtype=bool),
        "mic1_temporal": (m["mic"] == "1").to_numpy(),
        "mic2_pdm_hardware": (m["mic"] == "2").to_numpy(),
        "loc0_seen_site": (m["location"] == "0").to_numpy(),
        "loc345_unseen_sites": m["location"].isin(["3", "4", "5"]).to_numpy(),
    }
    cmasks = {
        "all_postv1": np.ones(len(clips), dtype=bool),
        "mic1_temporal": (clips["mic"] == "1").to_numpy(),
        "mic2_pdm_hardware": (clips["mic"] == "2").to_numpy(),
        "loc0_seen_site": (clips["location"] == "0").to_numpy(),
        "loc345_unseen_sites": clips["location"].isin(["3", "4", "5"]).to_numpy(),
    }
    if v1_hex_ids and "hex_id" in m.columns:
        masks["unseen_airframes"] = ((m["label"] == 0) | (~m["hex_id"].isin(v1_hex_ids))).to_numpy()
        cmasks["unseen_airframes"] = ((clips["label"] == 0) | (~clips["hex_id"].isin(v1_hex_ids))).to_numpy()

    out = {}
    for sname, mw in masks.items():
        mc = cmasks[sname]
        sub_w = m[mw]
        sub_c = clips[mc]
        out[sname] = slice_metrics(
            sub_w["label"].to_numpy(), sub_w["score"].to_numpy(), sub_w["filename"].to_numpy(),
            sub_c["label"].to_numpy(), sub_c["score"].to_numpy(),
        )
    return out


def aggregate_folds(fold_results: list[dict[str, dict]]) -> dict[str, dict]:
    """Mean +- population SD across folds for each slice."""
    slices = list(fold_results[0].keys())
    agg = {}
    for s in slices:
        vals = [fr[s] for fr in fold_results if fr[s].get("valid")]
        if not vals:
            agg[s] = {"valid": False}
            continue
        rec = {"valid": True, "n_folds": len(vals), "n_clips": vals[0]["n_clips"],
               "n_pos_clips": vals[0]["n_pos_clips"], "n_windows": vals[0]["n_windows"],
               "true_win_share": vals[0]["true_win_share"]}
        for k in ("win_ap", "clip_ap", "win_roc_auc", "clip_roc_auc", "win_fnr_at_5fpr",
                  "raw_win_ece", "em_win_ece", "raw_win_brier", "em_win_brier",
                  "raw_win_nll", "em_share_est", "em_share_abs_err", "cc_share_abs_err"):
            arr = np.array([v[k] for v in vals], dtype=float)
            rec[k] = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=0))}
        for opk in ("op_05", "op_em"):
            rec[opk] = {}
            for mk in ("fpr", "fnr", "f1"):
                arr = np.array([v[opk][mk] for v in vals], dtype=float)
                rec[opk][mk] = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=0))}
        agg[s] = rec
    return agg


def format_markdown(model_name: str, agg: dict[str, dict]) -> str:
    def ms(d, k=100.0, dec=2):
        return f"{k * d['mean']:.{dec}f} ± {k * d['sd']:.{dec}f}"

    lines = [
        f"## AeroSonicDB 3K Confirmatory External Validation — {model_name}",
        "",
        "| Slice | Clips (+ac) | Win AP % | Clip AP % | Raw ECE % | EM ECE % | EM |err| pp | F1@0.5 / EM % | FPR@0.5 / EM % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s, r in agg.items():
        if not r.get("valid"):
            continue
        lines.append(
            f"| {s} | {r['n_clips']} ({r['n_pos_clips']}) | {ms(r['win_ap'])} | {ms(r['clip_ap'])} | "
            f"{ms(r['raw_win_ece'])} | {ms(r['em_win_ece'])} | {ms(r['em_share_abs_err'], 100, 1)} | "
            f"{100*r['op_05']['f1']['mean']:.1f} / {100*r['op_em']['f1']['mean']:.1f} | "
            f"{100*r['op_05']['fpr']['mean']:.1f} / {100*r['op_em']['fpr']['mean']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def permutation_check_embeddings(X_tr: np.ndarray, y_tr: np.ndarray,
                                 X_te: np.ndarray, y_te: np.ndarray,
                                 n_perm: int = 1000, seed: int = 0) -> dict:
    """Fast CPU permutation test on frozen embeddings (closes audit register F-06)."""
    rng = np.random.default_rng(seed)
    clf_real = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(X_tr, y_tr)
    real_auc = float(roc_auc_score(y_te, clf_real.predict_proba(X_te)[:, 1]))
    perm_aucs = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        yp = rng.permutation(y_tr)
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=200).fit(X_tr, yp)
        perm_aucs[b] = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])
    pval = float((np.sum(perm_aucs >= real_auc) + 1) / (n_perm + 1))
    return {
        "n_perm": n_perm,
        "real_auc": real_auc,
        "perm_mean_auc": float(perm_aucs.mean()),
        "perm_sd_auc": float(perm_aucs.std(ddof=1)),
        "perm_q05_q95": [float(np.percentile(perm_aucs, 5)), float(np.percentile(perm_aucs, 95))],
        "share_above_05": float((perm_aucs > 0.5).mean()),
        "p_value": pval,
    }


def _score_windows_ast(models, waves_16k: list[np.ndarray], dev, bs: int = 64) -> np.ndarray:
    """Return (n_models, n_windows) probability array."""
    import torch
    from metaast.fbank import logmel

    feats = torch.stack([logmel(w) for w in waves_16k])
    out = np.zeros((len(models), len(waves_16k)), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(feats), bs):
            xb = feats[i:i + bs].to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                for m_idx, m in enumerate(models):
                    p = torch.sigmoid(m(xb)["logit"].float()).cpu().numpy()
                    out[m_idx, i:i + len(p)] = p
    return out


def _score_windows_cnn(models, arr_16k: np.ndarray, dev, bs: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Resample one 16k clip to 22.05k, extract 216x13 MFCC windows, score with all fold CNN models."""
    import torch

    g = int(np.gcd(SR, fx.SAMPLE_RATE))
    y22 = resample_poly(arr_16k, fx.SAMPLE_RATE // g, SR // g).astype(np.float32)
    m = fx.mfcc(y22)
    wins, starts = fx.frame_windows(m, hop_seconds=2.5)
    out = np.zeros((len(models), len(wins)), dtype=np.float32)
    with torch.no_grad():
        for m_idx, model in enumerate(models):
            probs = []
            for i in range(0, len(wins), bs):
                xb = torch.as_tensor(wins[i:i + bs], dtype=torch.float32, device=dev)
                probs.append(torch.sigmoid(model(xb)).cpu().numpy())
            out[m_idx] = np.concatenate(probs)
    return out, starts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["ast_ckpt", "cnn_ckpt", "probe_ast", "probe_passt", "probe_efficientat"])
    ap.add_argument("--meta3k", required=True, help="postv1_meta.csv")
    ap.add_argument("--tar_dir", required=True, help="directory with fold_0..4_postv1.tar")
    ap.add_argument("--v1_meta", required=True, help="v1.1.2 sample_meta.csv (for unseen hex_ids and probe training)")
    ap.add_argument("--v1_wav_dir", help="v1.1.2 wav16k directory (required for probe_* modes)")
    ap.add_argument("--ckpt_glob", help="glob for 5 fold .pt checkpoints (required for *_ckpt modes)")
    ap.add_argument("--efficientat_repo", default="/kaggle/working/EfficientAT")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--max_clips", type=int, default=0, help="debug cap (0 = all clips)")
    ap.add_argument("--run_perm_check", action="store_true", help="with probe_ast: run 1000-perm shuffle check on v1 fold 1")
    a = ap.parse_args(argv)

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta3k = load_postv1_meta(a.meta3k)
    if a.max_clips > 0:
        meta3k = meta3k.head(a.max_clips).reset_index(drop=True)
    v1_df = pd.read_csv(a.v1_meta)
    v1_hex = set(v1_df.loc[v1_df["class"].astype(str) == "1", "hex_id"].dropna().astype(str)) if "hex_id" in v1_df.columns else set()
    print(f"[{a.mode}] 3K post-v1 clips: {len(meta3k)}, v1 unique hex_ids: {len(v1_hex)}, device: {dev}", flush=True)

    seg = int(5 * SR)
    hop = int(2.5 * SR)

    if a.mode == "ast_ckpt":
        import glob
        from metaast.models import DEFAULT_CKPT, MetaAST, build_ast

        ckpts = sorted(glob.glob(a.ckpt_glob))
        assert len(ckpts) == 5, f"Expected 5 fold checkpoints, got {len(ckpts)}: {ckpts}"
        models = []
        for cp in ckpts:
            m = MetaAST(build_ast(DEFAULT_CKPT, max_length=512, pretrained=False))
            sd = torch.load(cp, map_location="cpu", weights_only=True)
            m.load_state_dict(sd, strict=True)
            models.append(m.to(dev).eval())
        n_folds = len(models)
        fnames, starts_all, labels_all = [], [], []
        scores_by_fold = [[] for _ in range(n_folds)]
        for k, (_, row, arr) in enumerate(iter_tar_wavs(a.tar_dir, meta3k)):
            st = window_starts(len(arr), seg_len=seg, hop=hop)
            waves = [arr[s:s + seg] for s in st]
            probs = _score_windows_ast(models, waves, dev, bs=a.bs)
            fnames.extend([row["filename"]] * len(st))
            starts_all.extend([s / SR for s in st])
            labels_all.extend([int(row["label"])] * len(st))
            for fi in range(n_folds):
                scores_by_fold[fi].append(probs[fi])
            if (k + 1) % 500 == 0:
                print(f"  scored {k + 1}/{len(meta3k)} clips", flush=True)
        scores_by_fold = [np.concatenate(x) for x in scores_by_fold]

    elif a.mode == "cnn_ckpt":
        import glob
        from metaast.models.cnn_mfcc import CNNMFCC

        ckpts = sorted(glob.glob(a.ckpt_glob))
        assert len(ckpts) == 5, f"Expected 5 fold checkpoints, got {len(ckpts)}: {ckpts}"
        models = []
        for cp in ckpts:
            m = CNNMFCC()
            sd = torch.load(cp, map_location="cpu", weights_only=True)
            m.load_state_dict(sd, strict=True)
            models.append(m.to(dev).eval())
        n_folds = len(models)
        fnames, starts_all, labels_all = [], [], []
        scores_by_fold = [[] for _ in range(n_folds)]
        for k, (_, row, arr) in enumerate(iter_tar_wavs(a.tar_dir, meta3k)):
            probs, st = _score_windows_cnn(models, arr, dev, bs=512)
            fnames.extend([row["filename"]] * len(st))
            starts_all.extend(st.tolist())
            labels_all.extend([int(row["label"])] * len(st))
            for fi in range(n_folds):
                scores_by_fold[fi].append(probs[fi])
            if (k + 1) % 500 == 0:
                print(f"  scored {k + 1}/{len(meta3k)} clips", flush=True)
        scores_by_fold = [np.concatenate(x) for x in scores_by_fold]

    else:
        # Frozen probes: fit 5-fold balanced LogisticRegression on v1.1.2 exactly as scripts/zeroshot.py does
        import zeroshot as zs
        from metaast.data import AudioStore, fold_split, load_meta

        if a.mode == "probe_ast":
            scorer = zs.Scorer(zs.DEFAULT_CKPT, dev, frames=512)
        elif a.mode == "probe_passt":
            scorer = zs.build_passt(dev)
        else:
            scorer = zs.build_efficientat(a.efficientat_repo, dev)

        v1_meta = load_meta(a.v1_meta)
        store = AudioStore(a.v1_wav_dir)
        cv = v1_meta[v1_meta["train_test"].astype(str).str.lower() == "train"].reset_index(drop=True)
        print(f"[{a.mode}] Extracting v1.1.2 CV embeddings ({len(cv)} clips)...", flush=True)
        emb_list, lab_list, fold_list, clip_list = [], [], [], []
        batch_w, batch_meta = [], []

        def flush_v1():
            if not batch_w:
                return
            _, emb = scorer(batch_w)
            emb_list.append(emb)
            for fl, lb, cl in batch_meta:
                fold_list.append(fl); lab_list.append(lb); clip_list.append(cl)
            batch_w.clear(); batch_meta.clear()

        for i, r in cv.iterrows():
            w = store.get(r["filename"])
            for s in window_starts(len(w), seg_len=seg, hop=hop):
                batch_w.append(w[s:s + seg])
                batch_meta.append((int(float(r["fold"])), int(r["label"]), i))
                if len(batch_w) >= a.bs:
                    flush_v1()
        flush_v1()
        X_v1 = np.concatenate(emb_list)
        y_v1 = np.array(lab_list, dtype=int)
        f_v1 = np.array(fold_list, dtype=int)
        c_v1 = np.array(clip_list, dtype=int)

        probes = []
        for test_fold in range(1, 6):
            val_fold = test_fold % 5 + 1
            tr_m = (f_v1 != test_fold) & (f_v1 != val_fold)
            va_m = f_v1 == val_fold
            best_c, best_ap, best_clf = 1.0, -1.0, None
            for C in zs.C_GRID:
                clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(X_v1[tr_m], y_v1[tr_m])
                pv = clf.predict_proba(X_v1[va_m])[:, 1]
                vdf = pd.DataFrame({"c": c_v1[va_m], "y": y_v1[va_m], "p": pv}).groupby("c").agg(y=("y", "first"), p=("p", "mean"))
                apv = float(average_precision_score(vdf["y"], vdf["p"]))
                if apv > best_ap:
                    best_ap, best_c, best_clf = apv, C, clf
            probes.append(best_clf)
            print(f"  v1 fold {test_fold}: probe C={best_c}, val clip AP={best_ap*100:.2f}", flush=True)

        if a.run_perm_check and a.mode == "probe_ast":
            tr1 = (f_v1 != 1) & (f_v1 != 2)
            te1 = f_v1 == 1
            perm = permutation_check_embeddings(X_v1[tr1], y_v1[tr1], X_v1[te1], y_v1[te1], n_perm=1000, seed=0)
            (out_dir / "perm_check_ast512_f1.json").write_text(json.dumps(perm, indent=2))
            print("PERM CHECK (1000 perms, fold 1):", json.dumps(perm), flush=True)

        n_folds = 5
        fnames, starts_all, labels_all = [], [], []
        scores_by_fold = [[] for _ in range(n_folds)]
        zs_scores = []
        batch_w, batch_info = [], []

        def flush_3k():
            if not batch_w:
                return
            sc, emb = scorer(batch_w)
            zs_scores.append(sc["zs_max"])
            for fi, clf in enumerate(probes):
                scores_by_fold[fi].append(clf.predict_proba(emb)[:, 1].astype(np.float32))
            for fn, st_s, lb in batch_info:
                fnames.append(fn); starts_all.append(st_s); labels_all.append(lb)
            batch_w.clear(); batch_info.clear()

        for k, (_, row, arr) in enumerate(iter_tar_wavs(a.tar_dir, meta3k)):
            for s in window_starts(len(arr), seg_len=seg, hop=hop):
                batch_w.append(arr[s:s + seg])
                batch_info.append((row["filename"], s / SR, int(row["label"])))
                if len(batch_w) >= a.bs:
                    flush_3k()
            if (k + 1) % 500 == 0:
                print(f"  scored {k + 1}/{len(meta3k)} clips", flush=True)
        flush_3k()
        scores_by_fold = [np.concatenate(x) for x in scores_by_fold]
        zs_all = np.concatenate(zs_scores)
        zs_wdf = pd.DataFrame({"filename": fnames, "window_start": starts_all, "label": labels_all, "score": zs_all})
        zs_res = evaluate_slices(zs_wdf, meta3k, v1_hex)
        (out_dir / f"{a.mode}_zeroshot_3k.json").write_text(json.dumps(zs_res, indent=2))

    # Aggregate 5 folds
    fold_results = []
    clip_pred_parts = []
    for fi in range(n_folds):
        wdf = pd.DataFrame({"filename": fnames, "window_start": starts_all, "label": labels_all,
                            "score": scores_by_fold[fi]})
        fold_results.append(evaluate_slices(wdf, meta3k, v1_hex))
        cdf = wdf.groupby("filename", sort=False).agg(label=("label", "first"), score=("score", "mean")).reset_index()
        cdf["fold"] = fi + 1
        clip_pred_parts.append(cdf)

    agg = aggregate_folds(fold_results)
    md = format_markdown(a.mode, agg)
    (out_dir / f"{a.mode}_3k_summary.json").write_text(json.dumps({"mode": a.mode, "folds": fold_results, "aggregate": agg}, indent=2))
    (out_dir / f"{a.mode}_3k_summary.md").write_text(md)
    pd.concat(clip_pred_parts, ignore_index=True).to_csv(out_dir / f"{a.mode}_3k_clip_preds.csv", index=False)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
