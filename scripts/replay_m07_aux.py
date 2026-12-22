#!/usr/bin/env python
"""Milestone M07 Auxiliary Replay: Full-grid v1 (4,320 windows) + lossless float64 keyed 3K predictions
and strictly disjoint held-out source-fold calibrators for CNN-22k checkpoints and frozen probes
(AST, EfficientAT, PaSST, plus zero-shot AudioSet heads with is_zeroshot=True).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.special import expit, logit as sp_logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from metaast import adapt, calibration_fit, envset, scorer  # noqa: E402
from metaast import features as fx  # noqa: E402
from metaast import fields as F  # noqa: E402
from metaast.data import AudioStore, fold_split, load_meta  # noqa: E402
from metaast.segments import SR, window_starts  # noqa: E402
import eval_asdb3k as e3k  # noqa: E402
import eval_q1_3a as q3a  # noqa: E402

SEG_SAMPLES = int(5 * SR)
HOP_SAMPLES = int(2.5 * SR)


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return sp_logit(np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7))


def _fit_disjoint_calibrators_from_logits(
    v1_meta: pd.DataFrame,
    fold_ids: list[int],
    logits_by_fold_fn,
) -> dict:
    """Fit strictly disjoint Temperature + Platt calibrators on held-out CV fold te_df for each fold."""
    grp_col = F.SESSION if F.SESSION in v1_meta.columns else F.FILENAME
    cals = {}
    for fi in fold_ids:
        tr_df, va_df, te_df = fold_split(v1_meta, fi)
        te_logits, te_y, te_grps = logits_by_fold_fn(fi, te_df, grp_col)
        cal = calibration_fit.fit_source_calibrators(
            te_logits,
            te_y,
            te_grps,
            train_groups=set(tr_df[grp_col].astype(str)),
            selection_groups=set(va_df[grp_col].astype(str)),
        )
        cal["fold"] = int(fi)
        cal["calibration_split"] = "heldout_source_cv_fold"
        cals[f"fold_{fi}"] = cal
    return cals


def run_cnn_replay(args, v1_meta: pd.DataFrame, meta3k: pd.DataFrame, v1_hex: set[str], dev, out_dir: Path) -> dict:
    import torch
    from metaast.models.cnn_mfcc import CNNMFCC

    ckpt_map = dict(q3a.parse_fold_checkpoints(args.cnn_glob))
    folds = sorted(ckpt_map.keys())
    models = []
    for fi in folds:
        m = CNNMFCC()
        sd = torch.load(ckpt_map[fi], map_location="cpu", weights_only=True)
        m.load_state_dict(sd, strict=True)
        models.append(m.to(dev).eval())

    def _score_clip_22k_logits(arr_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = int(np.gcd(SR, fx.SAMPLE_RATE))
        y22 = resample_poly(arr_16k, fx.SAMPLE_RATE // g, SR // g).astype(np.float32)
        mf = fx.mfcc(y22)
        wins, starts = fx.frame_windows(mf, hop_seconds=2.5)
        out_lg = np.zeros((len(models), len(wins)), dtype=np.float64)
        with torch.no_grad():
            for mi, m in enumerate(models):
                parts = []
                for i in range(0, len(wins), 512):
                    xb = torch.as_tensor(wins[i:i + 512], dtype=torch.float32, device=dev)
                    parts.append(m(xb).double().cpu().numpy())
                out_lg[mi] = np.concatenate(parts)
        return out_lg, starts

    def _score_5s_22k_logits(waves_22k: list[np.ndarray]) -> np.ndarray:
        feats = []
        for w in waves_22k:
            mf = fx.mfcc(w)
            if mf.shape[0] < fx.FRAMES_PER_SEGMENT:
                mf = np.pad(mf, ((0, fx.FRAMES_PER_SEGMENT - mf.shape[0]), (0, 0)))
            feats.append(mf[:fx.FRAMES_PER_SEGMENT].astype(np.float32))
        arr = np.stack(feats, axis=0)
        out_lg = np.zeros((len(models), len(arr)), dtype=np.float64)
        with torch.no_grad():
            for mi, m in enumerate(models):
                parts = []
                for i in range(0, len(arr), 512):
                    xb = torch.as_tensor(arr[i:i + 512], dtype=torch.float32, device=dev)
                    parts.append(m(xb).double().cpu().numpy())
                out_lg[mi] = np.concatenate(parts)
        return out_lg

    # 1. Disjoint source-fold calibrators on v1 te_df (22.05 kHz native audio with official clip_path + offset/duration)
    def _te_logits_fn(fi: int, te_df: pd.DataFrame, grp_col: str):
        mi = folds.index(fi)
        lgs, ys, grps = [], [], []
        for _, row in te_df.iterrows():
            fn = str(row[F.FILENAME])
            yv = int(row["y"])
            gv = str(row[grp_col])
            path = fx.clip_path(args.v1_data_dir, yv, fn)
            y22 = fx.load_audio(
                path,
                offset=row[F.OFFSET] if F.OFFSET in row.index else None,
                duration=row[F.DURATION] if F.DURATION in row.index else None,
            )
            mf = fx.mfcc(y22)
            wins, _ = fx.frame_windows(mf, hop_seconds=2.5)
            with torch.no_grad():
                xb = torch.as_tensor(wins, dtype=torch.float32, device=dev)
                lg = models[mi](xb).double().cpu().numpy()
            lgs.append(lg)
            ys.extend([yv] * len(lg))
            grps.extend([gv] * len(lg))
        return np.concatenate(lgs), np.asarray(ys, dtype=int), grps

    cals = _fit_disjoint_calibrators_from_logits(v1_meta, folds, _te_logits_fn)
    calibration_fit.save_calibrator(cals, out_dir / "cnn_ckpt_calibrators.json")

    # 2. Full-grid v1 (4,320 nominal 5-s windows, native 22.05 kHz)
    env_fnames, env_starts, env_y, env_y_raw, env_waves = [], [], [], [], []
    for fn, s_idx, lab, w in envset.iter_env_segments(args.v1_data_dir, sr=fx.SAMPLE_RATE, keep_ignore=True):
        env_fnames.append(fn)
        env_starts.append(float(s_idx * envset.SEGMENT_SECONDS))
        env_y.append(-1 if lab == "ignore" else int(lab))
        env_y_raw.append(str(lab))
        env_waves.append(w)
    env_lg = _score_5s_22k_logits(env_waves)
    env_p = expit(env_lg)
    v1_rows = []
    v1_evals = []
    for mi, fi in enumerate(folds):
        df_f = pd.DataFrame({
            "filename": env_fnames, "window_start": env_starts,
            "label": env_y, "label_raw": env_y_raw,
            "fold": fi, "seed": 0, "logit": env_lg[mi], "score": env_p[mi],
        })
        v1_rows.append(df_f)
        v1_evals.append(envset.evaluate_env_adaptation(df_f, prior_src=adapt.SOURCE_PRIOR))
    scorer.save_keyed_predictions(pd.concat(v1_rows, ignore_index=True), out_dir / "cnn_ckpt_v1_fullgrid_preds.csv")

    # 3. Lossless float64 3K windows + clips
    fnames, starts_all, labels_all = [], [], []
    lg_by_fold = [[] for _ in folds]
    for k, (_, row, arr) in enumerate(e3k.iter_tar_wavs(args.tar_dir, meta3k)):
        lgs, st = _score_clip_22k_logits(arr)
        fnames.extend([row["filename"]] * len(st))
        starts_all.extend(st.tolist())
        labels_all.extend([int(row["label"])] * len(st))
        for mi in range(len(folds)):
            lg_by_fold[mi].append(lgs[mi])
        if (k + 1) % 1000 == 0:
            print(f"  [cnn_ckpt] 3K scored {k + 1}/{len(meta3k)} clips", flush=True)

    win_parts, clip_parts, fold_res = [], [], []
    for mi, fi in enumerate(folds):
        lg_vec = np.concatenate(lg_by_fold[mi])
        sc_vec = expit(lg_vec)
        wdf = pd.DataFrame({
            "filename": fnames, "window_start": starts_all, "label": labels_all,
            "fold": fi, "seed": 0, "logit": lg_vec, "score": sc_vec,
        })
        win_parts.append(wdf)
        fold_res.append(e3k.evaluate_slices(wdf, meta3k, v1_hex))
        cdf = wdf.groupby("filename", as_index=False).agg(label=("label", "first"), score=("score", "mean"))
        cdf["fold"] = fi
        cdf["seed"] = 0
        clip_parts.append(cdf)

    pd.concat(win_parts, ignore_index=True).sort_values(["filename", "window_start", "fold", "seed"], kind="mergesort").to_csv(
        out_dir / "cnn_ckpt_3k_win_preds.csv.gz", index=False, float_format="%.17g", compression="gzip"
    )
    scorer.save_keyed_predictions(pd.concat(clip_parts, ignore_index=True), out_dir / "cnn_ckpt_3k_clip_preds.csv")
    summary = {"mode": "cnn_ckpt", "v1_env_folds": v1_evals, "asdb3k_aggregate": e3k.aggregate_folds(fold_res)}
    (out_dir / "cnn_ckpt_m07_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_probe_replay(mode: str, args, v1_meta: pd.DataFrame, meta3k: pd.DataFrame, v1_hex: set[str], dev, out_dir: Path) -> dict:
    import zeroshot as zs

    if mode == "probe_ast":
        sc_obj = zs.Scorer(zs.DEFAULT_CKPT, dev, frames=512)
    elif mode == "probe_passt":
        sc_obj = zs.build_passt(dev)
    elif mode == "probe_efficientat":
        sc_obj = zs.build_efficientat(args.efficientat_repo, dev)
    else:
        raise ValueError(f"Unknown probe mode: {mode}")

    print(f"[{mode}] Extracting v1.1.2 embeddings...", flush=True)
    win_v1, X_v1 = zs.score_clips(v1_meta, AudioStore(args.v1_wav_dir), sc_obj, args.bs)

    probes = {}
    folds = [1, 2, 3, 4, 5]
    for fi in folds:
        tr_df, va_df, _ = fold_split(v1_meta, fi)
        tr_m = win_v1["filename"].isin(set(tr_df[F.FILENAME].astype(str))).to_numpy()
        va_m = win_v1["filename"].isin(set(va_df[F.FILENAME].astype(str))).to_numpy()
        best_ap, best_c, best_clf = zs.fit_probe(
            X_v1[tr_m], win_v1.loc[tr_m, "label"].to_numpy(),
            X_v1[va_m], win_v1.loc[va_m, "label"].to_numpy(),
            win_v1.loc[va_m, "filename"],
        )
        probes[fi] = best_clf
        print(f"  [{mode} f{fi}] C={best_c} val_clip_ap={100*best_ap:.2f}%", flush=True)

    # Disjoint source-fold calibrators on te_df
    fname_to_grp = dict(zip(v1_meta[F.FILENAME].astype(str), v1_meta[F.SESSION if F.SESSION in v1_meta.columns else F.FILENAME].astype(str)))

    def _te_logits_fn(fi: int, te_df: pd.DataFrame, grp_col: str):
        te_m = win_v1["filename"].isin(set(te_df[F.FILENAME].astype(str))).to_numpy()
        p_te = probes[fi].predict_proba(X_v1[te_m])[:, 1].astype(np.float64)
        grps = [fname_to_grp[fn] for fn in win_v1.loc[te_m, "filename"].astype(str)]
        return _safe_logit(p_te), win_v1.loc[te_m, "label"].to_numpy(dtype=int), grps

    cals = _fit_disjoint_calibrators_from_logits(v1_meta, folds, _te_logits_fn)
    calibration_fit.save_calibrator(cals, out_dir / f"{mode}_calibrators.json")

    # Full-grid v1 (4,320 nominal 5-s windows)
    env_fnames, env_starts, env_y, env_y_raw, env_waves = [], [], [], [], []
    for fn, s_idx, lab, w in envset.iter_env_segments(args.v1_data_dir, sr=SR, keep_ignore=True):
        env_fnames.append(fn)
        env_starts.append(float(s_idx * envset.SEGMENT_SECONDS))
        env_y.append(-1 if lab == "ignore" else int(lab))
        env_y_raw.append(str(lab))
        env_waves.append(w.astype(np.float32))

    env_zs_parts, env_emb_parts = [], []
    for i in range(0, len(env_waves), args.bs):
        sc_b, emb_b = sc_obj(env_waves[i:i + args.bs])
        env_zs_parts.append(np.asarray(sc_b["zs_max"], dtype=np.float64))
        env_emb_parts.append(emb_b)
    env_zs = np.concatenate(env_zs_parts)
    env_emb = np.vstack(env_emb_parts)

    v1_rows, v1_evals = [], []
    for fi in folds:
        p_f = probes[fi].predict_proba(env_emb)[:, 1].astype(np.float64)
        df_f = pd.DataFrame({
            "filename": env_fnames, "window_start": env_starts,
            "label": env_y, "label_raw": env_y_raw,
            "fold": fi, "seed": 0, "logit": _safe_logit(p_f), "score": p_f,
        })
        v1_rows.append(df_f)
        v1_evals.append(envset.evaluate_env_adaptation(df_f, prior_src=adapt.SOURCE_PRIOR))
    scorer.save_keyed_predictions(pd.concat(v1_rows, ignore_index=True), out_dir / f"{mode}_v1_fullgrid_preds.csv")
    zs_v1_df = pd.DataFrame({
        "filename": env_fnames, "window_start": env_starts,
        "label": env_y, "label_raw": env_y_raw, "score": env_zs,
    })
    scorer.save_keyed_predictions(zs_v1_df, out_dir / f"{mode}_zeroshot_v1_fullgrid_preds.csv")

    # Lossless float64 3K windows + clips (probe + zero-shot)
    fnames, starts_all, labels_all = [], [], []
    probe_scores = {fi: [] for fi in folds}
    zs_scores = []
    bw, binfo = [], []

    def _flush():
        if not bw:
            return
        sc_b, emb_b = sc_obj(bw)
        zs_scores.append(np.asarray(sc_b["zs_max"], dtype=np.float64))
        for fi in folds:
            probe_scores[fi].append(probes[fi].predict_proba(emb_b)[:, 1].astype(np.float64))
        for fn, st_s, lb in binfo:
            fnames.append(fn); starts_all.append(st_s); labels_all.append(lb)
        bw.clear(); binfo.clear()

    for k, (_, row, arr) in enumerate(e3k.iter_tar_wavs(args.tar_dir, meta3k)):
        for s in window_starts(len(arr), seg_len=SEG_SAMPLES, hop=HOP_SAMPLES):
            bw.append(arr[s:s + SEG_SAMPLES].astype(np.float32))
            binfo.append((row["filename"], s / SR, int(row["label"])))
            if len(bw) >= args.bs:
                _flush()
        if (k + 1) % 1000 == 0:
            print(f"  [{mode}] 3K scored {k + 1}/{len(meta3k)} clips", flush=True)
    _flush()

    win_parts, clip_parts, fold_res = [], [], []
    for fi in folds:
        sc_vec = np.concatenate(probe_scores[fi])
        wdf = pd.DataFrame({
            "filename": fnames, "window_start": starts_all, "label": labels_all,
            "fold": fi, "seed": 0, "logit": _safe_logit(sc_vec), "score": sc_vec,
        })
        win_parts.append(wdf)
        fold_res.append(e3k.evaluate_slices(wdf, meta3k, v1_hex))
        cdf = wdf.groupby("filename", as_index=False).agg(label=("label", "first"), score=("score", "mean"))
        cdf["fold"] = fi
        cdf["seed"] = 0
        clip_parts.append(cdf)

    pd.concat(win_parts, ignore_index=True).sort_values(["filename", "window_start", "fold", "seed"], kind="mergesort").to_csv(
        out_dir / f"{mode}_3k_win_preds.csv.gz", index=False, float_format="%.17g", compression="gzip"
    )
    scorer.save_keyed_predictions(pd.concat(clip_parts, ignore_index=True), out_dir / f"{mode}_3k_clip_preds.csv")

    zs_vec = np.concatenate(zs_scores)
    zs_wdf = pd.DataFrame({"filename": fnames, "window_start": starts_all, "label": labels_all, "score": zs_vec})
    zs_3k = e3k.evaluate_slices(zs_wdf, meta3k, v1_hex, is_zeroshot=True)
    zs_cdf = zs_wdf.groupby("filename", as_index=False).agg(label=("label", "first"), score=("score", "mean"))
    scorer.save_keyed_predictions(zs_cdf, out_dir / f"{mode}_zeroshot_3k_clip_preds.csv")
    (out_dir / f"{mode}_zeroshot_3k.json").write_text(json.dumps(zs_3k, indent=2), encoding="utf-8")

    summary = {"mode": mode, "v1_env_folds": v1_evals, "asdb3k_aggregate": e3k.aggregate_folds(fold_res)}
    (out_dir / f"{mode}_m07_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["cnn_ckpt", "probe_ast", "probe_efficientat", "probe_passt"])
    ap.add_argument("--v1_meta", required=True)
    ap.add_argument("--v1_wav_dir", required=True)
    ap.add_argument("--v1_data_dir", required=True)
    ap.add_argument("--meta3k", required=True)
    ap.add_argument("--tar_dir", required=True)
    ap.add_argument("--cnn_glob", default="")
    ap.add_argument("--efficientat_repo", default="/tmp/EfficientAT")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    v1_meta = load_meta(args.v1_meta)
    meta3k = e3k.load_postv1_meta(args.meta3k)
    v1_df = F.normalise_columns(pd.read_csv(args.v1_meta))
    v1_hex = set(v1_df.loc[F.label_of(v1_df) == 1, F.HEX_ID].dropna().astype(str)) if F.HEX_ID in v1_df.columns else set()

    if args.mode == "cnn_ckpt":
        run_cnn_replay(args, v1_meta, meta3k, v1_hex, dev, out_dir)
    else:
        run_probe_replay(args.mode, args, v1_meta, meta3k, v1_hex, dev, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
