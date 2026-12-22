#!/usr/bin/env python
"""Milestone M09: Controlled Acoustic Perturbations, Equal-Duration 5-s Crops, and Duration-Only Baseline.

Tests what actually drives calibration drift on held-out audio without changing the acoustic content:
  1. Controlled DSP perturbations on identical held-out v1.1.2 5-s audio windows (with bypass & sham controls):
     - bypass_0db (exact identity)
     - sham_rfft_roundtrip (FFT->iFFT unity gain numerical-noise check)
     - resample_16_22_16 (16k -> 22.05k -> 16k)
     - gain_m12db, gain_m6db, gain_p6db
     - hpf_80hz, hpf_150hz, hpf_300hz (2nd-order Butterworth)
     - lpf_4000hz, lpf_6000hz (2nd-order Butterworth)
     - tilt_m6db, tilt_m3db, tilt_p3db, tilt_p6db (rFFT spectral tilt in dB/oct around 1 kHz, RMS-matched)
  2. Equal-duration 5-s crop evaluation on 3K (center crop + repeated random crops) vs full-clip mean.
  3. Duration-only baseline on 3K (5-fold CV + train-Mic1/test-Mic2 LogisticRegression on clip duration alone).
  4. Grouped Mic-1 vs Mic-2 per-date/site PSD contrast check using eval_q1_3a.welch_psd_audible.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from metaast import scorer  # noqa: E402
from metaast import fields as F  # noqa: E402
from metaast.data import AudioStore, fold_split, load_meta  # noqa: E402
from metaast.segments import SR, window_starts  # noqa: E402
import eval_asdb3k as e3k  # noqa: E402
import eval_q1_3a as q3a  # noqa: E402

PERTURBATIONS = (
    "bypass_0db",
    "sham_rfft_roundtrip",
    "resample_16_22_16",
    "gain_m12db",
    "gain_m6db",
    "gain_p6db",
    "hpf_80hz",
    "hpf_150hz",
    "hpf_300hz",
    "lpf_4000hz",
    "lpf_6000hz",
    "tilt_m6db",
    "tilt_m3db",
    "tilt_p3db",
    "tilt_p6db",
)

SEG_SAMPLES = int(5 * SR)


def apply_perturbation(wave: np.ndarray, kind: str, sr: int = SR) -> np.ndarray:
    """Apply one deterministic DSP perturbation to a 1-D mono waveform."""
    x = np.asarray(wave, dtype=np.float32).reshape(-1)
    if kind == "bypass_0db":
        return x.copy()
    if kind == "sham_rfft_roundtrip":
        y = np.fft.irfft(np.fft.rfft(x.astype(np.float64)), n=len(x))
        return y.astype(np.float32)
    if kind == "resample_16_22_16":
        g1 = int(np.gcd(sr, 22050))
        y22 = resample_poly(x.astype(np.float64), 22050 // g1, sr // g1)
        y16 = resample_poly(y22, sr // g1, 22050 // g1)
        if len(y16) < len(x):
            y16 = np.pad(y16, (0, len(x) - len(y16)))
        return y16[: len(x)].astype(np.float32)
    if kind.startswith("gain_"):
        db_map = {"gain_m12db": -12.0, "gain_m6db": -6.0, "gain_p6db": 6.0}
        if kind not in db_map:
            raise ValueError(f"Unknown gain kind: {kind}")
        scale = 10.0 ** (db_map[kind] / 20.0)
        y = np.clip(x.astype(np.float64) * scale, -0.99, 0.99)
        return y.astype(np.float32)
    if kind.startswith("hpf_"):
        cutoff = float(kind.replace("hpf_", "").replace("hz", ""))
        sos = butter(2, cutoff / (0.5 * sr), btype="highpass", output="sos")
        return sosfilt(sos, x.astype(np.float64)).astype(np.float32)
    if kind.startswith("lpf_"):
        cutoff = float(kind.replace("lpf_", "").replace("hz", ""))
        sos = butter(2, min(cutoff, 0.94 * 0.5 * sr) / (0.5 * sr), btype="lowpass", output="sos")
        return sosfilt(sos, x.astype(np.float64)).astype(np.float32)
    if kind.startswith("tilt_"):
        slope_map = {"tilt_m6db": -6.0, "tilt_m3db": -3.0, "tilt_p3db": 3.0, "tilt_p6db": 6.0}
        if kind not in slope_map:
            raise ValueError(f"Unknown tilt kind: {kind}")
        y = x.astype(np.float64)
        rms_in = float(np.sqrt(np.mean(y ** 2)))
        if rms_in < 1e-8:
            return x.copy()
        freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
        f_ref = np.maximum(freqs, 60.0)
        gain_db = np.clip(slope_map[kind] * np.log2(f_ref / 1000.0), -18.0, 18.0)
        gain_db[0] = 0.0
        y_t = np.fft.irfft(np.fft.rfft(y) * (10.0 ** (gain_db / 20.0)), n=len(y))
        rms_out = float(np.sqrt(np.mean(y_t ** 2)))
        if rms_out > 1e-8 and np.isfinite(rms_out):
            y_t = y_t * (rms_in / rms_out)
        peak = float(np.max(np.abs(y_t)))
        if peak > 0.99:
            y_t = y_t * (0.99 / peak)
        return y_t.astype(np.float32)
    raise ValueError(f"Unknown perturbation kind: {kind!r}")


def equal_duration_crop(arr: np.ndarray, seg_len: int = SEG_SAMPLES, mode: str = "center",
                        rng: np.random.Generator | None = None) -> np.ndarray:
    """Extract a single fixed 5-s crop (center or random) without padding."""
    x = np.asarray(arr, dtype=np.float32).reshape(-1)
    if len(x) < seg_len:
        raise ValueError(f"Clip shorter than {seg_len} samples ({len(x)})")
    if mode == "center":
        s0 = (len(x) - seg_len) // 2
    elif mode == "random":
        if rng is None:
            rng = np.random.default_rng(0)
        s0 = int(rng.integers(0, len(x) - seg_len + 1))
    else:
        raise ValueError(f"Unknown crop mode: {mode!r}")
    return x[s0 : s0 + seg_len].copy()


def duration_only_baseline(meta3k: pd.DataFrame, durations_sec: np.ndarray, seed: int = 0) -> dict:
    """Test whether clip duration alone separates aircraft vs background on 3K (5-fold CV + Mic1->Mic2)."""
    X = np.asarray(durations_sec, dtype=np.float64).reshape(-1, 1)
    y = meta3k["label"].to_numpy(dtype=int)
    mic = meta3k["mic"].astype(str).to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_aucs, cv_aps = [], []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        cv_aucs.append(float(roc_auc_score(y[te], p)))
        cv_aps.append(float(average_precision_score(y[te], p)))

    m1 = mic == "1"
    m2 = mic == "2"
    m1_to_m2 = {}
    if np.any(m1) and np.any(m2) and len(np.unique(y[m1])) == 2 and len(np.unique(y[m2])) == 2:
        clf_m1 = LogisticRegression(class_weight="balanced").fit(X[m1], y[m1])
        p_m2 = clf_m1.predict_proba(X[m2])[:, 1]
        m1_to_m2 = {
            "roc_auc": float(roc_auc_score(y[m2], p_m2)),
            "ap": float(average_precision_score(y[m2], p_m2)),
        }

    return {
        "n_clips": int(len(y)),
        "mean_dur_bg_s": float(X[y == 0].mean()),
        "mean_dur_ac_s": float(X[y == 1].mean()),
        "cv5_roc_auc": {"mean": float(np.mean(cv_aucs)), "sd": float(np.std(cv_aucs, ddof=0))},
        "cv5_ap": {"mean": float(np.mean(cv_aps)), "sd": float(np.std(cv_aps, ddof=0))},
        "train_mic1_test_mic2": m1_to_m2,
    }


def _score_ast_waves(model, waves: list[np.ndarray], dev, bs: int = 64) -> np.ndarray:
    import torch
    from metaast.fbank import logmel

    feats = torch.stack([logmel(w) for w in waves])
    out = np.zeros(len(waves), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(feats), bs):
            xb = feats[i : i + bs].to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                lg = model(xb)["logit"].double()
            out[i : i + len(lg)] = torch.sigmoid(lg).cpu().numpy()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ast_glob", required=True)
    ap.add_argument("--v1_meta", required=True)
    ap.add_argument("--v1_wav_dir", required=True)
    ap.add_argument("--meta3k", required=True)
    ap.add_argument("--tar_dir", required=True)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from metaast.models import MetaAST, build_ast

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    v1_meta = load_meta(args.v1_meta)
    store = AudioStore(args.v1_wav_dir)
    ckpt_map = dict(q3a.parse_fold_checkpoints(args.ast_glob))
    folds = sorted(ckpt_map.keys())

    # 1. Held-out v1.1.2 perturbation suite (using each fold's held-out te_df)
    pert_fold_res: dict[str, list[dict]] = {k: [] for k in PERTURBATIONS}
    for fi in folds:
        m = MetaAST(build_ast(pretrained=None, max_length=512))
        sd = torch.load(ckpt_map[fi], map_location="cpu", weights_only=True)
        sd = {(k[5:] if k.startswith("core.") else k): (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        m.load_state_dict(sd, strict=True)
        m = m.to(dev).eval()

        _, _, te_df = fold_split(v1_meta, fi)
        te_waves, te_y = [], []
        for fn, yv in zip(te_df[F.FILENAME].astype(str), te_df["y"].astype(int)):
            w = store.load(fn)
            for s in window_starts(len(w), seg_len=SEG_SAMPLES, hop=int(2.5 * SR)):
                te_waves.append(w[s : s + SEG_SAMPLES].astype(np.float32))
                te_y.append(int(yv))
        te_y_arr = np.asarray(te_y, dtype=int)

        p_ref = _score_ast_waves(m, te_waves, dev, bs=args.bs)
        for kind in PERTURBATIONS:
            pw_list = [apply_perturbation(w, kind, sr=SR) for w in te_waves]
            p_p = _score_ast_waves(m, pw_list, dev, bs=args.bs)
            sm = scorer.score_binary_unit(te_y_arr, p_p)
            pert_fold_res[kind].append({
                "ap": sm["ap"],
                "brier": sm["brier"],
                "ece": sm["ece"],
                "fpr_05": sm["op_05"]["fpr"],
                "fnr_05": sm["op_05"]["fnr"],
                "mean_abs_score_delta": float(np.mean(np.abs(p_p - p_ref))),
            })
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    pert_summary = {}
    for kind, flist in pert_fold_res.items():
        pert_summary[kind] = {
            k: {"mean": float(np.mean([f[k] for f in flist])), "sd": float(np.std([f[k] for f in flist], ddof=0))}
            for k in flist[0]
        }

    # 2. 3K Equal-Duration 5-s Crops + Duration-Only Baseline + Grouped Date PSD Contrast
    meta3k = e3k.load_postv1_meta(args.meta3k)
    durations_sec = np.zeros(len(meta3k), dtype=np.float64)
    center_waves: list[np.ndarray] = []
    rand_waves: list[np.ndarray] = []
    rng_crop = np.random.default_rng(args.seed + 77)
    psd_rows = []
    row_order: list[int] = []

    for idx, row, arr in e3k.iter_tar_wavs(args.tar_dir, meta3k):
        row_order.append(idx)
        durations_sec[idx] = len(arr) / float(SR)
        center_waves.append(equal_duration_crop(arr, mode="center"))
        rand_waves.append(equal_duration_crop(arr, mode="random", rng=rng_crop))
        _, _, st = q3a.welch_psd_audible(arr)
        psd_rows.append({
            "mic": str(row["mic"]),
            "label": int(row["label"]),
            "date": str(row["date"]),
            "band_60_500hz": st["band_60_500hz"],
            "band_500_2000hz": st["band_500_2000hz"],
            "band_2000_7500hz": st["band_2000_7500hz"],
        })

    dur_res = duration_only_baseline(meta3k, durations_sec, seed=args.seed)

    # Grouped date-mean PSD contrast (treats date as unit instead of clip!)
    psd_df = pd.DataFrame(psd_rows)
    grouped_psd = (
        psd_df.groupby(["mic", "label", "date"], as_index=False)[["band_60_500hz", "band_500_2000hz", "band_2000_7500hz"]]
        .mean()
        .groupby(["mic", "label"], as_index=False)[["band_60_500hz", "band_500_2000hz", "band_2000_7500hz"]]
        .mean()
        .to_dict(orient="records")
    )

    # Score equal-duration center & random crops across 5 AST folds
    sub_meta = meta3k.iloc[row_order].reset_index(drop=True)
    y_3k = sub_meta["label"].to_numpy(dtype=int)
    m1_mask = (sub_meta["mic"] == "1").to_numpy()
    m2_mask = (sub_meta["mic"] == "2").to_numpy()

    eq_res = {"center_crop_5s": {"mic1": [], "mic2": []}, "random_crop_5s": {"mic1": [], "mic2": []}}
    for fi in folds:
        m = MetaAST(build_ast(pretrained=None, max_length=512))
        sd = torch.load(ckpt_map[fi], map_location="cpu", weights_only=True)
        sd = {(k[5:] if k.startswith("core.") else k): (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        m.load_state_dict(sd, strict=True)
        m = m.to(dev).eval()
        for cname, waves_c in (("center_crop_5s", center_waves), ("random_crop_5s", rand_waves)):
            pc = _score_ast_waves(m, waves_c, dev, bs=args.bs)
            for mk, msk in (("mic1", m1_mask), ("mic2", m2_mask)):
                sm = scorer.score_binary_unit(y_3k[msk], pc[msk])
                eq_res[cname][mk].append({
                    "ap": sm["ap"], "brier": sm["brier"], "ece": sm["ece"], "fpr_05": sm["op_05"]["fpr"]
                })
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    eq_summary = {}
    for cname, mdict in eq_res.items():
        eq_summary[cname] = {}
        for mk, flist in mdict.items():
            eq_summary[cname][mk] = {
                k: {"mean": float(np.mean([f[k] for f in flist])), "sd": float(np.std([f[k] for f in flist], ddof=0))}
                for k in flist[0]
            }

    out_obj = {
        "perturbations_v1_heldout": pert_summary,
        "equal_duration_3k_5s": eq_summary,
        "duration_only_3k": dur_res,
        "grouped_date_psd_3k": grouped_psd,
    }
    (out_dir / "m09_acoustic_controls.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    md = [
        "# Milestone M09 — Controlled Acoustic Perturbations & Duration Controls",
        "",
        "## 1. Held-Out Source Audio Perturbations (5-Fold AST)",
        "| Perturbation | AP % | Brier | ECE % | FPR@0.5 % | Mean |Delta p| |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for kind, st in pert_summary.items():
        md.append(
            f"| `{kind}` | {100*st['ap']['mean']:.2f} | {st['brier']['mean']:.4f} | "
            f"{100*st['ece']['mean']:.2f} | {100*st['fpr_05']['mean']:.2f} | {st['mean_abs_score_delta']['mean']:.5f} |"
        )
    md.extend([
        "",
        "## 2. Equal-Duration 5-s Crops on 3K (AST 5-Fold)",
        f"- Center Mic1 AP `{100*eq_summary['center_crop_5s']['mic1']['ap']['mean']:.2f}%`, ECE `{100*eq_summary['center_crop_5s']['mic1']['ece']['mean']:.2f}%`",
        f"- Center Mic2 AP `{100*eq_summary['center_crop_5s']['mic2']['ap']['mean']:.2f}%`, ECE `{100*eq_summary['center_crop_5s']['mic2']['ece']['mean']:.2f}%`",
        "",
        "## 3. Duration-Only Baseline on 3K",
        f"- Mean duration: bg `{dur_res['mean_dur_bg_s']:.2f} s` vs ac `{dur_res['mean_dur_ac_s']:.2f} s` | 5-fold CV AUC `{100*dur_res['cv5_roc_auc']['mean']:.2f}%`, AP `{100*dur_res['cv5_ap']['mean']:.2f}%`",
    ])
    (out_dir / "m09_acoustic_controls.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
