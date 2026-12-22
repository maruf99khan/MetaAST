#!/usr/bin/env python
"""Q1 Closer Notebook 3A: Zero-retraining external, physical PSD, SNR/continuous-stream, and edge benchmarks.

Pre-registered in records/DECISIONS.md (Decision 27). Uses ONLY frozen v1.1.2-trained weights/probes
(zero retraining or tuning on any external dataset):
  1. psd        : Physical Welch PSD analysis of AeroSonicDB 3K mic 1 vs embedded PDM mic 2 (dB vs Hz,
                  band energy ratios, spectral tilt dB/octave) to explain hardware-shift calibration drift.
  2. external   : Cross-continent zero-retraining evaluation on:
                  - ESC-50 (2,000 global Freesound 5-s clips; 40 airplane = 2.0% prior, +helicopter = 4.0%)
                  - UrbanSound8K (optional --us8k_dir; 8,732 NYC street-noise clips, 0% aircraft FA/h test)
  3. snr_stream : (a) Controlled RMS SNR curve (+10, +5, 0, -5, -10 dB) mixing v1 held-out aircraft clips
                  with off-site recording-5 road traffic (20% aircraft prior);
                  (b) Semi-synthetic 1-h continuous multi-site soundscapes splicing unseen 3K mic 2 &
                  loc 3-5 flyovers into off-site/NYC background at 10% and 20% priors to test EM + HMM-6.
  4. bench      : Single-thread CPU + GPU latency (ms/5-s window), RTF, param count, checkpoint MB,
                  and FP16 vs FP32 probability delta across CNN-MFCC, EfficientAT, AST, and PaSST.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly, welch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metaast import adapt, envset, metrics  # noqa: E402
from metaast import features as fx  # noqa: E402
from metaast.segments import SR, non_overlapping_starts, window_starts  # noqa: E402
import calibration  # noqa: E402
import eval_asdb3k as e3k  # noqa: E402

SEG_SAMPLES = int(5 * SR)  # 80,000 samples at 16 kHz


# =============================================================================================== Pure math helpers
def pad_or_crop_5s(arr: np.ndarray, seg_len: int = SEG_SAMPLES, peak_center: bool = False) -> np.ndarray:
    """Return an exact 5-s float32 segment (repeat-pad short clips; center or peak-energy crop long clips)."""
    x = np.asarray(arr, dtype=np.float32).reshape(-1)
    if len(x) == seg_len:
        return x
    if len(x) < seg_len:
        if len(x) == 0:
            return np.zeros(seg_len, dtype=np.float32)
        reps = int(np.ceil(seg_len / len(x)))
        return np.tile(x, reps)[:seg_len].astype(np.float32)
    if peak_center:
        # 1-s hop RMS energy scan to locate peak aircraft energy inside a long flyover clip
        step = SR
        best_s, best_e = 0, -1.0
        for s in range(0, len(x) - seg_len + 1, step):
            e = float(np.mean(x[s:s + seg_len] ** 2))
            if e > best_e:
                best_e, best_s = e, s
        return x[best_s:best_s + seg_len].copy()
    start = (len(x) - seg_len) // 2
    return x[start:start + seg_len].copy()


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix two equal-length waveforms at exact RMS SNR (dB), matching noise RMS reference."""
    s = np.asarray(signal, dtype=np.float64)
    n = np.asarray(noise, dtype=np.float64)
    if len(s) != len(n):
        raise ValueError(f"Length mismatch: {len(s)} vs {len(n)}")
    rms_s = float(np.sqrt(np.mean(s ** 2))) + 1e-12
    rms_n = float(np.sqrt(np.mean(n ** 2))) + 1e-12
    target_rms_s = rms_n * (10.0 ** (snr_db / 20.0))
    mixed = n + s * (target_rms_s / rms_s)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def parse_fold_checkpoints(pattern: str) -> list[tuple[int, str]]:
    """Resolve a 5-fold checkpoint glob strictly by unique fold token `_f1_`..`_f5_` (never lexicographic sort)."""
    if not pattern:
        raise ValueError("Checkpoint glob pattern must be non-empty")
    paths = sorted(glob.glob(pattern))
    if len(paths) != 5:
        raise AssertionError(f"Expected 5 checkpoints matching {pattern!r}, got {len(paths)}")
    by_fold: dict[int, str] = {}
    for p in paths:
        matches = re.findall(r"(?:^|[_-])f([1-5])(?=[_.-]|$)", Path(p).name)
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one fold token (f1..f5) in filename, got {matches!r}: {p}")
        fi = int(matches[0])
        if fi in by_fold:
            raise ValueError(f"Duplicate checkpoint for fold {fi}: {by_fold[fi]} and {p}")
        by_fold[fi] = p
    if set(by_fold.keys()) != {1, 2, 3, 4, 5}:
        raise ValueError(f"Incomplete fold set {sorted(by_fold.keys())} for pattern {pattern!r}")
    return [(fi, by_fold[fi]) for fi in range(1, 6)]


def welch_psd_audible(arr: np.ndarray, sr: int = SR, nperseg: int = 1024,
                      f_low: float = 60.0, f_high: float = 7500.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (freqs_hz, psd_db_audible_norm, clip_stats) with DC removed and power normalized over [f_low, f_high].

    Each clip's Welch PSD is divided by its integrated power in [60, 7500] Hz so that the linear audible-band
    power sums strictly to 1.0 per clip (removing both gain and DC/sub-60 Hz electrical rumble bias).
    """
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    dc_abs = float(abs(np.mean(x))) if len(x) else 0.0
    x_ac = x - (float(np.mean(x)) if len(x) else 0.0)
    f, pxx = welch(x_ac, fs=sr, nperseg=min(nperseg, max(16, len(x_ac))), detrend="constant")
    aud_mask = (f >= f_low) & (f <= f_high)
    ac_mask = f > 0.0
    sub_mask = (f > 0.0) & (f < f_low)
    tot_ac = float(np.sum(pxx[ac_mask])) + 1e-30
    tot_aud = float(np.sum(pxx[aud_mask])) + 1e-30
    pxx_norm = pxx / tot_aud
    psd_db = 10.0 * np.log10(np.maximum(pxx_norm, 1e-15))
    b_low = float(np.sum(pxx_norm[(f >= f_low) & (f < 500.0)]))
    b_mid = float(np.sum(pxx_norm[(f >= 500.0) & (f < 2000.0)]))
    b_high = float(np.sum(pxx_norm[(f >= 2000.0) & (f <= f_high)]))
    clip_stats = {
        "band_60_500hz": b_low,
        "band_500_2000hz": b_mid,
        "band_2000_7500hz": b_high,
        "sub60_ac_share": float(np.sum(pxx[sub_mask]) / tot_ac),
        "dc_offset_abs": dc_abs,
    }
    return f, psd_db, clip_stats


def welch_psd_db(arr: np.ndarray, sr: int = SR, nperseg: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Return (freqs_hz, psd_db) with DC removed and power normalized over the audible 60-7500 Hz band."""
    f, psd_db, _ = welch_psd_audible(arr, sr=sr, nperseg=nperseg)
    return f, psd_db


def spectral_shape_stats(freqs: np.ndarray, psd_db_mean: np.ndarray,
                         f_low: float = 60.0, f_high: float = 7500.0) -> dict:
    """Compute audible-band energy shares (linear power, 60-7500 Hz) and spectral tilt (dB/octave, 125-4000 Hz)."""
    p_lin = 10.0 ** (psd_db_mean / 10.0)
    aud = (freqs >= f_low) & (freqs <= f_high)
    tot = float(np.sum(p_lin[aud])) + 1e-15
    b_low = float(np.sum(p_lin[(freqs >= f_low) & (freqs < 500.0)]) / tot)
    b_mid = float(np.sum(p_lin[(freqs >= 500.0) & (freqs < 2000.0)]) / tot)
    b_high = float(np.sum(p_lin[(freqs >= 2000.0) & (freqs <= f_high)]) / tot)
    mask = (freqs >= 125.0) & (freqs <= 4000.0)
    octaves = np.log2(freqs[mask] / 125.0)
    slope = float(np.polyfit(octaves, psd_db_mean[mask], 1)[0]) if mask.sum() >= 2 else float("nan")
    return {
        "band_60_500hz": b_low,
        "band_lt500hz": b_low,
        "band_500_2000hz": b_mid,
        "band_2000_7500hz": b_high,
        "band_ge2000hz": b_high,
        "tilt_db_per_octave_125_4000hz": slope,
    }


def binary_eval_metrics(y: np.ndarray, p: np.ndarray, categories: np.ndarray | None = None,
                        prior_src: float = adapt.SOURCE_PRIOR, is_zeroshot: bool = False) -> dict:
    """Compute discrimination, calibration, and (for source-trained models) frozen Stage-1 EM metrics.

    When ``is_zeroshot=True``, Stage-1 EM with ``prior_src=0.5`` is skipped because pretrained AudioSet
    heads reflect the AudioSet class prior (~1%), not a 50/50 balanced binary source prior.
    """
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    true_share = float(y.mean())

    def op(thr: float):
        hat = p >= thr
        pos = y == 1
        neg = y == 0
        return {
            "fpr": float((hat & neg).sum() / max(1, neg.sum())),
            "fnr": float((~hat & pos).sum() / max(1, pos.sum())),
            "f1": float(f1_score(y, hat, zero_division=0)),
            "fa_per_h": float((hat & neg).sum() / max(1, len(y)) * 720.0),
        }

    from metaast import scorer as sc_mod

    res = {
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "true_share": true_share,
        "is_zeroshot": bool(is_zeroshot),
        "ap": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "fnr_at_5fpr": float(metrics.fnr_at_fpr(y, p, 0.05)),
        "raw_ece": sc_mod.ece_equal_mass(y, p, n_bins=15),
        "raw_brier": calibration.brier(y, p),
        "op_05": op(0.5),
    }
    if is_zeroshot:
        res.update({
            "em_ece": None,
            "em_brier": None,
            "em_share_est": None,
            "em_share_abs_err": None,
            "em_thr": None,
            "op_em": None,
            "em_skipped_reason": "zeroshot_audioset_prior_not_05",
        })
        thr_em = None
    else:
        thr_em, pi_em = adapt.em_prior(p, prior_src=prior_src)
        p_em = calibration.shift_prior(p, prior_src, pi_em)
        res.update({
            "em_ece": sc_mod.ece_equal_mass(y, p_em, n_bins=15),
            "em_brier": calibration.brier(y, p_em),
            "em_share_est": float(pi_em),
            "em_share_abs_err": abs(float(pi_em) - true_share),
            "em_thr": float(thr_em),
            "op_em": op(thr_em),
        })

    if categories is not None:
        cats = np.asarray(categories)
        neg_mask = y == 0
        df_c = pd.DataFrame({
            "cat": cats[neg_mask],
            "p": p[neg_mask],
            "fa_05": (p[neg_mask] >= 0.5).astype(float),
            "fa_em": (p[neg_mask] >= thr_em).astype(float) if thr_em is not None else np.nan,
        })
        grouped = df_c.groupby("cat")[["fa_05", "fa_em", "p"]].mean().sort_values("fa_05", ascending=False)
        all_d = {
            str(k): {
                "fpr_05": float(v["fa_05"]),
                "fpr_em": (None if thr_em is None else float(v["fa_em"])),
                "mean_p": float(v["p"]),
            }
            for k, v in grouped.iterrows()
        }
        res["all_distractors"] = all_d
        res["top_distractors"] = dict(list(all_d.items())[:8])
    return res


def negative_only_metrics(p: np.ndarray, categories: np.ndarray) -> dict:
    """False-alarm stress metrics on 0%-aircraft urban noise datasets (e.g., UrbanSound8K)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    cats = np.asarray(categories)
    fpr_05 = float((p >= 0.5).mean())
    fpr_90 = float((p >= 0.9).mean())
    df = pd.DataFrame({"cat": cats, "p": p, "fa_05": (p >= 0.5).astype(float), "fa_90": (p >= 0.9).astype(float)})
    per_class = {
        str(k): {
            "n": int(len(g)),
            "fpr_05": float(g["fa_05"].mean()),
            "fpr_90": float(g["fa_90"].mean()),
            "mean_p": float(g["p"].mean()),
            "fa_per_h_05": float(g["fa_05"].mean() * 720.0),
        }
        for k, g in df.groupby("cat")
    }
    return {
        "n_windows": int(len(p)),
        "mean_p": float(p.mean()),
        "fpr_05": fpr_05,
        "fpr_90": fpr_90,
        "fa_per_h_05": fpr_05 * 720.0,
        "fa_per_h_90": fpr_90 * 720.0,
        "per_class": per_class,
    }


def split_disjoint_bg_for_snr(n_bg: int, n_pos: int, neg_per_pos: int = 4,
                              seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically partition background windows with ZERO replacement and ZERO overlap.

    Returns (pos_clip_idx, pos_noise_bg_idx, neg_bg_idx) such that:
      - pos_noise_bg_idx and neg_bg_idx are strictly disjoint sets of unique background indices,
      - len(neg_bg_idx) == neg_per_pos * len(pos_clip_idx) (exact 1/(1+neg_per_pos) prior, e.g. 20%).
    """
    max_pos = min(int(n_pos), int(n_bg) // (1 + int(neg_per_pos)))
    if max_pos < 1:
        raise ValueError(f"Insufficient background windows ({n_bg}) for disjoint 1:{neg_per_pos} split")
    rng = np.random.default_rng(seed)
    pos_clip_idx = rng.permutation(n_pos)[:max_pos]
    bg_perm = rng.permutation(n_bg)
    pos_noise_idx = bg_perm[:max_pos]
    neg_bg_idx = bg_perm[max_pos:max_pos * (1 + neg_per_pos)]
    return pos_clip_idx, pos_noise_idx, neg_bg_idx


def build_semisynth_stream(bg_windows: list[np.ndarray], ac_events: list[list[np.ndarray]],
                           target_prior: float, n_windows: int = 720, seed: int = 0,
                           additive_snr_db: float | None = 6.0) -> tuple[list[np.ndarray], np.ndarray]:
    """Build a deterministic 1-h (720 x 5-s) semi-synthetic stream with contiguous aircraft flyover events.

    When ``additive_snr_db`` is not None (default +6.0 dB peak event SNR), the continuous off-site traffic
    background bed runs uninterrupted underneath every flyover and each flyover event is scaled uniformly
    by its peak-window RMS and added onto the local traffic windows (eliminating sudden noise-floor drops
    at event boundaries while preserving the natural flyover rise-and-fall envelope).
    """
    rng = np.random.default_rng(seed)
    n_target_pos = int(round(target_prior * n_windows))
    # Draw contiguous events until we reach ~n_target_pos positive windows
    events = []
    tot_pos = 0
    ev_idx = rng.permutation(len(ac_events))
    ptr = 0
    while tot_pos < n_target_pos and len(ac_events) > 0:
        ev = ac_events[int(ev_idx[ptr % len(ev_idx)])]
        ptr += 1
        if tot_pos + len(ev) > n_target_pos + 3 and tot_pos >= int(0.8 * n_target_pos):
            break
        events.append(ev)
        tot_pos += len(ev)

    n_bg_total = max(len(events) + 1, n_windows - tot_pos)
    # Partition n_bg_total background slots across len(events)+1 gaps so events stay separated
    gaps = np.ones(len(events) + 1, dtype=int)
    rem = n_bg_total - len(gaps)
    if rem > 0:
        extra = rng.multinomial(rem, np.ones(len(gaps)) / len(gaps))
        gaps = gaps + extra

    waves, labels = [], []
    bg_ptr = int(rng.integers(0, max(1, len(bg_windows))))
    for ei, g_len in enumerate(gaps):
        for _ in range(int(g_len)):
            waves.append(bg_windows[bg_ptr % len(bg_windows)])
            labels.append(0)
            bg_ptr += 1
        if ei < len(events):
            ev = events[ei]
            if additive_snr_db is None:
                for w in ev:
                    waves.append(w)
                    labels.append(1)
            else:
                # Preserve event envelope: scale entire flyover uniformly by its peak-window RMS,
                # using pooled background RMS, and apply any peak headroom scaling uniformly across the whole event.
                ev_peak_rms = max(float(np.sqrt(np.mean(np.asarray(w, dtype=np.float64) ** 2))) for w in ev) + 1e-12
                bg_slice = [bg_windows[(bg_ptr + k) % len(bg_windows)] for k in range(len(ev))]
                bg_ptr += len(ev)
                bg_rms = float(np.sqrt(np.mean([np.mean(np.asarray(b, dtype=np.float64) ** 2) for b in bg_slice]))) + 1e-12
                scale = (bg_rms * (10.0 ** (float(additive_snr_db) / 20.0))) / ev_peak_rms
                mixed_ev = [np.asarray(b, dtype=np.float64) + np.asarray(w, dtype=np.float64) * scale
                            for w, b in zip(ev, bg_slice)]
                ev_peak = max(float(np.max(np.abs(m))) for m in mixed_ev)
                if ev_peak > 0.99:
                    att = 0.99 / ev_peak
                    mixed_ev = [m * att for m in mixed_ev]
                for m in mixed_ev:
                    waves.append(m.astype(np.float32))
                    labels.append(1)
    return waves[:n_windows], np.asarray(labels[:n_windows], dtype=int)


def score_stream_stages(y: np.ndarray, p: np.ndarray, prior_src: float = adapt.SOURCE_PRIOR) -> dict:
    """Evaluate Raw, Stage-1 EM, and Stage-2 HMM-6 on a continuous 1-h stream."""
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    base = binary_eval_metrics(y, p, prior_src=prior_src)
    post_hmm, pi_hmm = adapt.hmm_posterior(p, prior_src=prior_src, event_windows=6.0)
    hat_hmm = post_hmm >= 0.5
    pos, neg = (y == 1), (y == 0)
    base["hmm6"] = {
        "ap": float(average_precision_score(y, post_hmm)),
        "roc_auc": float(roc_auc_score(y, post_hmm)),
        "ece": calibration.ece(y, post_hmm),
        "fpr": float((hat_hmm & neg).sum() / max(1, neg.sum())),
        "fnr": float((~hat_hmm & pos).sum() / max(1, pos.sum())),
        "f1": float(f1_score(y, hat_hmm, zero_division=0)),
        "fa_per_h": float((hat_hmm & neg).sum() / max(1, len(y)) * 720.0),
        "pi_est": float(pi_hmm),
    }
    return base


# =============================================================================================== Model runners
class ModelBundle:
    """Unified 5-fold scorer returning (5, N) window probabilities for exact 5-s 16 kHz waveforms."""

    def __init__(self, name: str, fn, zs_fn=None):
        self.name = name
        self.fn = fn
        self.zs_fn = zs_fn

    def score_5s(self, waves_16k: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
        probs = self.fn(waves_16k)
        zs = self.zs_fn(waves_16k) if self.zs_fn is not None else None
        return probs, zs


def build_model_bundles(args, dev) -> list[ModelBundle]:
    import torch
    import zeroshot as zs
    from metaast import fields as F
    from metaast.data import AudioStore, fold_split, load_meta
    from metaast.models import MetaAST, build_ast
    from metaast.models.cnn_mfcc import CNNMFCC

    wanted = set(args.models.split(","))
    bundles: list[ModelBundle] = []

    if "cnn_ckpt" in wanted:
        ckpts = parse_fold_checkpoints(args.cnn_glob)
        cnn_models = []
        for _, cp in ckpts:
            m = CNNMFCC()
            m.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
            cnn_models.append(m.to(dev).eval())

        def score_cnn(waves: list[np.ndarray], _models=cnn_models) -> np.ndarray:
            g = int(np.gcd(SR, fx.SAMPLE_RATE))
            feats = []
            for w in waves:
                y22 = resample_poly(w, fx.SAMPLE_RATE // g, SR // g).astype(np.float32)
                m_f = fx.mfcc(y22)
                if m_f.shape[0] < fx.FRAMES_PER_SEGMENT:
                    m_f = np.pad(m_f, ((0, fx.FRAMES_PER_SEGMENT - m_f.shape[0]), (0, 0)))
                feats.append(m_f[:fx.FRAMES_PER_SEGMENT])
            arr = np.stack(feats, axis=0)
            out = np.zeros((len(_models), len(waves)), dtype=np.float32)
            with torch.no_grad():
                for mi, mdl in enumerate(_models):
                    for i in range(0, len(arr), 256):
                        xb = torch.as_tensor(arr[i:i + 256], dtype=torch.float32, device=dev)
                        out[mi, i:i + len(xb)] = torch.sigmoid(mdl(xb)).cpu().numpy()
            return out

        bundles.append(ModelBundle("cnn_ckpt", score_cnn))

    if "cnn_16k_ckpt" in wanted:
        import librosa
        ckpts = parse_fold_checkpoints(args.cnn_16k_glob)
        n_frames_16k = 157
        cnn16_models = []
        for _, cp in ckpts:
            m = CNNMFCC(n_frames=n_frames_16k, n_mfcc=13)
            sd = torch.load(cp, map_location="cpu", weights_only=True)
            # Support checkpoints saved either directly from CNNMFCC or wrapped inside CNN16kWrapper ("net.*")
            if any(k.startswith("net.") for k in sd):
                sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
            m.load_state_dict(sd, strict=True)
            cnn16_models.append(m.to(dev).eval())

        def score_cnn16(waves: list[np.ndarray], _models=cnn16_models, _nf=n_frames_16k) -> np.ndarray:
            feats = []
            for w in waves:
                m_f = librosa.feature.mfcc(y=np.asarray(w, dtype=np.float32), sr=SR, n_mfcc=13, n_fft=2048, hop_length=512).T
                if m_f.shape[0] < _nf:
                    m_f = np.pad(m_f, ((0, _nf - m_f.shape[0]), (0, 0)))
                feats.append(m_f[:_nf].astype(np.float32))
            arr = np.stack(feats, axis=0)
            out = np.zeros((len(_models), len(waves)), dtype=np.float32)
            with torch.no_grad():
                for mi, mdl in enumerate(_models):
                    for i in range(0, len(arr), 256):
                        xb = torch.as_tensor(arr[i:i + 256], dtype=torch.float32, device=dev)
                        out[mi, i:i + len(xb)] = torch.sigmoid(mdl(xb)).cpu().numpy()
            return out

        bundles.append(ModelBundle("cnn_16k_ckpt", score_cnn16))

    if "ast_ckpt" in wanted:
        ckpts = parse_fold_checkpoints(args.ast_glob)
        ast_models = []
        for _, cp in ckpts:
            m = MetaAST(build_ast(pretrained=None, max_length=512))
            sd = torch.load(cp, map_location="cpu", weights_only=True)
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
            m.load_state_dict(sd, strict=True)
            ast_models.append(m.to(dev).eval())

        def score_ast(waves: list[np.ndarray], _models=ast_models) -> np.ndarray:
            return e3k._score_windows_ast(_models, waves, dev, bs=args.bs)

        bundles.append(ModelBundle("ast_ckpt", score_ast))

    probe_modes = [m for m in ("probe_ast", "probe_efficientat", "probe_passt") if m in wanted]
    if probe_modes:
        v1_meta = load_meta(args.v1_meta)
        audio_store = AudioStore(args.v1_wav_dir)
        for pm in probe_modes:
            if pm == "probe_ast":
                scorer = zs.Scorer(zs.DEFAULT_CKPT, dev, frames=512)
            elif pm == "probe_passt":
                scorer = zs.build_passt(dev)
            else:
                scorer = zs.build_efficientat(args.efficientat_repo, dev)
            print(f"[{pm}] Fitting 5 v1.1.2 fold probes...", flush=True)
            win_v1, X_v1 = zs.score_clips(v1_meta, audio_store, scorer, args.bs)
            probes = []
            for test_fold in range(1, 6):
                tr_df, va_df, _ = fold_split(v1_meta, test_fold)
                tr_m = win_v1["filename"].isin(set(tr_df[F.FILENAME].astype(str))).to_numpy()
                va_m = win_v1["filename"].isin(set(va_df[F.FILENAME].astype(str))).to_numpy()
                _, _, clf = zs.fit_probe(
                    X_v1[tr_m], win_v1.loc[tr_m, "label"].to_numpy(),
                    X_v1[va_m], win_v1.loc[va_m, "label"].to_numpy(),
                    win_v1.loc[va_m, "filename"],
                )
                probes.append(clf)

            def make_scorer(sc_obj, pr_list, bs_val):
                def _run(waves: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
                    probs = np.zeros((len(pr_list), len(waves)), dtype=np.float32)
                    zs_out = np.zeros(len(waves), dtype=np.float32)
                    for i in range(0, len(waves), bs_val):
                        bw = waves[i:i + bs_val]
                        sc, emb = sc_obj(bw)
                        zs_out[i:i + len(bw)] = sc["zs_max"]
                        for fi, clf in enumerate(pr_list):
                            probs[fi, i:i + len(bw)] = clf.predict_proba(emb)[:, 1].astype(np.float32)
                    return probs, zs_out

                cache = {}

                def fn(waves):
                    key = id(waves)
                    if key not in cache:
                        cache.clear()
                        cache[key] = _run(waves)
                    return cache[key][0]

                def zs_fn(waves):
                    key = id(waves)
                    if key not in cache:
                        cache.clear()
                        cache[key] = _run(waves)
                    return cache[key][1]

                return fn, zs_fn

            fn, zs_fn = make_scorer(scorer, probes, args.bs)
            bundles.append(ModelBundle(pm, fn, zs_fn))

    return bundles


# =============================================================================================== Subcommand 1: PSD
def cmd_psd(args) -> int:
    meta3k = e3k.load_postv1_meta(args.meta3k)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = {
        ("1", 0): [], ("1", 1): [],
        ("2", 0): [], ("2", 1): [],
    }
    clip_stats_by_group = {k: [] for k in groups}
    freqs = None
    for k, (_, row, arr) in enumerate(e3k.iter_tar_wavs(args.tar_dir, meta3k)):
        key = (str(row["mic"]), int(row["label"]))
        if key not in groups:
            continue
        f, pdb, cstat = welch_psd_audible(arr, sr=SR, nperseg=1024)
        if freqs is None:
            freqs = f
        groups[key].append(pdb.astype(np.float32))
        clip_stats_by_group[key].append(cstat)
        if (k + 1) % 1500 == 0:
            print(f"  PSD processed {k + 1}/{len(meta3k)} clips", flush=True)

    csv_dict = {"freq_hz": freqs}
    summary = {"normalization": "dc_removed_audible_band_60_7500hz"}
    aud = (freqs >= 60.0) & (freqs <= 7500.0)
    for (mic, lab), arrs in groups.items():
        tag = f"mic{mic}_{'ac' if lab == 1 else 'bg'}"
        mat = np.stack(arrs, axis=0)
        # Log-domain (geometric) mean + IQR, AND linear-power mean (exact audible sum == 1.0, zero Jensen offset)
        mean_db = mat.mean(axis=0)
        q25_db = np.percentile(mat, 25, axis=0)
        q75_db = np.percentile(mat, 75, axis=0)
        mean_lin = np.mean(10.0 ** (mat.astype(np.float64) / 10.0), axis=0)
        mean_lin_db = (10.0 * np.log10(np.maximum(mean_lin, 1e-15))).astype(np.float32)
        csv_dict[f"{tag}_mean_db"] = mean_db
        csv_dict[f"{tag}_mean_lin_db"] = mean_lin_db
        csv_dict[f"{tag}_q25_db"] = q25_db
        csv_dict[f"{tag}_q75_db"] = q75_db
        cstats = clip_stats_by_group[(mic, lab)]
        st_shape_log = spectral_shape_stats(freqs, mean_db)
        st_shape_lin = spectral_shape_stats(freqs, mean_lin_db)
        # Mean of per-clip linear audible band shares (strictly sums to 1.0, matches mean_lin[aud].sum() == 1.0)
        st = {
            "n_clips": int(len(arrs)),
            "audible_lin_power_sum": float(np.sum(mean_lin[aud])),
            "band_60_500hz": float(np.mean([c["band_60_500hz"] for c in cstats])),
            "band_500_2000hz": float(np.mean([c["band_500_2000hz"] for c in cstats])),
            "band_2000_7500hz": float(np.mean([c["band_2000_7500hz"] for c in cstats])),
            "sub60_ac_share": float(np.mean([c["sub60_ac_share"] for c in cstats])),
            "dc_offset_abs_mean": float(np.mean([c["dc_offset_abs"] for c in cstats])),
            "tilt_db_per_octave_125_4000hz": st_shape_log["tilt_db_per_octave_125_4000hz"],
            "tilt_lin_db_per_octave_125_4000hz": st_shape_lin["tilt_db_per_octave_125_4000hz"],
        }
        summary[tag] = st

    # Difference spectra (mic2 - mic1) in dB: both linear-power mean (exact audible energy conservation) and log-mean
    for kind in ("bg", "ac"):
        diff_lin = csv_dict[f"mic2_{kind}_mean_lin_db"] - csv_dict[f"mic1_{kind}_mean_lin_db"]
        diff_log = csv_dict[f"mic2_{kind}_mean_db"] - csv_dict[f"mic1_{kind}_mean_db"]
        csv_dict[f"diff_mic2_minus_mic1_{kind}_lin_db"] = diff_lin
        csv_dict[f"diff_mic2_minus_mic1_{kind}_db"] = diff_log
        summary[f"delta_mic2_minus_mic1_{kind}"] = {
            "lin_mean_db_sub60hz": float(diff_lin[(freqs > 0.0) & (freqs < 60.0)].mean()),
            "lin_mean_db_60_500hz": float(diff_lin[(freqs >= 60.0) & (freqs < 500.0)].mean()),
            "lin_mean_db_500_2000hz": float(diff_lin[(freqs >= 500.0) & (freqs < 2000.0)].mean()),
            "lin_mean_db_2000_7500hz": float(diff_lin[(freqs >= 2000.0) & (freqs <= 7500.0)].mean()),
            "log_mean_db_sub60hz": float(diff_log[(freqs > 0.0) & (freqs < 60.0)].mean()),
            "log_mean_db_60_500hz": float(diff_log[(freqs >= 60.0) & (freqs < 500.0)].mean()),
            "log_mean_db_500_2000hz": float(diff_log[(freqs >= 500.0) & (freqs < 2000.0)].mean()),
            "log_mean_db_2000_7500hz": float(diff_log[(freqs >= 2000.0) & (freqs <= 7500.0)].mean()),
            "max_abs_diff_audible_lin_db": float(np.max(np.abs(diff_lin[aud]))),
        }

    pd.DataFrame(csv_dict).to_csv(out / "psd_mic1_vs_mic2.csv", index=False)
    (out / "psd_summary.json").write_text(json.dumps(summary, indent=2))
    md = [
        "## Physical Acoustic PSD Analysis: AeroSonicDB 3K mic 1 vs. embedded PDM mic 2 (DC-removed, 60–7500 Hz normalized)",
        "",
        "| Group | Clips | 60–500 Hz (%) | 500–2000 Hz (%) | 2000–7500 Hz (%) | Sub-60 Hz AC (%) | Tilt log/lin (dB/oct) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ("mic1_bg", "mic2_bg", "mic1_ac", "mic2_ac"):
        s = summary[tag]
        md.append(f"| {tag} | {s['n_clips']} | {100*s['band_60_500hz']:.1f} | {100*s['band_500_2000hz']:.1f} | "
                  f"{100*s['band_2000_7500hz']:.1f} | {100*s['sub60_ac_share']:.1f} | "
                  f"{s['tilt_db_per_octave_125_4000hz']:+.2f} / {s['tilt_lin_db_per_octave_125_4000hz']:+.2f} |")
    md.extend(["", "### Mean spectral difference (mic 2 minus mic 1, dB, linear-power mean / log-mean)", ""])
    for kind in ("bg", "ac"):
        d = summary[f"delta_mic2_minus_mic1_{kind}"]
        md.append(f"- **{kind} (lin)**: sub-60 Hz `{d['lin_mean_db_sub60hz']:+.2f} dB`, 60–500 Hz `{d['lin_mean_db_60_500hz']:+.2f} dB`, "
                  f"500–2000 Hz `{d['lin_mean_db_500_2000hz']:+.2f} dB`, 2000–7500 Hz `{d['lin_mean_db_2000_7500hz']:+.2f} dB`")
        md.append(f"- **{kind} (log)**: sub-60 Hz `{d['log_mean_db_sub60hz']:+.2f} dB`, 60–500 Hz `{d['log_mean_db_60_500hz']:+.2f} dB`, "
                  f"500–2000 Hz `{d['log_mean_db_500_2000hz']:+.2f} dB`, 2000–7500 Hz `{d['log_mean_db_2000_7500hz']:+.2f} dB`")
    (out / "psd_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return 0


# =============================================================================================== Subcommand 2: External
def ensure_esc50(esc_dir: Path, allow_download: bool = False) -> tuple[pd.DataFrame, Path]:
    """Load local ESC-50 metadata/audio, failing fast offline unless ``allow_download=True``."""
    csvs = list(esc_dir.rglob("esc50.csv")) if esc_dir.exists() else []
    if not csvs:
        if not allow_download:
            raise FileNotFoundError(
                f"ESC-50 not found under {esc_dir}. Implicit downloads are disabled; "
                "stage ESC-50 locally or pass --allow_download explicitly."
            )
        esc_dir.mkdir(parents=True, exist_ok=True)
        zpath = esc_dir / "esc50.zip"
        url = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
        print(f"[esc50] Downloading {url} ...", flush=True)
        urllib.request.urlretrieve(url, zpath)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(esc_dir)
        zpath.unlink(missing_ok=True)
        csvs = list(esc_dir.rglob("esc50.csv"))
    if not csvs:
        raise FileNotFoundError(f"esc50.csv still missing under {esc_dir}")
    meta_csv = csvs[0]
    audio_dirs = [p for p in esc_dir.rglob("audio") if p.is_dir() and any(p.glob("*.wav"))]
    if not audio_dirs:
        raise FileNotFoundError(f"ESC-50 audio/ directory with *.wav missing under {esc_dir}")
    return pd.read_csv(meta_csv), audio_dirs[0]


def load_wav_16k(path: Path) -> np.ndarray:
    import soundfile as sf
    arr, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != SR:
        g = int(np.gcd(sr, SR))
        arr = resample_poly(arr, SR // g, sr // g).astype(np.float32)
    return arr.astype(np.float32)


def _agg_fold_dicts(fold_dicts: list[dict]) -> dict:
    out = {"n_folds": len(fold_dicts), "n": fold_dicts[0]["n"], "n_pos": fold_dicts[0]["n_pos"],
           "true_share": fold_dicts[0]["true_share"]}
    for k in ("ap", "roc_auc", "fnr_at_5fpr", "raw_ece", "em_ece", "raw_brier", "em_brier",
              "em_share_est", "em_share_abs_err"):
        vals = [d[k] for d in fold_dicts if d.get(k) is not None]
        if vals:
            arr = np.array(vals, dtype=float)
            out[k] = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=0))}
        else:
            out[k] = None
    for opk in ("op_05", "op_em"):
        if all(d.get(opk) is None for d in fold_dicts):
            out[opk] = None
            continue
        out[opk] = {}
        for mk in ("fpr", "fnr", "f1", "fa_per_h"):
            arr = np.array([d[opk][mk] for d in fold_dicts if d.get(opk) is not None], dtype=float)
            out[opk][mk] = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=0))}
    # Average over ALL negative categories across folds before taking top-6 (prevents zero-imputation bias)
    src_key = "all_distractors" if "all_distractors" in fold_dicts[0] else "top_distractors"
    if src_key in fold_dicts[0]:
        all_cats = sorted({c for d in fold_dicts for c in d[src_key]})
        d_agg = {}
        for c in all_cats:
            f05_vals = [d[src_key][c]["fpr_05"] for d in fold_dicts if c in d[src_key]]
            fem_vals = [d[src_key][c]["fpr_em"] for d in fold_dicts if c in d[src_key] and d[src_key][c]["fpr_em"] is not None]
            d_agg[c] = {
                "fpr_05": float(np.mean(f05_vals)),
                "fpr_em": (float(np.mean(fem_vals)) if fem_vals else None),
            }
        out["top_distractors"] = dict(sorted(d_agg.items(), key=lambda kv: -kv[1]["fpr_05"])[:6])
    return out


def cmd_external(args) -> int:
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bundles = build_model_bundles(args, dev)

    # 1. ESC-50
    esc_df, esc_audio = ensure_esc50(Path(args.esc50_dir), allow_download=bool(getattr(args, "allow_download", False)))
    print(f"[esc50] Loading {len(esc_df)} 5-s clips from {esc_audio}...", flush=True)
    esc_waves = [pad_or_crop_5s(load_wav_16k(esc_audio / fn)) for fn in esc_df["filename"]]
    esc_cats = esc_df["category"].astype(str).to_numpy()
    y_air = (esc_cats == "airplane").astype(int)
    y_air_heli = np.isin(esc_cats, ["airplane", "helicopter"]).astype(int)

    esc_results = {}
    for b in bundles:
        print(f"[esc50] Scoring {b.name}...", flush=True)
        probs, zs_p = b.score_5s(esc_waves)
        esc_results[b.name] = {
            "airplane_2pct": _agg_fold_dicts([binary_eval_metrics(y_air, probs[fi], esc_cats) for fi in range(len(probs))]),
            "airplane_heli_4pct": _agg_fold_dicts([binary_eval_metrics(y_air_heli, probs[fi], esc_cats) for fi in range(len(probs))]),
        }
        if zs_p is not None:
            zs_air = binary_eval_metrics(y_air, zs_p, esc_cats, is_zeroshot=True)
            zs_ah = binary_eval_metrics(y_air_heli, zs_p, esc_cats, is_zeroshot=True)
            zs_air.pop("all_distractors", None)
            zs_ah.pop("all_distractors", None)
            esc_results[f"{b.name}_zeroshot"] = {
                "airplane_2pct": zs_air,
                "airplane_heli_4pct": zs_ah,
            }
    (out / "esc50_summary.json").write_text(json.dumps(esc_results, indent=2))

    md = [
        "## Cross-Continent Zero-Retraining Generalization — ESC-50 (2,000 Global Freesound 5-s Clips)",
        "",
        "### Strict `airplane` (40 positives = 2.0% prior)",
        "| Model | AP % | ROC-AUC % | FNR@5%FPR % | Raw ECE % | EM ECE % | EM share % (|err| pp) | F1@0.5 / EM % | FPR@0.5 / EM % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, res in esc_results.items():
        if name.endswith("_zeroshot"):
            r = res["airplane_2pct"]
            md.append(f"| {name} | {100*r['ap']:.2f} | {100*r['roc_auc']:.2f} | {100*r['fnr_at_5fpr']:.1f} | "
                      f"{100*r['raw_ece']:.2f} | -- | -- | "
                      f"{100*r['op_05']['f1']:.1f} / -- | {100*r['op_05']['fpr']:.1f} / -- |")
        else:
            r = res["airplane_2pct"]
            md.append(f"| {name} | {100*r['ap']['mean']:.2f} ± {100*r['ap']['sd']:.2f} | "
                      f"{100*r['roc_auc']['mean']:.2f} | {100*r['fnr_at_5fpr']['mean']:.1f} | "
                      f"{100*r['raw_ece']['mean']:.2f} | {100*r['em_ece']['mean']:.2f} | "
                      f"{100*r['em_share_est']['mean']:.1f} ({100*r['em_share_abs_err']['mean']:.1f}) | "
                      f"{100*r['op_05']['f1']['mean']:.1f} / {100*r['op_em']['f1']['mean']:.1f} | "
                      f"{100*r['op_05']['fpr']['mean']:.1f} / {100*r['op_em']['fpr']['mean']:.1f} |")
    md.extend(["", "### `airplane + helicopter` (80 positives = 4.0% prior)",
               "| Model | AP % | ROC-AUC % | Raw ECE % | EM ECE % | EM share % (|err| pp) | F1@0.5 / EM % | FPR@0.5 / EM % |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name, res in esc_results.items():
        if name.endswith("_zeroshot"):
            continue
        r = res["airplane_heli_4pct"]
        md.append(f"| {name} | {100*r['ap']['mean']:.2f} ± {100*r['ap']['sd']:.2f} | {100*r['roc_auc']['mean']:.2f} | "
                  f"{100*r['raw_ece']['mean']:.2f} | {100*r['em_ece']['mean']:.2f} | "
                  f"{100*r['em_share_est']['mean']:.1f} ({100*r['em_share_abs_err']['mean']:.1f}) | "
                  f"{100*r['op_05']['f1']['mean']:.1f} / {100*r['op_em']['f1']['mean']:.1f} | "
                  f"{100*r['op_05']['fpr']['mean']:.1f} / {100*r['op_em']['fpr']['mean']:.1f} |")
    (out / "esc50_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)

    # 2. UrbanSound8K (optional NYC false-alarm stress test)
    if args.us8k_dir and Path(args.us8k_dir).exists():
        us_root = Path(args.us8k_dir)
        csvs = list(us_root.rglob("UrbanSound8K.csv"))
        if csvs:
            us_df = pd.read_csv(csvs[0])
            wav_map = {p.name: p for p in us_root.rglob("*.wav")}
            us_waves, us_cats = [], []
            n_missing, n_unreadable = 0, 0
            for _, row in us_df.iterrows():
                wp = wav_map.get(str(row["slice_file_name"]))
                if wp is None:
                    n_missing += 1
                    continue
                try:
                    us_waves.append(pad_or_crop_5s(load_wav_16k(wp)))
                    us_cats.append(str(row["class"]))
                except Exception:
                    n_unreadable += 1
                    continue
            us_cats_arr = np.asarray(us_cats)
            print(f"[us8k] Loaded {len(us_waves)} NYC clips across {len(set(us_cats))} classes "
                  f"(missing={n_missing}, unreadable={n_unreadable}).", flush=True)
            if not us_waves:
                raise RuntimeError(f"UrbanSound8K CSV found at {csvs[0]} but 0 WAV files were loaded!")
            us_res = {}
            for b in bundles:
                print(f"[us8k] Scoring {b.name}...", flush=True)
                probs, _ = b.score_5s(us_waves)
                fold_m = [negative_only_metrics(probs[fi], us_cats_arr) for fi in range(len(probs))]
                agg = {
                    "n_windows": fold_m[0]["n_windows"],
                    "n_missing": int(n_missing),
                    "n_unreadable": int(n_unreadable),
                    "mean_p": float(np.mean([m["mean_p"] for m in fold_m])),
                    "fpr_05_mean": float(np.mean([m["fpr_05"] for m in fold_m])),
                    "fpr_05_sd": float(np.std([m["fpr_05"] for m in fold_m], ddof=0)),
                    "fpr_90_mean": float(np.mean([m["fpr_90"] for m in fold_m])),
                    "fa_per_h_05_mean": float(np.mean([m["fa_per_h_05"] for m in fold_m])),
                    "fa_per_h_90_mean": float(np.mean([m["fa_per_h_90"] for m in fold_m])),
                    "per_class_fpr_05": {
                        c: float(np.mean([m["per_class"][c]["fpr_05"] for m in fold_m]))
                        for c in sorted(fold_m[0]["per_class"])
                    },
                }
                us_res[b.name] = agg
            (out / "us8k_summary.json").write_text(json.dumps(us_res, indent=2))
            umd = [
                "## NYC UrbanSound8K Zero-Aircraft False-Alarm Stress Test",
                "",
                "| Model | Clips | Mean p | FPR@0.5 (%) | FA/h@0.5 | FPR@0.9 (%) | Top confuser class (FPR@0.5 %) |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
            for name, r in us_res.items():
                top_c, top_v = max(r["per_class_fpr_05"].items(), key=lambda kv: kv[1])
                umd.append(f"| {name} | {r['n_windows']} | {r['mean_p']:.3f} | {100*r['fpr_05_mean']:.2f} ± {100*r['fpr_05_sd']:.2f} | "
                           f"{r['fa_per_h_05_mean']:.1f} | {100*r['fpr_90_mean']:.2f} | {top_c} ({100*top_v:.1f}%) |")
            (out / "us8k_summary.md").write_text("\n".join(umd) + "\n")
            print("\n".join(umd), flush=True)
    return 0


# =============================================================================================== Subcommand 3: SNR + Semi-Synthetic Continuous
def cmd_snr_stream(args) -> int:
    import torch
    from metaast import fields as F
    from metaast.data import AudioStore, is_heldout, load_meta

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bundles = build_model_bundles(args, dev)

    # Load v1 off-site traffic background (first 30 min of 5_AUDIO.wav, label == "0")
    offsite_bg = []
    for fname, seg_idx, lab, w in envset.iter_env_segments(args.v1_data_dir, sr=SR):
        if fname == "5_AUDIO.wav" and seg_idx < 360 and lab == "0":
            offsite_bg.append(w.astype(np.float32))
    print(f"[snr_stream] Off-site traffic background windows (5_AUDIO first 30 min): {len(offsite_bg)}", flush=True)
    assert len(offsite_bg) > 0, "No off-site background windows found in 5_AUDIO.wav first 30 min"

    # Load v1 held-out aircraft clips (99 clips) -> peak-energy 5-s crop
    v1_df = load_meta(args.v1_meta)
    held_ac = v1_df[is_heldout(v1_df) & (v1_df["y"] == 1)]
    store = AudioStore(args.v1_wav_dir)
    ac_crops = [pad_or_crop_5s(store.load(fn), peak_center=True) for fn in held_ac[F.FILENAME].astype(str)]
    print(f"[snr_stream] Held-out v1 aircraft crops: {len(ac_crops)}", flush=True)

    # Part A: Controlled RMS SNR curve (+10, +5, 0, -5, -10 dB) at exact 20% prior with strictly DISJOINT background windows
    snr_levels = [10, 5, 0, -5, -10]
    pos_clip_idx, pos_noise_idx, neg_idx = split_disjoint_bg_for_snr(
        n_bg=len(offsite_bg), n_pos=len(ac_crops), neg_per_pos=4, seed=42,
    )
    assert set(pos_noise_idx.tolist()).isdisjoint(set(neg_idx.tolist())), "SNR bg split must be strictly disjoint"
    assert len(set(pos_noise_idx.tolist())) == len(pos_noise_idx), "Duplicate positive-noise bg window"
    assert len(set(neg_idx.tolist())) == len(neg_idx), "Duplicate negative bg window"
    sel_ac_crops = [ac_crops[int(i)] for i in pos_clip_idx]
    neg_waves = [offsite_bg[int(i)] for i in neg_idx]
    print(f"[snr_stream] Disjoint Part-A split: {len(sel_ac_crops)} pos + {len(neg_waves)} neg "
          f"(prior={len(sel_ac_crops)/(len(sel_ac_crops)+len(neg_waves)):.3f}, 0 bg overlap out of {len(offsite_bg)})", flush=True)

    snr_waves_by_db = {}
    y_snr = np.concatenate([np.ones(len(sel_ac_crops), dtype=int), np.zeros(len(neg_waves), dtype=int)])
    for db in snr_levels:
        mixed = [mix_at_snr(sel_ac_crops[i], offsite_bg[int(pos_noise_idx[i])], float(db)) for i in range(len(sel_ac_crops))]
        snr_waves_by_db[db] = mixed + neg_waves

    snr_results = {
        "_meta": {
            "n_bg_available": int(len(offsite_bg)),
            "n_pos_used": int(len(sel_ac_crops)),
            "n_neg_used": int(len(neg_waves)),
            "disjoint_verified": True,
        }
    }
    for b in bundles:
        snr_results[b.name] = {}
        for db in snr_levels:
            probs, _ = b.score_5s(snr_waves_by_db[db])
            snr_results[b.name][str(db)] = _agg_fold_dicts([binary_eval_metrics(y_snr, probs[fi]) for fi in range(len(probs))])
    (out / "snr_curve.json").write_text(json.dumps(snr_results, indent=2))

    smd = [
        f"## Controlled Low-SNR Mixing Curve (Disjoint Held-out Aircraft + Off-Site Traffic, n={len(y_snr)}, 20% Prior)",
        "",
        "| Model | SNR (dB) | AP % | ROC-AUC % | FNR@5%FPR % | Raw ECE % | EM ECE % | EM |err| pp | F1@EM % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, by_db in snr_results.items():
        if name == "_meta":
            continue
        for db in snr_levels:
            r = by_db[str(db)]
            smd.append(f"| {name} | {db:+d} | {100*r['ap']['mean']:.2f} | {100*r['roc_auc']['mean']:.2f} | "
                       f"{100*r['fnr_at_5fpr']['mean']:.1f} | {100*r['raw_ece']['mean']:.2f} | "
                       f"{100*r['em_ece']['mean']:.2f} | {100*r['em_share_abs_err']['mean']:.1f} | "
                       f"{100*r['op_em']['f1']['mean']:.1f} |")
    (out / "snr_curve.md").write_text("\n".join(smd) + "\n")
    print("\n".join(smd), flush=True)

    # Part B: Semi-synthetic 1-h continuous multi-site soundscapes (additive +6 dB peak SNR overlay on uninterrupted 5_AUDIO bed)
    meta3k = e3k.load_postv1_meta(args.meta3k)
    sub_meta = meta3k[(meta3k["label"] == 1) & ((meta3k["mic"] == "2") | (meta3k["location"].isin(["3", "4", "5"])))].reset_index(drop=True)
    ac_events = []
    for _, _, arr in e3k.iter_tar_wavs(args.tar_dir, sub_meta):
        st = non_overlapping_starts(len(arr), seg_len=SEG_SAMPLES)  # strictly non-overlapping complete 5-s blocks
        if 2 <= len(st) <= 12:
            ac_events.append([arr[s:s + SEG_SAMPLES] for s in st])
    print(f"[snr_stream] Unseen 3K (mic2/loc3-5) flyover events for additive semi-synthetic streams: {len(ac_events)}", flush=True)
    assert len(ac_events) > 0, "No unseen 3K (mic2/loc3-5) flyover events found for semi-synthetic streams"

    # Build 6 deterministic 1-h streams (3 at 10% prior, 3 at 20% prior) with continuous traffic bed (+6 dB peak flyover)
    stream_specs = [("prior10_s0", 0.10, 100), ("prior10_s1", 0.10, 101), ("prior10_s2", 0.10, 102),
                    ("prior20_s0", 0.20, 200), ("prior20_s1", 0.20, 201), ("prior20_s2", 0.20, 202)]
    streams = {sname: build_semisynth_stream(offsite_bg, ac_events, pr, n_windows=720, seed=sd, additive_snr_db=6.0)
               for sname, pr, sd in stream_specs}

    stream_res = {"_meta": {"stream_mix_mode": "additive_peak_6db_uninterrupted_bg", "n_events_pool": len(ac_events)}}
    for b in bundles:
        per_prior = {"prior10": [], "prior20": []}
        for sname, (swaves, sy) in streams.items():
            pkey = sname.split("_")[0]
            probs, _ = b.score_5s(swaves)
            for fi in range(len(probs)):
                per_prior[pkey].append(score_stream_stages(sy, probs[fi]))
        agg_s = {}
        for pkey, items in per_prior.items():
            agg_s[pkey] = {
                "n_evals": len(items),
                "raw_ap": float(np.mean([x["ap"] for x in items])),
                "hmm6_ap": float(np.mean([x["hmm6"]["ap"] for x in items])),
                "raw_ece": float(np.mean([x["raw_ece"] for x in items])),
                "em_share_err": float(np.mean([x["em_share_abs_err"] for x in items])),
                "fa_h_05": float(np.mean([x["op_05"]["fa_per_h"] for x in items])),
                "fa_h_em": float(np.mean([x["op_em"]["fa_per_h"] for x in items])),
                "fa_h_hmm6": float(np.mean([x["hmm6"]["fa_per_h"] for x in items])),
                "f1_05": float(np.mean([x["op_05"]["f1"] for x in items])),
                "f1_em": float(np.mean([x["op_em"]["f1"] for x in items])),
                "f1_hmm6": float(np.mean([x["hmm6"]["f1"] for x in items])),
            }
        stream_res[b.name] = agg_s
    (out / "semisynth_streams.json").write_text(json.dumps(stream_res, indent=2))

    stmd = [
        "## Semi-Synthetic Continuous 1-h Streams (Unseen 3K PDM mic 2 / loc 3–5 Flyovers Overlaid +6 dB Peak on Uninterrupted Traffic)",
        "",
        "| Model | Prior | Raw AP % | HMM-6 AP % | Raw ECE % | EM |err| pp | FA/h (0.5 → EM → HMM) | F1 (0.5 / EM / HMM) % |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for name, by_p in stream_res.items():
        if name == "_meta":
            continue
        for pkey in ("prior10", "prior20"):
            r = by_p[pkey]
            stmd.append(f"| {name} | {pkey} | {100*r['raw_ap']:.2f} | {100*r['hmm6_ap']:.2f} | {100*r['raw_ece']:.2f} | "
                        f"{100*r['em_share_err']:.1f} | {r['fa_h_05']:.1f} → {r['fa_h_em']:.1f} → {r['fa_h_hmm6']:.1f} | "
                        f"{100*r['f1_05']:.1f} / {100*r['f1_em']:.1f} / {100*r['f1_hmm6']:.1f} |")
    (out / "semisynth_streams.md").write_text("\n".join(stmd) + "\n")
    print("\n".join(stmd), flush=True)
    return 0


# =============================================================================================== Subcommand 4: Edge Benchmark
def cmd_bench(args) -> int:
    import torch
    import zeroshot as zs
    from metaast.fbank import logmel
    from metaast.models import MetaAST, build_ast
    from metaast.models.cnn_mfcc import CNNMFCC

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    waves = [rng.normal(0, 0.05, SEG_SAMPLES).astype(np.float32) for _ in range(args.n_runs + 10)]

    def time_fn(fn, use_cuda: bool):
        for w in waves[:10]:
            fn(w)
        if use_cuda:
            torch.cuda.synchronize()
        ts = []
        for w in waves[10:]:
            t0 = time.perf_counter()
            fn(w)
            if use_cuda:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(ts)
        return {"median_ms": float(np.median(arr)), "p95_ms": float(np.percentile(arr, 95)),
                "rtf": float(np.median(arr) / 5000.0)}

    results = {}
    has_cuda = torch.cuda.is_available()

    # 1. CNN-MFCC
    cnn_cpu = CNNMFCC().eval()
    g = int(np.gcd(SR, fx.SAMPLE_RATE))

    def cnn_step(model, dev):
        def _f(w):
            y22 = resample_poly(w, fx.SAMPLE_RATE // g, SR // g).astype(np.float32)
            m = fx.mfcc(y22)
            if m.shape[0] < fx.FRAMES_PER_SEGMENT:
                m = np.pad(m, ((0, fx.FRAMES_PER_SEGMENT - m.shape[0]), (0, 0)))
            m = m[:fx.FRAMES_PER_SEGMENT]
            with torch.no_grad():
                _ = model(torch.as_tensor(m[None], dtype=torch.float32, device=dev))
        return _f

    torch.set_num_threads(1)
    n_params_cnn = sum(p.numel() for p in cnn_cpu.parameters())
    results["cnn_mfcc"] = {
        "params": int(n_params_cnn), "fp32_mb": float(n_params_cnn * 4 / 1e6),
        "cpu_1t": time_fn(cnn_step(cnn_cpu, torch.device("cpu")), False),
    }
    if has_cuda:
        cnn_gpu = CNNMFCC().cuda().eval()
        results["cnn_mfcc"]["gpu_fp32"] = time_fn(cnn_step(cnn_gpu, torch.device("cuda")), True)

    # 2. AST (512 frames)
    ast_cpu = MetaAST(build_ast(pretrained=None, max_length=512)).eval()
    n_params_ast = sum(p.numel() for p in ast_cpu.parameters())

    def ast_step(model, dev, fp16: bool = False):
        def _f(w):
            xb = logmel(w).unsqueeze(0).to(dev)
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.float16, enabled=(fp16 and dev.type == "cuda")):
                    _ = model(xb)
        return _f

    torch.set_num_threads(1)
    results["ast_512"] = {
        "params": int(n_params_ast), "fp32_mb": float(n_params_ast * 4 / 1e6),
        "cpu_1t": time_fn(ast_step(ast_cpu, torch.device("cpu")), False),
    }
    if has_cuda:
        ast_gpu = MetaAST(build_ast(pretrained=None, max_length=512)).cuda().eval()
        results["ast_512"]["gpu_fp32"] = time_fn(ast_step(ast_gpu, torch.device("cuda"), False), True)
        results["ast_512"]["gpu_fp16"] = time_fn(ast_step(ast_gpu, torch.device("cuda"), True), True)
        # Check FP16 vs FP32 probability delta
        with torch.no_grad():
            xb = torch.stack([logmel(w) for w in waves[:16]]).cuda()
            p32 = torch.sigmoid(ast_gpu(xb)["logit"].float()).cpu().numpy()
            with torch.autocast("cuda", dtype=torch.float16):
                p16 = torch.sigmoid(ast_gpu(xb)["logit"].float()).cpu().numpy()
        results["ast_512"]["fp16_max_prob_diff"] = float(np.max(np.abs(p32 - p16)))

    # 3. EfficientAT mn10_as (5M)
    try:
        eff_cpu = zs.build_efficientat(args.efficientat_repo, torch.device("cpu"))
        # count params inside closure
        eff_mod = [c.cell_contents for c in eff_cpu.net.__closure__ if isinstance(c.cell_contents, torch.nn.Module)]
        n_params_eff = sum(p.numel() for m in eff_mod for p in m.parameters())
        torch.set_num_threads(1)
        results["efficientat_mn10"] = {
            "params": int(n_params_eff), "fp32_mb": float(n_params_eff * 4 / 1e6),
            "cpu_1t": time_fn(lambda w: eff_cpu([w]), False),
        }
        if has_cuda:
            eff_gpu = zs.build_efficientat(args.efficientat_repo, torch.device("cuda"))
            results["efficientat_mn10"]["gpu_fp32"] = time_fn(lambda w: eff_gpu([w]), True)
    except Exception as ex:
        results["efficientat_mn10"] = {"error": str(ex)}

    # 4. PaSST
    try:
        passt_cpu = zs.build_passt(torch.device("cpu"))
        p_mod = [c.cell_contents for c in passt_cpu.net.__closure__ if isinstance(c.cell_contents, torch.nn.Module)]
        n_params_p = sum(p.numel() for m in p_mod for p in m.parameters())
        torch.set_num_threads(1)
        results["passt"] = {
            "params": int(n_params_p), "fp32_mb": float(n_params_p * 4 / 1e6),
            "cpu_1t": time_fn(lambda w: passt_cpu([w]), False),
        }
        if has_cuda:
            passt_gpu = zs.build_passt(torch.device("cuda"))
            results["passt"]["gpu_fp32"] = time_fn(lambda w: passt_gpu([w]), True)
    except Exception as ex:
        results["passt"] = {"error": str(ex)}

    (out / "edge_bench.json").write_text(json.dumps(results, indent=2))
    md = [
        "## Edge Deployment Engineering Benchmark (5-s Audio Window)",
        "",
        "| Model | Params | FP32 Size (MB) | CPU 1-Thread (ms) | CPU RTF | GPU (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        if "error" in r:
            md.append(f"| {name} | error: {r['error']} | | | | |")
            continue
        gpu_ms = f"{r['gpu_fp32']['median_ms']:.1f}" if "gpu_fp32" in r else "--"
        md.append(f"| {name} | {r['params']:,} | {r['fp32_mb']:.1f} | {r['cpu_1t']['median_ms']:.1f} | "
                  f"{r['cpu_1t']['rtf']:.4f} | {gpu_ms} |")
    (out / "edge_bench.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return 0


def cmd_cnn_sr_check(args) -> int:
    """Q8 sanity control: native 22.05 kHz vs 22.05->16->22.05 kHz round-trip for CNN-MFCC on v1 env audio."""
    import torch
    from metaast.models.cnn_mfcc import CNNMFCC

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpts = parse_fold_checkpoints(args.cnn_glob)
    models = []
    for _, cp in ckpts:
        m = CNNMFCC()
        m.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True), strict=True)
        models.append(m.to(dev).eval())

    g = int(np.gcd(SR, fx.SAMPLE_RATE))
    y_env, feats_22, feats_16rt = [], [], []
    for _, _, lab, w22 in envset.iter_env_segments(args.v1_data_dir, sr=fx.SAMPLE_RATE):
        y_env.append(int(lab))
        m22 = fx.mfcc(w22)
        if m22.shape[0] < fx.FRAMES_PER_SEGMENT:
            m22 = np.pad(m22, ((0, fx.FRAMES_PER_SEGMENT - m22.shape[0]), (0, 0)))
        feats_22.append(m22[:fx.FRAMES_PER_SEGMENT])

        w16 = resample_poly(w22, SR // g, fx.SAMPLE_RATE // g).astype(np.float32)
        w22_rt = resample_poly(w16, fx.SAMPLE_RATE // g, SR // g).astype(np.float32)
        mrt = fx.mfcc(w22_rt)
        if mrt.shape[0] < fx.FRAMES_PER_SEGMENT:
            mrt = np.pad(mrt, ((0, fx.FRAMES_PER_SEGMENT - mrt.shape[0]), (0, 0)))
        feats_16rt.append(mrt[:fx.FRAMES_PER_SEGMENT])

    y_arr = np.asarray(y_env, dtype=int)
    a22 = np.stack(feats_22, axis=0)
    art = np.stack(feats_16rt, axis=0)

    def score_arr(arr):
        aps, eces = [], []
        with torch.no_grad():
            for mdl in models:
                ps = []
                for i in range(0, len(arr), 256):
                    xb = torch.as_tensor(arr[i:i + 256], dtype=torch.float32, device=dev)
                    ps.append(torch.sigmoid(mdl(xb)).cpu().numpy())
                p = np.concatenate(ps)
                aps.append(float(average_precision_score(y_arr, p)))
                eces.append(calibration.ece(y_arr, p))
        return {"ap_mean": float(np.mean(aps)), "ap_sd": float(np.std(aps, ddof=0)),
                "ece_mean": float(np.mean(eces)), "ece_sd": float(np.std(eces, ddof=0)),
                "per_fold_ap": aps, "per_fold_ece": eces}

    r22 = score_arr(a22)
    rrt = score_arr(art)
    res = {
        "n_segments": int(len(y_arr)),
        "native_22050hz": r22,
        "roundtrip_16k_to_22050hz": rrt,
        "delta_ap_pp": (rrt["ap_mean"] - r22["ap_mean"]) * 100.0,
        "delta_ece_pp": (rrt["ece_mean"] - r22["ece_mean"]) * 100.0,
    }
    (out / "cnn_sr_check.json").write_text(json.dumps(res, indent=2))
    md = (f"## CNN-MFCC Resampling Sanity Control (v1.1.2 6-h Env Audio, 5 folds)\n\n"
          f"- Native 22.05 kHz: AP `{100*r22['ap_mean']:.2f} ± {100*r22['ap_sd']:.2f}%`, ECE `{100*r22['ece_mean']:.2f}%`\n"
          f"- Round-trip 16 kHz → 22.05 kHz: AP `{100*rrt['ap_mean']:.2f} ± {100*rrt['ap_sd']:.2f}%`, ECE `{100*rrt['ece_mean']:.2f}%`\n"
          f"- Delta: AP `{res['delta_ap_pp']:+.2f} pp`, ECE `{res['delta_ece_pp']:+.2f} pp`\n")
    (out / "cnn_sr_check.md").write_text(md)
    print(md, flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_psd = sub.add_parser("psd")
    p_psd.add_argument("--meta3k", required=True)
    p_psd.add_argument("--tar_dir", required=True)
    p_psd.add_argument("--out", required=True)

    for name in ("external", "snr_stream"):
        p = sub.add_parser(name)
        p.add_argument("--models", default="cnn_ckpt,ast_ckpt,probe_ast,probe_efficientat,probe_passt")
        p.add_argument("--cnn_glob", default="")
        p.add_argument("--cnn_16k_glob", default="")
        p.add_argument("--ast_glob", default="")
        p.add_argument("--v1_meta", required=True)
        p.add_argument("--v1_wav_dir", required=True)
        p.add_argument("--efficientat_repo", default="/tmp/EfficientAT")
        p.add_argument("--bs", type=int, default=64)
        p.add_argument("--out", required=True)
        if name == "external":
            p.add_argument("--esc50_dir", default="/tmp/esc50")
            p.add_argument("--us8k_dir", default="")
            p.add_argument("--allow_download", action="store_true",
                           help="Explicitly allow downloading ESC-50 if absent locally (default: offline fail-fast)")
        else:
            p.add_argument("--v1_data_dir", required=True)
            p.add_argument("--meta3k", required=True)
            p.add_argument("--tar_dir", required=True)

    p_b = sub.add_parser("bench")
    p_b.add_argument("--efficientat_repo", default="/tmp/EfficientAT")
    p_b.add_argument("--n_runs", type=int, default=30)
    p_b.add_argument("--out", required=True)

    p_sr = sub.add_parser("cnn_sr_check")
    p_sr.add_argument("--cnn_glob", required=True)
    p_sr.add_argument("--v1_data_dir", required=True)
    p_sr.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    return {"psd": cmd_psd, "external": cmd_external, "snr_stream": cmd_snr_stream,
            "bench": cmd_bench, "cnn_sr_check": cmd_cnn_sr_check}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
