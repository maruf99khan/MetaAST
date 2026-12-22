#!/usr/bin/env python
"""Q1 Closer Notebook 3B: Symmetric 3-backbone fine-tuning and hardware-invariant calibration fixes.

Pre-registered in records/DECISIONS.md (Decision 27, Ranks #2b and #3):
  Modes:
    * temp_scale_ast         : Fit balanced-NLL source Temperature Scaling on existing ast_f1..5_s0.pt
                               checkpoints and evaluate on v1 env, 3K (all 6 slices), ESC-50, and US8K.
    * ft_efficientat         : Fine-tune EfficientAT mn10_as (5M, 5 folds seed 0) -> eval all suites (raw + TS).
    * ft_passt               : Fine-tune PaSST (5 folds seed 0) -> eval all suites (raw + TS).
    * ft_ast_mictilt         : LP-FT + physics-motivated Mic-Tilt EQ & Band-Limiting aug on AST (5 folds) -> eval all.
    * ft_efficientat_mictilt : LP-FT + physics-motivated Mic-Tilt EQ & Band-Limiting aug on EfficientAT (5 folds) -> eval all.

Every mode uses the exact official 5 session-grouped folds of AeroSonicDB v1.1.2 (zero tuning on 3K/ESC-50/US8K),
class-balanced BCE (effective source prior = 0.5), and saves compact summary JSON/MD + optional checkpoints.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import butter, resample_poly, sosfilt
from scipy.special import expit, logit as sp_logit
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metaast import adapt, envset, metrics  # noqa: E402
from metaast import fields as F  # noqa: E402
from metaast.segments import SR, window_starts  # noqa: E402
import calibration  # noqa: E402
import eval_asdb3k as e3k  # noqa: E402
import eval_q1_3a as q3a  # noqa: E402

SEG_SAMPLES = int(5 * SR)  # 80,000 samples at 16 kHz
NATIVE_32K = 32000


# =============================================================================================== Pure math / aug helpers
def apply_mic_tilt_aug(wave: np.ndarray, rng: np.random.Generator, sr: int = SR,
                       p_apply: float = 0.8, max_tilt_db_oct: float = 6.0) -> np.ndarray:
    """Physics-motivated microphone transfer-function augmentation (16 kHz mono float32):
      1) Random spectral tilt (+-max_tilt_db_oct dB/octave around 1 kHz, mimicking MEMS vs electret slope)
      2) Random 2nd-order Butterworth high-pass (80-300 Hz, p=0.5) and low-pass (4000-7500 Hz, p=0.5)
      3) RMS-matched output so gain is preserved while spectral shape varies across microphone hardware.
    """
    x = np.asarray(wave, dtype=np.float32).reshape(-1)
    if len(x) < 64 or float(rng.random()) > p_apply:
        return x.copy()

    rms_in = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    if rms_in < 1e-8:
        return x.copy()

    y = x.astype(np.float64)
    # 1. Spectral tilt in rFFT domain (preserve DC bin at 0 dB gain so DC offset is never amplified)
    slope_db = float(rng.uniform(-max_tilt_db_oct, max_tilt_db_oct))
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    f_ref = np.maximum(freqs, 60.0)
    # Gain in linear amplitude: 10^(slope_db * log2(f/1000) / 20)
    gain_db = slope_db * np.log2(f_ref / 1000.0)
    gain_db = np.clip(gain_db, -18.0, 18.0)
    gain_db[0] = 0.0
    spec = np.fft.rfft(y) * (10.0 ** (gain_db / 20.0))
    y = np.fft.irfft(spec, n=len(y))

    # 2. Random band-limiting (HP / LP Butterworth)
    nyq = 0.5 * sr
    if float(rng.random()) < 0.5:
        hp = float(rng.uniform(80.0, 300.0))
        sos = butter(2, hp / nyq, btype="highpass", output="sos")
        y = sosfilt(sos, y)
    if float(rng.random()) < 0.5:
        lp = float(rng.uniform(4000.0, min(7500.0, 0.94 * nyq)))
        sos = butter(2, lp / nyq, btype="lowpass", output="sos")
        y = sosfilt(sos, y)

    # 3. Restore original RMS and prevent clipping
    rms_out = float(np.sqrt(np.mean(y ** 2)))
    if rms_out > 1e-8 and np.isfinite(rms_out):
        y = y * (rms_in / rms_out)
    else:
        return x.copy()
    peak = float(np.max(np.abs(y)))
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def fit_balanced_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit scalar Temperature T > 0 minimising class-balanced BCE on validation windows.

    Class-balancing is critical: because aircraft clips are ~5x longer than background clips,
    unweighted NLL would distort T toward the 78% source window share.
    """
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 1.0
    w = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)

    def loss(T: float) -> float:
        zt = z / T
        # Numerically stable BCE with logits: max(zt, 0) - zt*y + log(1 + exp(-|zt|))
        bce = np.maximum(zt, 0.0) - zt * y + np.log1p(np.exp(-np.abs(zt)))
        return float(np.sum(w * bce))

    res = minimize_scalar(loss, bounds=(0.25, 8.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def apply_temperature_to_probs(probs: np.ndarray, T: float) -> np.ndarray:
    """Apply temperature scaling T to probabilities via logit(p) / T."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return expit(sp_logit(p) / float(T)).astype(np.float32)


def _seed_all(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class LPFTCheckpointTracker:
    """Tracks best fine-tuning checkpoint while strictly preventing LP warmup epochs from locking out FT epochs."""

    def __init__(self, lp_epochs: int, patience: int, min_delta: float = 1e-5):
        self.lp_epochs = int(lp_epochs)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.lp_last_ap: float | None = None
        self.best_ap: float = -1.0
        self.best_ep: int = -1
        self.bad: int = 0
        self.best_state = None
        self.best_val_logits = None

    def update(self, ep: int, val_ap: float, state_fn, val_logits: np.ndarray) -> bool:
        """Record one epoch. Returns True if early stopping should trigger."""
        val_ap_f = float(val_ap)
        if not math.isfinite(val_ap_f):
            raise ValueError(f"Non-finite validation AP at epoch {ep}: {val_ap!r}")
        is_lp = ep < self.lp_epochs
        if is_lp:
            self.lp_last_ap = val_ap_f
            return False
        if val_ap_f > self.best_ap + self.min_delta:
            self.best_ap = val_ap_f
            self.best_ep = int(ep)
            self.bad = 0
            self.best_state = state_fn()
            self.best_val_logits = np.asarray(val_logits).copy()
            return False
        self.bad += 1
        return self.bad >= self.patience


# =============================================================================================== Model wrappers
def build_ft_efficientat(repo: str, dev):
    import torch
    import torch.nn as nn
    import torchaudio.functional as taf

    sys.path.insert(0, repo)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        from models.mn.model import get_model
        from models.preprocess import AugmentMelSTFT
    finally:
        os.chdir(cwd)

    backbone = get_model(pretrained_name="mn10_as")
    # Disable 10-s AudioSet SpecAugment & random fmin/fmax warping so MobileNetV3 BatchNorm2d stats stay clean on 5-s clips
    mel = AugmentMelSTFT(
        n_mels=128, sr=NATIVE_32K, win_length=800, hopsize=320,
        freqm=0, timem=0, fmin_aug_range=1, fmax_aug_range=1,
    )

    class FTEfficientAT(nn.Module):
        def __init__(self, bb, mel_fe):
            super().__init__()
            self.backbone = bb
            self.mel = mel_fe
            self.head = nn.Linear(960, 1)

        def set_train_mode(self, freeze_bb: bool) -> None:
            self.train()
            self.mel.eval()  # Deterministic mel front-end identically in train and eval
            if freeze_bb:
                self.backbone.eval()

        def forward(self, wav16k: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", enabled=False):
                w32 = taf.resample(wav16k.float(), SR, NATIVE_32K)
                self.mel.eval()
                spec = self.mel(w32).unsqueeze(1)
            _, emb = self.backbone(spec)
            return self.head(emb).squeeze(-1)

        def backbone_params(self):
            return list(self.backbone.parameters())

        def head_params(self):
            return list(self.head.parameters())

    return FTEfficientAT(backbone, mel).to(dev)


def build_ft_passt(dev):
    import torch
    import torch.nn as nn
    import torchaudio.functional as taf
    from hear21passt.base import get_basic_model

    base = get_basic_model(mode="all")
    # Scale structured patchout proportionally for 5-s (~50 time patches) vs 10-s (~100 time patches) clips
    if hasattr(base, "net"):
        t_po = getattr(base.net, "s_patchout_t", None)
        if t_po is not None and int(t_po) > 15:
            base.net.s_patchout_t = 15
        f_po = getattr(base.net, "s_patchout_f", None)
        if f_po is not None and int(f_po) > 3:
            base.net.s_patchout_f = 3

    class FTPaSST(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
            self.head = nn.Linear(768, 1)

        def set_train_mode(self, freeze_bb: bool) -> None:
            self.train()
            if hasattr(self.net, "mel"):
                self.net.mel.eval()
            if freeze_bb:
                self.net.eval()

        def forward(self, wav16k: torch.Tensor) -> torch.Tensor:
            # Keep BOTH resampling and STFT/Mel extraction strictly in FP32; run only ViT under outer FP16 autocast
            with torch.amp.autocast("cuda", enabled=False):
                w32 = taf.resample(wav16k.float(), SR, NATIVE_32K)
                if hasattr(self.net, "mel") and hasattr(self.net, "net"):
                    self.net.mel.eval()
                    specs = self.net.mel(w32).unsqueeze(1)
                else:
                    specs = None
            if specs is not None:
                _, emb = self.net.net(specs)
                return self.head(emb).squeeze(-1)
            out = self.net(w32)
            emb = out[:, 527:]
            return self.head(emb).squeeze(-1)

        def backbone_params(self):
            return list(self.net.parameters())

        def head_params(self):
            return list(self.head.parameters())

    return FTPaSST(base).to(dev)


def build_ft_ast(dev):
    import torch
    import torch.nn as nn
    from metaast.fbank import logmel, spec_augment
    from metaast.models import DEFAULT_CKPT, MetaAST, build_ast

    core = MetaAST(build_ast(DEFAULT_CKPT, max_length=512))

    class FTAST(nn.Module):
        def __init__(self, meta_ast):
            super().__init__()
            self.core = meta_ast

        def set_train_mode(self, freeze_bb: bool) -> None:
            self.train()
            if freeze_bb:
                self.core.backbone.eval()

        def forward_fbank(self, x_mel: torch.Tensor) -> torch.Tensor:
            if self.training and self.core.backbone.training:
                x_mel = spec_augment(x_mel)
            return self.core(x_mel)["logit"]

        def forward(self, wav16k: torch.Tensor) -> torch.Tensor:
            # Used during eval/inference directly on 16 kHz waveform batches
            xs = torch.stack([logmel(w.detach().cpu().numpy()) for w in wav16k]).to(wav16k.device)
            return self.forward_fbank(xs)

        def backbone_params(self):
            return list(self.core.backbone.parameters())

        def head_params(self):
            return list(self.core.head.parameters())

    return FTAST(core).to(dev)


def build_cnn_16k(dev):
    """Matched 16 kHz CNN-MFCC (sr=16000, fmax=8000, 157 frames x 13 MFCCs) for fair 16 kHz external eval (Q8)."""
    import librosa
    import torch
    import torch.nn as nn
    from metaast.models.cnn_mfcc import CNNMFCC

    N_FRAMES_16K = 157  # ceil(80000 / 512)

    class CNN16kWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = CNNMFCC(n_frames=N_FRAMES_16K, n_mfcc=13)

        @staticmethod
        def extract_batch(waves_16k: np.ndarray | list[np.ndarray]) -> np.ndarray:
            feats = []
            for w in waves_16k:
                m = librosa.feature.mfcc(y=np.asarray(w, dtype=np.float32), sr=SR, n_mfcc=13, n_fft=2048, hop_length=512).T
                if m.shape[0] < N_FRAMES_16K:
                    m = np.pad(m, ((0, N_FRAMES_16K - m.shape[0]), (0, 0)))
                feats.append(m[:N_FRAMES_16K].astype(np.float32))
            return np.stack(feats, axis=0)

        def forward_mfcc(self, x_mfcc: torch.Tensor) -> torch.Tensor:
            return self.net(x_mfcc)

        def forward(self, wav16k: torch.Tensor) -> torch.Tensor:
            arr = self.extract_batch(wav16k.detach().cpu().numpy())
            return self.net(torch.as_tensor(arr, dtype=torch.float32, device=wav16k.device))

        def backbone_params(self):
            return list(self.net.features.parameters())

        def head_params(self):
            return list(self.net.head.parameters())

    return CNN16kWrapper().to(dev)


def train_cnn_16k_fold(fold: int, seed: int, v1_meta: pd.DataFrame, store, dev) -> tuple[object, float, dict]:
    """Train matched 16 kHz CNN-MFCC using exact 5-s waveform-crop MFCC framing (identical to val/eval)."""
    import librosa
    import torch
    import torch.nn.functional as Fn
    from metaast.data import fold_split

    _seed_all(seed * 100 + fold)
    tr_df, va_df, _ = fold_split(v1_meta, fold)
    N_F = 157

    def _mfcc_5s(w5: np.ndarray) -> np.ndarray:
        m = librosa.feature.mfcc(y=np.asarray(w5, dtype=np.float32), sr=SR, n_mfcc=13, n_fft=2048, hop_length=512).T
        if m.shape[0] < N_F:
            m = np.pad(m, ((0, N_F - m.shape[0]), (0, 0)))
        return m[:N_F].astype(np.float32)

    # Pre-extract 5-s waveform-crop MFCCs on 2.5-s grid per training clip so training framing is 100% identical to eval
    tr_win_pools: list[list[np.ndarray]] = []
    for fn in tr_df[F.FILENAME].astype(str):
        w = store.load(fn)
        starts = window_starts(len(w), seg_len=SEG_SAMPLES, hop=int(2.5 * SR))
        pool = [_mfcc_5s(w[s:s + SEG_SAMPLES]) for s in starts] if starts else [_mfcc_5s(q3a.pad_or_crop_5s(w))]
        tr_win_pools.append(pool)
    tr_y = tr_df["y"].astype(int).to_numpy()

    va_wins, va_fnames, va_y = [], [], []
    for fn, yv in zip(va_df[F.FILENAME].astype(str), va_df["y"].astype(int)):
        w = store.load(fn)
        for s in window_starts(len(w), seg_len=SEG_SAMPLES, hop=int(2.5 * SR)):
            va_wins.append(_mfcc_5s(w[s:s + SEG_SAMPLES]))
            va_fnames.append(fn)
            va_y.append(int(yv))
    va_arr = np.stack(va_wins, axis=0)
    va_y_arr = np.asarray(va_y, dtype=int)

    model = build_cnn_16k(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-7)
    n_pos = int(tr_y.sum())
    n_neg = int(len(tr_y) - n_pos)
    pos_weight = torch.tensor(n_neg / max(1, n_pos), dtype=torch.float32, device=dev)

    rng = np.random.default_rng(seed * 1000 + fold)
    best_ap, best_ep, bad = -1.0, 0, 0
    best_state, best_val_logits = None, None
    last_ep, last_val_ap = 0, -1.0
    for ep in range(120):
        model.train()
        order = rng.permutation(len(tr_win_pools))
        for i in range(0, len(order), 32):
            idx = order[i:i + 32]
            batch_m = []
            for j in idx:
                pool = tr_win_pools[int(j)]
                batch_m.append(pool[int(rng.integers(0, len(pool)))])
            xb = torch.as_tensor(np.stack(batch_m), dtype=torch.float32, device=dev)
            yb = torch.as_tensor(tr_y[idx], dtype=torch.float32, device=dev)
            opt.zero_grad(set_to_none=True)
            loss = Fn.binary_cross_entropy_with_logits(model.forward_mfcc(xb), yb, pos_weight=pos_weight)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            lgs = []
            for i in range(0, len(va_arr), 256):
                lgs.append(model.forward_mfcc(torch.as_tensor(va_arr[i:i + 256], device=dev)).cpu().numpy())
            v_lg = np.concatenate(lgs)
        gdf = pd.DataFrame({"f": va_fnames, "y": va_y_arr, "p": expit(v_lg)}).groupby("f")
        v_ap = float(average_precision_score(gdf["y"].first(), gdf["p"].mean()))
        last_ep, last_val_ap = ep, v_ap
        if v_ap > best_ap + 1e-5:
            best_ap, best_ep, bad = v_ap, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = v_lg.copy()
        else:
            bad += 1
            if bad >= 20:
                break
    last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state, strict=True)
    model.eval()
    model.last_state_cpu = last_state
    T = fit_balanced_temperature(best_val_logits, va_y_arr)
    info = {
        "fold": fold, "best_epoch": best_ep, "last_epoch": last_ep,
        "val_clip_ap": best_ap, "last_val_clip_ap": last_val_ap, "temp_T": T,
    }
    print(f"  [cnn_16k_fair f{fold}] DONE best_ep={best_ep} last_ep={last_ep} val_clip_ap={100*best_ap:.2f}% fitted_T={T:.3f}", flush=True)
    return model, T, info


# =============================================================================================== Unified Training Loop
def train_one_fold(mode: str, fold: int, seed: int, v1_meta: pd.DataFrame, store,
                   args, dev) -> tuple[object, float, dict]:
    import torch
    import torch.nn.functional as Fn
    from metaast.data import fold_split
    from metaast.fbank import logmel

    _seed_all(seed * 100 + fold)
    tr_df, va_df, _ = fold_split(v1_meta, fold)
    tr_files = tr_df[F.FILENAME].astype(str).tolist()
    tr_labels = tr_df["y"].astype(int).to_numpy()
    va_files = va_df[F.FILENAME].astype(str).tolist()
    va_labels = va_df["y"].astype(int).to_numpy()

    # Preload waveforms into RAM (1,895 clips * ~20s * 16k * 4B is small enough per split; load on demand via store)
    tr_wavs = [store.load(fn) for fn in tr_files]
    va_wins, va_fnames, va_y = [], [], []
    for fn, yv in zip(va_files, va_labels):
        w = store.load(fn)
        for s in window_starts(len(w), seg_len=SEG_SAMPLES, hop=int(2.5 * SR)):
            va_wins.append(w[s:s + SEG_SAMPLES].astype(np.float32))
            va_fnames.append(fn)
            va_y.append(int(yv))
    va_y_arr = np.asarray(va_y, dtype=int)

    use_mictilt = mode.endswith("_mictilt")
    use_ast = mode.startswith("ft_ast")
    use_eff = mode.startswith("ft_efficientat")
    use_passt = (not use_ast and not use_eff)
    # Matched LP-FT AST pair (ft_ast_plain vs ft_ast_mictilt): identical lp_ep=2, identical head LR scale (0.2),
    # identical batch size, optimizer, cosine schedule, and isolated crop_rng so ONLY mic-tilt augmentation toggles!
    matched_lpft = mode in ("ft_ast_plain", "ft_ast_mictilt", "ft_efficientat_mictilt")
    if use_ast:
        model = build_ft_ast(dev)
        lr_bb, lr_hd, max_ep, lp_ep, bs = 1e-5, 1e-3, args.epochs_ast, 2, args.bs_ast
    elif use_eff:
        model = build_ft_efficientat(args.efficientat_repo, dev)
        lr_bb, lr_hd, max_ep, lp_ep, bs = 1e-4, 1e-3, args.epochs_eff, (2 if matched_lpft else 0), args.bs_eff
    else:
        model = build_ft_passt(dev)
        lr_bb, lr_hd, max_ep, lp_ep, bs = 1e-5, 1e-3, args.epochs_passt, 0, args.bs_passt
    # PaSST timm LayerNorm(eps=1e-6)/Attention overflows T4 FP16 GradScaler backward; train PaSST in FP32 (eval uses FP16)
    use_amp_train = (dev.type == "cuda" and not use_passt)

    n_pos = int(tr_labels.sum())
    n_neg = int(len(tr_labels) - n_pos)
    pos_weight = torch.tensor(n_neg / max(1, n_pos), dtype=torch.float32, device=dev)

    def eval_val_logits():
        model.eval()
        logits = []
        with torch.no_grad():
            for i in range(0, len(va_wins), bs * 2):
                bw = va_wins[i:i + bs * 2]
                if use_ast:
                    xb = torch.stack([logmel(w) for w in bw]).to(dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                        lg = model.forward_fbank(xb)
                else:
                    xb = torch.as_tensor(np.stack(bw), dtype=torch.float32, device=dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                        lg = model(xb)
                logits.append(lg.float().cpu().numpy())
        return np.concatenate(logits)

    opt = torch.optim.AdamW([
        {"params": model.backbone_params(), "lr": lr_bb},
        {"params": model.head_params(), "lr": lr_hd},
    ], weight_decay=0.01)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_train)
    # Strictly isolate crop/order RNG from augmentation RNG so matched plain vs tilt arms see identical crops & batches!
    crop_rng = np.random.default_rng(seed * 1000 + fold)
    aug_rng = np.random.default_rng(seed * 10000 + fold + 77)
    eff_patience = (max_ep + 1) if getattr(args, "fixed_epochs", False) else args.patience
    tracker = LPFTCheckpointTracker(lp_epochs=lp_ep, patience=eff_patience)

    for ep in range(max_ep):
        # LP-FT: keep backbone frozen AND in eval() during initial lp_ep warmup epochs
        freeze_bb = ep < lp_ep
        for p in model.backbone_params():
            p.requires_grad = not freeze_bb

        # Cosine LR schedule after LP warmup (identical between matched plain and tilt arms)
        if freeze_bb:
            cur_bb, cur_hd = 0.0, lr_hd
        else:
            ft_ep = ep - lp_ep
            ft_tot = max(1, max_ep - lp_ep)
            warm = min(2, ft_tot)
            scale = (ft_ep + 1) / warm if ft_ep < warm else 0.5 * (1.0 + math.cos(math.pi * (ft_ep - warm) / max(1, ft_tot - warm)))
            cur_bb = lr_bb * scale
            cur_hd = (lr_hd * 0.2 if matched_lpft else lr_hd) * scale
        opt.param_groups[0]["lr"] = cur_bb
        opt.param_groups[1]["lr"] = cur_hd

        model.set_train_mode(freeze_bb=freeze_bb)
        order = crop_rng.permutation(len(tr_wavs))
        tot_loss, n_steps = 0.0, 0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            crops = []
            for j in idx:
                w = tr_wavs[int(j)]
                if len(w) > SEG_SAMPLES:
                    s0 = int(crop_rng.integers(0, len(w) - SEG_SAMPLES + 1))
                    c = w[s0:s0 + SEG_SAMPLES]
                else:
                    c = q3a.pad_or_crop_5s(w)
                if use_mictilt:
                    c = apply_mic_tilt_aug(c, aug_rng)
                crops.append(c)
            yb = torch.as_tensor(tr_labels[idx], dtype=torch.float32, device=dev)
            opt.zero_grad(set_to_none=True)
            if use_ast:
                xb = torch.stack([logmel(c) for c in crops]).to(dev)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp_train):
                    lg = model.forward_fbank(xb)
                    loss = Fn.binary_cross_entropy_with_logits(lg, yb, pos_weight=pos_weight)
            else:
                xb = torch.as_tensor(np.stack(crops), dtype=torch.float32, device=dev)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp_train):
                    lg = model(xb)
                    loss = Fn.binary_cross_entropy_with_logits(lg, yb, pos_weight=pos_weight)
            if use_amp_train:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tot_loss += float(loss.detach().cpu())
            n_steps += 1

        v_lg = eval_val_logits()
        v_p = expit(v_lg)
        gdf = pd.DataFrame({"f": va_fnames, "y": va_y_arr, "p": v_p}).groupby("f")
        v_ap = float(average_precision_score(gdf["y"].first(), gdf["p"].mean()))
        print(f"  [{mode} f{fold}] ep {ep:2d} {'(LP)' if freeze_bb else '    '} loss={tot_loss/max(1,n_steps):.4f} val_clip_ap={100*v_ap:.2f}%", flush=True)
        should_stop = tracker.update(
            ep, v_ap,
            state_fn=lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            val_logits=v_lg,
        )
        if should_stop:
            break

    assert tracker.best_state is not None and tracker.best_ep >= lp_ep, (
        f"LP-FT invariant violated: best_ep={tracker.best_ep}, lp_ep={lp_ep}"
    )
    model.load_state_dict(tracker.best_state, strict=True)
    model.eval()
    temp_T = fit_balanced_temperature(tracker.best_val_logits, va_y_arr)
    info = {
        "fold": fold, "lp_epochs": lp_ep, "lp_last_val_ap": tracker.lp_last_ap,
        "best_epoch": tracker.best_ep, "val_clip_ap": tracker.best_ap, "temp_T": temp_T,
    }
    print(f"  [{mode} f{fold}] DONE best_ep={tracker.best_ep} (lp_ep={lp_ep}) val_clip_ap={100*tracker.best_ap:.2f}% fitted_T={temp_T:.3f}", flush=True)
    return model, temp_T, info


# =============================================================================================== Unified Evaluator
def score_waves_5fold(models, temps: list[float], waves_16k: list[np.ndarray],
                      use_ast: bool, dev, bs: int = 64,
                      return_logits: bool = False) -> tuple[np.ndarray, ...]:
    """Return (raw_probs (M, N), ts_probs (M, N)) [and raw_logits (M, N) if return_logits=True] in float64."""
    import torch
    from metaast.fbank import logmel

    n_m, n_w = len(models), len(waves_16k)
    raw = np.zeros((n_m, n_w), dtype=np.float64)
    ts = np.zeros((n_m, n_w), dtype=np.float64)
    logits_out = np.zeros((n_m, n_w), dtype=np.float64)
    if n_w == 0:
        return (raw, ts, logits_out) if return_logits else (raw, ts)
    use_mfcc = hasattr(models[0], "forward_mfcc")

    # Precompute CPU features ONCE per chunk so they are shared across all fold models
    feat_cpu = None
    if use_ast:
        feat_cpu = torch.stack([logmel(w) for w in waves_16k])
    elif use_mfcc:
        feat_cpu = torch.as_tensor(models[0].extract_batch(waves_16k), dtype=torch.float32)

    with torch.no_grad():
        for mi, m in enumerate(models):
            m.to(dev).eval()
            try:
                for i in range(0, n_w, bs):
                    if use_ast:
                        xb = feat_cpu[i:i + bs].to(dev, non_blocking=True)
                    elif use_mfcc:
                        xb = feat_cpu[i:i + bs].to(dev, non_blocking=True)
                    else:
                        xb = torch.as_tensor(np.stack(waves_16k[i:i + bs]), dtype=torch.float32, device=dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda" and not use_mfcc)):
                        if use_ast:
                            lg = m.forward_fbank(xb)
                        elif use_mfcc:
                            lg = m.forward_mfcc(xb)
                        else:
                            lg = m(xb)
                    lg64 = lg.float().cpu().numpy().astype(np.float64)
                    logits_out[mi, i:i + len(lg64)] = lg64
                    raw[mi, i:i + len(lg64)] = expit(lg64)
                    ts[mi, i:i + len(lg64)] = expit(lg64 / float(temps[mi]))
            finally:
                if dev.type == "cuda":
                    m.cpu()
                    torch.cuda.empty_cache()
    return (raw, ts, logits_out) if return_logits else (raw, ts)


def evaluate_all_suites(mode: str, models, temps: list[float], use_ast: bool, args, dev, out_dir: Path) -> dict:
    """Evaluate 5 fold models (both Raw and Source-Temp-Scaled) on:
      1) AeroSonicDB v1.1.2 continuous soundscapes (6 one-hour recordings: AP, ECE, EM, HMM-6)
      2) AeroSonicDB 3K post-v1 (7,573 clips, all 6 slices incl. mic2_pdm_hardware & loc345_unseen_sites)
      3) ESC-50 global (2,000 clips, 2.0% airplane & 4.0% airplane+helicopter)
      4) UrbanSound8K (optional, 8,732 clips, 0% aircraft FA/h stress test)
    """
    from metaast.data import load_meta

    summary = {"mode": mode, "temps": [float(t) for t in temps]}

    # 1. v1.1.2 continuous soundscapes — FULL CHRONOLOGICAL GRID (4,320 nominal windows; infer first, mask last!)
    from metaast import scorer as sc_mod

    fold_ids = [int(x) for x in getattr(args, "folds_list", list(range(1, len(models) + 1)))]
    print(f"[{mode}] Evaluating v1.1.2 6-h continuous soundscapes (full chronological grid, infer-first mask-last)...", flush=True)
    env_fnames, env_starts, env_y, env_y_raw, env_waves = [], [], [], [], []
    for fn, s_idx, lab, w in envset.iter_env_segments(args.v1_data_dir, sr=SR, keep_ignore=True):
        env_fnames.append(fn)
        env_starts.append(float(s_idx * envset.SEGMENT_SECONDS))
        env_y.append(-1 if lab == "ignore" else int(lab))
        env_y_raw.append(str(lab))
        env_waves.append(w.astype(np.float32))
    env_raw, env_ts, env_lg = score_waves_5fold(models, temps, env_waves, use_ast, dev, bs=args.eval_bs, return_logits=True)
    env_y_arr = np.asarray(env_y, dtype=int)
    env_scored_mask = env_y_arr >= 0

    # Save lossless keyed full-grid v1 predictions (including float64 raw logits for offline Platt/Temp replay)
    v1_pred_rows = []
    for fi, fid in enumerate(fold_ids):
        v1_pred_rows.append(pd.DataFrame({
            "filename": env_fnames,
            "window_start": env_starts,
            "label": env_y_arr,
            "label_raw": env_y_raw,
            "fold": fid,
            "seed": int(args.seed),
            "logit": env_lg[fi],
            "score": env_raw[fi],
            "score_ts": env_ts[fi],
        }))
    sc_mod.save_keyed_predictions(pd.concat(v1_pred_rows, ignore_index=True), out_dir / f"q1_3b_{mode}_v1_fullgrid_preds.csv")

    # Audit F-08 diagnostic: if models carry last_state_cpu (cnn_16k_fair), also score last-epoch v1 env AP
    if all(hasattr(m, "last_state_cpu") for m in models):
        best_states = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in models]
        try:
            for m in models:
                m.load_state_dict(m.last_state_cpu, strict=True)
            last_raw, _ = score_waves_5fold(models, temps, env_waves, use_ast, dev, bs=args.eval_bs)
            last_aps = [float(average_precision_score(env_y_arr[env_scored_mask], last_raw[fi][env_scored_mask])) for fi in range(len(models))]
            last_eces = [sc_mod.ece_equal_mass(env_y_arr[env_scored_mask], last_raw[fi][env_scored_mask], n_bins=15) for fi in range(len(models))]
            summary["v1_env_last_epoch"] = {
                "env_ap": {"mean": float(np.mean(last_aps)), "sd": float(np.std(last_aps, ddof=0)), "per_fold": last_aps},
                "env_ece": {"mean": float(np.mean(last_eces)), "sd": float(np.std(last_eces, ddof=0)), "per_fold": last_eces},
            }
        finally:
            for m, bs_sd in zip(models, best_states):
                m.load_state_dict(bs_sd, strict=True)
                delattr(m, "last_state_cpu")

    for tag, mat in (("raw", env_raw), ("temp_scaled", env_ts)):
        fold_stats = []
        for fi in range(len(models)):
            df_fg = pd.DataFrame({
                "filename": env_fnames,
                "window_start": env_starts,
                "label": env_y_arr,
                "score": mat[fi].astype(np.float64),
            })
            ev = envset.evaluate_env_adaptation(df_fg, prior_src=adapt.SOURCE_PRIOR, event_windows=6.0)
            p_sc = mat[fi][env_scored_mask]
            y_sc = env_y_arr[env_scored_mask]
            per_rec_err = [abs(r["em_prior_full_grid"] - r["true_share_scored"]) for r in ev["per_recording"].values()]
            fold_stats.append({
                "env_ap": ev["pooled"]["raw_05"]["ap"],
                "hmm6_ap": ev["pooled"]["hmm_offline"]["ap"],
                "hmm6_causal_ap": ev["pooled"]["hmm_causal"]["ap"],
                "env_ece": sc_mod.ece_equal_mass(y_sc, p_sc, n_bins=15),
                "em_share_err": float(np.mean(per_rec_err)),
                "fa_h_05": ev["pooled"]["raw_05"]["fp_win_per_scored_h_rec_mean"],
                "fa_h_em": ev["pooled"]["em"]["fp_win_per_scored_h_rec_mean"],
                "fnr_05": ev["pooled"]["raw_05"]["fnr_rec_mean"],
                "fnr_em": ev["pooled"]["em"]["fnr_rec_mean"],
                "f1_em": float(np.mean([r["em"]["f1"] for r in ev["per_recording"].values()])),
                "hmm_clamped": float(ev["hmm_clamped_count"]),
                "hmm_saturated": float(ev["hmm_saturated_count"]),
            })
        summary[f"v1_env_{tag}"] = {
            k: {"mean": float(np.mean([d[k] for d in fold_stats])), "sd": float(np.std([d[k] for d in fold_stats], ddof=0))}
            for k in fold_stats[0]
        }
    del env_waves, env_raw, env_ts

    # 2. AeroSonicDB 3K (7,573 post-v1 clips, batched across clips for speed!)
    print(f"[{mode}] Evaluating AeroSonicDB 3K (7,573 post-v1 clips)...", flush=True)
    meta3k = e3k.load_postv1_meta(args.meta3k)
    v1_df = F.normalise_columns(pd.read_csv(args.v1_meta))
    v1_hex = set(v1_df.loc[F.label_of(v1_df) == 1, F.HEX_ID].dropna().astype(str)) if F.HEX_ID in v1_df.columns else set()

    fnames, starts_all, labels_all = [], [], []
    raw_by_fold = [[] for _ in range(len(models))]
    ts_by_fold = [[] for _ in range(len(models))]
    lg_by_fold = [[] for _ in range(len(models))]
    buf_w, buf_info = [], []

    def flush_3k():
        if not buf_w:
            return
        r_b, t_b, l_b = score_waves_5fold(models, temps, buf_w, use_ast, dev, bs=args.eval_bs, return_logits=True)
        for fi in range(len(models)):
            raw_by_fold[fi].append(r_b[fi])
            ts_by_fold[fi].append(t_b[fi])
            lg_by_fold[fi].append(l_b[fi])
        for fn, st_s, lb in buf_info:
            fnames.append(fn); starts_all.append(st_s); labels_all.append(lb)
        buf_w.clear(); buf_info.clear()

    flush_limit = max(2048, args.eval_bs * 16)
    for k, (_, row, arr) in enumerate(e3k.iter_tar_wavs(args.tar_dir, meta3k)):
        for s in window_starts(len(arr), seg_len=SEG_SAMPLES, hop=int(2.5 * SR)):
            buf_w.append(arr[s:s + SEG_SAMPLES].astype(np.float32))
            buf_info.append((row["filename"], s / SR, int(row["label"])))
            if len(buf_w) >= flush_limit:
                flush_3k()
        if (k + 1) % 1000 == 0:
            print(f"  [{mode}] 3K scored {k + 1}/{len(meta3k)} clips", flush=True)
    flush_3k()

    # Save lossless gzipped window-level raw logits + scores for exact offline Platt/Temp/EM/equal-duration replay
    win_pred_parts = []
    for fi, fid in enumerate(fold_ids):
        win_pred_parts.append(pd.DataFrame({
            "filename": fnames,
            "window_start": starts_all,
            "label": labels_all,
            "fold": fid,
            "seed": int(args.seed),
            "logit": np.concatenate(lg_by_fold[fi]).astype(np.float64),
            "score": np.concatenate(raw_by_fold[fi]).astype(np.float64),
        }))
    win_df_all = pd.concat(win_pred_parts, ignore_index=True)
    win_df_all.sort_values(["filename", "window_start", "fold", "seed"], kind="mergesort").to_csv(
        out_dir / f"q1_3b_{mode}_3k_win_preds.csv.gz", index=False, float_format="%.17g", compression="gzip"
    )
    del win_pred_parts, win_df_all

    for tag, fold_parts in (("raw", raw_by_fold), ("temp_scaled", ts_by_fold)):
        fold_res = []
        clip_pred_parts = []
        for fi in range(len(models)):
            wdf = pd.DataFrame({"filename": fnames, "window_start": starts_all, "label": labels_all,
                                "score": np.concatenate(fold_parts[fi]).astype(np.float64)})
            fold_res.append(e3k.evaluate_slices(wdf, meta3k, v1_hex))
            cdf = wdf.groupby("filename", as_index=False).agg(label=("label", "first"), score=("score", "mean"))
            cdf["fold"] = fold_ids[fi]
            cdf["seed"] = int(args.seed)
            clip_pred_parts.append(cdf)
        summary[f"asdb3k_{tag}"] = e3k.aggregate_folds(fold_res)
        sc_mod.save_keyed_predictions(pd.concat(clip_pred_parts, ignore_index=True), out_dir / f"q1_3b_{mode}_3k_{tag}_clip_preds.csv")

    # 3. ESC-50 (strictly opt-in; offline fail-fast if explicitly requested)
    if args.esc50_dir:
        print(f"[{mode}] Evaluating ESC-50 (2,000 global clips)...", flush=True)
        esc_df, esc_audio = q3a.ensure_esc50(Path(args.esc50_dir), allow_download=bool(getattr(args, "allow_download", False)))
        esc_waves = [q3a.pad_or_crop_5s(q3a.load_wav_16k(esc_audio / fn)) for fn in esc_df["filename"]]
        esc_cats = esc_df["category"].astype(str).to_numpy()
        y_air = (esc_cats == "airplane").astype(int)
        y_air_heli = np.isin(esc_cats, ["airplane", "helicopter"]).astype(int)
        esc_raw, esc_ts = score_waves_5fold(models, temps, esc_waves, use_ast, dev, bs=args.eval_bs)
        for tag, mat in (("raw", esc_raw), ("temp_scaled", esc_ts)):
            summary[f"esc50_{tag}"] = {
                "airplane_2pct": q3a._agg_fold_dicts([q3a.binary_eval_metrics(y_air, mat[fi], esc_cats) for fi in range(len(models))]),
                "airplane_heli_4pct": q3a._agg_fold_dicts([q3a.binary_eval_metrics(y_air_heli, mat[fi], esc_cats) for fi in range(len(models))]),
            }
        del esc_waves, esc_raw, esc_ts

    # 4. UrbanSound8K (strictly opt-in; fail-fast if explicitly requested but missing)
    if args.us8k_dir:
        us_root = Path(args.us8k_dir)
        csvs = list(us_root.rglob("UrbanSound8K.csv")) if us_root.exists() else []
        if not csvs:
            raise FileNotFoundError(f"Requested --us8k_dir={args.us8k_dir!r} does not contain UrbanSound8K.csv")
        print(f"[{mode}] Evaluating UrbanSound8K...", flush=True)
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
                us_waves.append(q3a.pad_or_crop_5s(q3a.load_wav_16k(wp)))
                us_cats.append(str(row["class"]))
            except Exception:
                n_unreadable += 1
                continue
        us_cats_arr = np.asarray(us_cats)
        print(f"[{mode}] US8K loaded {len(us_waves)} clips (missing={n_missing}, unreadable={n_unreadable}).", flush=True)
        if not us_waves:
            raise RuntimeError(f"UrbanSound8K CSV found at {csvs[0]} but 0 WAV files were loaded!")
        us_raw, us_ts = score_waves_5fold(models, temps, us_waves, use_ast, dev, bs=args.eval_bs)
        del us_waves
        for tag, mat in (("raw", us_raw), ("temp_scaled", us_ts)):
            fm = [q3a.negative_only_metrics(mat[fi], us_cats_arr) for fi in range(len(models))]
            summary[f"us8k_{tag}"] = {
                "n_windows": fm[0]["n_windows"],
                "n_missing": int(n_missing),
                "n_unreadable": int(n_unreadable),
                "mean_p": float(np.mean([m["mean_p"] for m in fm])),
                "fpr_05_mean": float(np.mean([m["fpr_05"] for m in fm])),
                "fa_per_h_05_mean": float(np.mean([m["fa_per_h_05"] for m in fm])),
                "fpr_90_mean": float(np.mean([m["fpr_90"] for m in fm])),
            }

    # Format clean markdown summary
    md = [f"## Q1 Closer 3B Summary — `{mode}` (T mean = {np.mean(temps):.3f})", ""]
    if "v1_env_last_epoch" in summary:
        le = summary["v1_env_last_epoch"]
        md.append(f"- **v1.1.2 Env (last_epoch diagnostic):** AP `{100*le['env_ap']['mean']:.2f} ± {100*le['env_ap']['sd']:.2f}%`, "
                  f"ECE `{100*le['env_ece']['mean']:.2f}%`")
    for tag in ("raw", "temp_scaled"):
        e = summary[f"v1_env_{tag}"]
        md.append(f"- **v1.1.2 Env ({tag}):** AP `{100*e['env_ap']['mean']:.2f} ± {100*e['env_ap']['sd']:.2f}%`, "
                  f"HMM-6 AP `{100*e['hmm6_ap']['mean']:.2f}%`, ECE `{100*e['env_ece']['mean']:.2f}%`, "
                  f"EM |err| `{100*e['em_share_err']['mean']:.1f} pp`, FA/h `{e['fa_h_05']['mean']:.1f} -> {e['fa_h_em']['mean']:.1f}`")
        a3 = summary[f"asdb3k_{tag}"]
        for sl in ("all_postv1", "mic1_temporal", "mic2_pdm_hardware", "loc345_unseen_sites", "unseen_airframes"):
            r = a3[sl]
            md.append(f"  - **3K {sl} ({tag}):** Clip AP `{100*r['clip_ap']['mean']:.2f}%`, Raw ECE `{100*r['raw_win_ece']['mean']:.2f}%`, "
                      f"EM |err| `{100*r['em_share_abs_err']['mean']:.1f} pp`, FPR@0.5/EM `{100*r['op_05']['fpr']['mean']:.1f}/{100*r['op_em']['fpr']['mean']:.1f}%`")
        if f"esc50_{tag}" in summary:
            es = summary[f"esc50_{tag}"]["airplane_2pct"]
            md.append(f"  - **ESC-50 2% ({tag}):** AP `{100*es['ap']['mean']:.2f}%`, ECE `{100*es['raw_ece']['mean']:.2f}% -> EM {100*es['em_ece']['mean']:.2f}%`, "
                      f"EM share `{100*es['em_share_est']['mean']:.1f}%` (|err| `{100*es['em_share_abs_err']['mean']:.1f} pp`)")
        if f"us8k_{tag}" in summary:
            u = summary[f"us8k_{tag}"]
            md.append(f"  - **US8K 0% ({tag}):** FPR@0.5 `{100*u['fpr_05_mean']:.2f}%` (`{u['fa_per_h_05_mean']:.1f}` FA/h)")

    (out_dir / f"q1_3b_{mode}_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"q1_3b_{mode}_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return summary


def run_smoke_test(args) -> int:
    """Real-hardware (<60 s) pre-flight gate exercising ALL 5 training modes + FP16 AMP + LP-FT + VRAM swap."""
    import torch
    import torch.nn.functional as Fn
    from metaast.fbank import logmel

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[smoke_test] Starting zero-tolerance pre-flight gate on {dev}...", flush=True)
    rng = np.random.default_rng(0)
    synth_waves = [rng.normal(0.0, 0.05, SEG_SAMPLES).astype(np.float32) for _ in range(4)]
    aug_waves = [apply_mic_tilt_aug(w, rng, p_apply=1.0) for w in synth_waves]
    assert all(np.all(np.isfinite(w)) and len(w) == SEG_SAMPLES for w in aug_waves)

    # 1. Verify eval_q1_3a mathematical invariants (DC-removed PSD, disjoint SNR split, additive stream, ZS EM skip)
    dc_sig = synth_waves[0] + 0.5
    _, pdb_clean, st_clean = q3a.welch_psd_audible(synth_waves[0])
    _, pdb_dc, st_dc = q3a.welch_psd_audible(dc_sig)
    assert np.allclose(pdb_clean[1:], pdb_dc[1:], atol=1e-3), "DC offset leaked into audible PSD!"
    assert abs(st_clean["band_60_500hz"] + st_clean["band_500_2000hz"] + st_clean["band_2000_7500hz"] - 1.0) < 1e-5
    p_idx, n_idx, neg_idx = q3a.split_disjoint_bg_for_snr(n_bg=350, n_pos=99, neg_per_pos=4, seed=42)
    assert set(n_idx.tolist()).isdisjoint(set(neg_idx.tolist())) and len(neg_idx) == 4 * len(p_idx)
    zs_m = q3a.binary_eval_metrics(np.array([1, 1, 0, 0, 0, 0]), np.array([0.8, 0.7, 0.1, 0.2, 0.05, 0.02]), is_zeroshot=True)
    assert zs_m["em_ece"] is None and zs_m["op_em"] is None
    print("[smoke_test] 1/6 eval_q1_3a invariants OK", flush=True)

    # 2. Verify every model family: LP freeze (ALL params + BN buffers), FT unfreeze + FP16 AMP backward + step,
    #    production-batch VRAM probe on CUDA, and 1-at-a-time GPU eval swap.
    modes_to_test = [
        ("cnn_16k_fair", lambda: build_cnn_16k(dev), False, True, False, 32),
        ("ft_efficientat", lambda: build_ft_efficientat(args.efficientat_repo, dev), False, False, False, args.bs_eff),
        ("ft_efficientat_mictilt", lambda: build_ft_efficientat(args.efficientat_repo, dev), False, False, True, args.bs_eff),
        ("ft_ast_plain", lambda: build_ft_ast(dev), True, False, True, args.bs_ast),
        ("ft_ast_mictilt", lambda: build_ft_ast(dev), True, False, True, args.bs_ast),
        ("ft_passt", lambda: build_ft_passt(dev), False, False, False, args.bs_passt),
    ]
    if getattr(args, "smoke_mode", "all") != "all":
        modes_to_test = [m for m in modes_to_test if m[0] == args.smoke_mode]
        assert modes_to_test, f"Unknown --smoke_mode {args.smoke_mode!r}"
    yb = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
    total_checks = 1 + len(modes_to_test)
    for idx, (mname, builder, use_ast, use_mfcc, use_lpft, prod_bs) in enumerate(modes_to_test, start=2):
        use_amp = (dev.type == "cuda" and not use_mfcc and mname != "ft_passt")
        print(f"[smoke_test] {idx}/{total_checks} Testing {mname} (LP-FT={use_lpft}, prod_bs={prod_bs}, AMP={use_amp})...", flush=True)
        model = builder()
        opt = torch.optim.AdamW([
            {"params": model.backbone_params(), "lr": 1e-5},
            {"params": model.head_params(), "lr": 1e-3},
        ], weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        tracker = LPFTCheckpointTracker(lp_epochs=(1 if use_lpft else 0), patience=2)

        # LP step (if applicable): verify ALL backbone params AND all BN running buffers stay frozen, and tracker ignores 1.0 LP AP
        if use_lpft:
            for p in model.backbone_params():
                p.requires_grad = False
            model.set_train_mode(freeze_bb=True)
            bb_before = [p.detach().cpu().clone() for p in model.backbone_params()]
            bn_before = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if any(tok in k for tok in ("running_mean", "running_var", "num_batches_tracked"))
            }
            opt.param_groups[0]["lr"] = 0.0
            opt.zero_grad(set_to_none=True)
            if use_ast:
                xb = torch.stack([logmel(w) for w in aug_waves]).to(dev)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = Fn.binary_cross_entropy_with_logits(model.forward_fbank(xb), yb)
            else:
                xb = torch.as_tensor(np.stack(aug_waves), dtype=torch.float32, device=dev)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = Fn.binary_cross_entropy_with_logits(model(xb), yb)
            assert torch.isfinite(loss), f"{mname} LP loss non-finite!"
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            for b0, p in zip(bb_before, model.backbone_params()):
                assert torch.equal(b0, p.detach().cpu()), f"{mname} backbone param mutated during LP freeze!"
            for k, v0 in bn_before.items():
                assert torch.equal(v0, model.state_dict()[k].detach().cpu()), f"{mname} BN buffer {k} mutated during LP freeze!"
            tracker.update(0, 1.0, lambda: {"dummy": 0}, np.zeros(4))
            assert tracker.best_state is None and tracker.best_ep == -1, f"{mname} tracker locked onto LP epoch!"

        # FT step: unfreeze everything, verify finite loss & ALL head grads + substantial finite backbone grads
        for p in model.backbone_params():
            p.requires_grad = True
        if hasattr(model, "set_train_mode"):
            model.set_train_mode(freeze_bb=False)
        else:
            model.train()
        opt.param_groups[0]["lr"] = 1e-5
        opt.zero_grad(set_to_none=True)
        # On CUDA, exercise full production batch size to prove zero OOM on real T4 VRAM!
        n_step = prod_bs if (dev.type == "cuda" and not use_mfcc) else 4
        step_waves = [aug_waves[k % len(aug_waves)] for k in range(n_step)]
        yb_step = torch.tensor([float(k % 2) for k in range(n_step)], dtype=torch.float32, device=dev)
        if use_ast:
            xb = torch.stack([logmel(w) for w in step_waves]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = model.forward_fbank(xb)
                loss = Fn.binary_cross_entropy_with_logits(lg, yb_step)
        elif use_mfcc:
            xb = torch.as_tensor(model.extract_batch(synth_waves), dtype=torch.float32, device=dev)
            lg = model.forward_mfcc(xb)
            loss = Fn.binary_cross_entropy_with_logits(lg, yb)
        else:
            xb = torch.as_tensor(np.stack(step_waves), dtype=torch.float32, device=dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = model(xb)
                loss = Fn.binary_cross_entropy_with_logits(lg, yb_step)
        assert torch.isfinite(loss), f"{mname} FT loss non-finite!"
        # Verify finite gradients BEFORE optimizer step, then step and verify weights update
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        bad_head = [(i, p.grad is None, None if p.grad is None else bool(torch.isfinite(p.grad).all()))
                    for i, p in enumerate(model.head_params())
                    if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not bad_head, f"{mname} bad head grads: {bad_head}"
        bb_params = model.backbone_params()
        bb_with_grad = [p for p in bb_params if p.grad is not None]
        assert len(bb_with_grad) >= max(1, int(0.5 * len(bb_params))), (
            f"{mname} backbone graph detached ({len(bb_with_grad)}/{len(bb_params)} params received grads)"
        )
        assert all(torch.isfinite(p.grad).all() for p in bb_with_grad), f"{mname} non-finite backbone grad"
        assert any(float(p.grad.abs().sum()) > 0.0 for p in bb_with_grad), f"{mname} all-zero backbone grads"
        head_before = [p.detach().cpu().clone() for p in model.head_params()]
        if use_amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        assert any(not torch.equal(h0, p.detach().cpu()) for h0, p in zip(head_before, model.head_params())), (
            f"{mname} head weights did not update after optimizer step!"
        )
        ft_ep = 1 if use_lpft else 0
        tracker.update(ft_ep, 0.85, lambda: {"ok": 1}, np.zeros(4))
        assert tracker.best_ep == ft_ep and tracker.best_state is not None

        # Eval swap test: move 2 independent copies to CPU, run score_waves_5fold 1-at-a-time on GPU
        import copy
        model.cpu().eval()
        m_copy = copy.deepcopy(model).cpu().eval()
        raw_p, ts_p = score_waves_5fold([model, m_copy], [1.0, 1.5], synth_waves, use_ast, dev, bs=4)
        assert raw_p.shape == (2, 4) and ts_p.shape == (2, 4)
        assert np.all(np.isfinite(raw_p)) and np.all((raw_p >= 0.0) & (raw_p <= 1.0))
        if dev.type == "cuda":
            assert next(model.parameters()).device.type == "cpu", f"{mname} stayed on GPU after score_waves_5fold!"
        del model, m_copy, opt, scaler
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[smoke_test]   {mname} PASSED", flush=True)

    tested_names = [m[0] for m in modes_to_test]
    print(f"[smoke_test] PASSED ({len(tested_names)} mode(s) verified: {tested_names})", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke_test", action="store_true",
                    help="Run <60s real-GPU pre-flight smoke gate across all 5 architectures and exit")
    ap.add_argument("--smoke_mode", default="all",
                    help="Restrict --smoke_test to a single mode (e.g. ft_passt) or 'all'")
    ap.add_argument("--mode", default="",
                    choices=["", "temp_scale_ast", "ft_efficientat", "ft_passt", "ft_ast_plain", "ft_ast_mictilt",
                             "ft_efficientat_mictilt", "cnn_16k_fair"])
    ap.add_argument("--folds", default="1,2,3,4,5", help="Comma-separated fold IDs (1..5), e.g. '1' for single-fold job")
    ap.add_argument("--fixed_epochs", action="store_true",
                    help="Disable early stopping so matched plain vs tilt arms receive identical update budgets")
    ap.add_argument("--v1_meta", default="")
    ap.add_argument("--v1_wav_dir", default="")
    ap.add_argument("--v1_data_dir", default="")
    ap.add_argument("--meta3k", default="")
    ap.add_argument("--tar_dir", default="")
    ap.add_argument("--esc50_dir", default="", help="Optional local ESC-50 dir (default: skipped; offline fail-fast if set)")
    ap.add_argument("--us8k_dir", default="", help="Optional local UrbanSound8K dir (default: skipped; fail-fast if set)")
    ap.add_argument("--allow_download", action="store_true",
                    help="Explicitly allow downloading ESC-50 if --esc50_dir is set and empty")
    ap.add_argument("--ast_glob", default="", help="Required only for temp_scale_ast")
    ap.add_argument("--efficientat_repo", default="/tmp/EfficientAT")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs_ast", type=int, default=18)
    ap.add_argument("--epochs_eff", type=int, default=25)
    ap.add_argument("--epochs_passt", type=int, default=14)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--bs_ast", type=int, default=16)
    ap.add_argument("--bs_eff", type=int, default=16)
    ap.add_argument("--bs_passt", type=int, default=8)
    ap.add_argument("--eval_bs", type=int, default=0, help="0 = auto (32 for ft_passt, 64 otherwise)")
    ap.add_argument("--save_weights_dir", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if args.smoke_test:
        return run_smoke_test(args)

    for req in ("mode", "v1_meta", "v1_wav_dir", "v1_data_dir", "meta3k", "tar_dir", "out"):
        if not getattr(args, req):
            ap.error(f"--{req} is required unless --smoke_test is set")

    try:
        folds_list = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    except ValueError:
        ap.error(f"Invalid --folds {args.folds!r}; expected comma-separated integers in 1..5")
    if not folds_list or any(f not in (1, 2, 3, 4, 5) for f in folds_list) or len(set(folds_list)) != len(folds_list):
        ap.error(f"Invalid --folds {args.folds!r}; expected unique subset of 1..5")
    # Canonical ascending order ensures exact alignment with sorted checkpoint loaders and exported fold IDs
    folds_list = sorted(folds_list)
    args.folds_list = folds_list

    if args.eval_bs <= 0:
        args.eval_bs = 32 if args.mode == "ft_passt" else 64

    # Fail-fast before GPU compute if optional external datasets were explicitly requested but are missing
    if args.esc50_dir:
        q3a.ensure_esc50(Path(args.esc50_dir), allow_download=bool(args.allow_download))
    if args.us8k_dir:
        us_p = Path(args.us8k_dir)
        if not us_p.exists() or not list(us_p.rglob("UrbanSound8K.csv")):
            raise FileNotFoundError(f"Requested --us8k_dir={args.us8k_dir!r} does not contain UrbanSound8K.csv")

    import torch
    from metaast.data import AudioStore, fold_split, load_meta
    from metaast.fbank import logmel
    from metaast.models import MetaAST, build_ast

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    v1_meta = load_meta(args.v1_meta)
    store = AudioStore(args.v1_wav_dir)

    models, temps, fold_infos = [], [], []
    use_ast = args.mode in ("temp_scale_ast", "ft_ast_plain", "ft_ast_mictilt")

    if args.mode == "temp_scale_ast":
        ckpt_map = dict(q3a.parse_fold_checkpoints(args.ast_glob))
        missing_f = [fi for fi in folds_list if fi not in ckpt_map]
        if missing_f:
            raise FileNotFoundError(f"Missing checkpoints for fold(s) {missing_f} matching {args.ast_glob!r}")
        for fi in folds_list:
            cp = ckpt_map[fi]
            core = MetaAST(build_ast(pretrained=None, max_length=512))
            sd = torch.load(cp, map_location="cpu", weights_only=True)
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
            core.load_state_dict(sd, strict=True)

            class _Wrap(torch.nn.Module):
                def __init__(self, c):
                    super().__init__()
                    self.core = c
                def forward_fbank(self, x):
                    return self.core(x)["logit"]

            m = _Wrap(core).to(dev).eval()
            _, va_df, _ = fold_split(v1_meta, fi)
            va_wins, va_y = [], []
            for fn, yv in zip(va_df[F.FILENAME].astype(str), va_df["y"].astype(int)):
                w = store.load(fn)
                for s in window_starts(len(w), seg_len=SEG_SAMPLES, hop=int(2.5 * SR)):
                    va_wins.append(w[s:s + SEG_SAMPLES].astype(np.float32))
                    va_y.append(int(yv))
            lgs = []
            with torch.no_grad():
                for i in range(0, len(va_wins), args.eval_bs):
                    xb = torch.stack([logmel(w) for w in va_wins[i:i + args.eval_bs]]).to(dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                        lgs.append(m.forward_fbank(xb).float().cpu().numpy())
            T = fit_balanced_temperature(np.concatenate(lgs), np.asarray(va_y))
            print(f"[temp_scale_ast f{fi}] fitted source validation T = {T:.3f}", flush=True)
            if dev.type == "cuda":
                m.cpu()
                torch.cuda.empty_cache()
            models.append(m); temps.append(T); fold_infos.append({"fold": fi, "ckpt": Path(cp).name, "temp_T": T})
    elif args.mode == "cnn_16k_fair":
        for fi in folds_list:
            m, T, info = train_cnn_16k_fold(fi, args.seed, v1_meta, store, dev)
            if args.save_weights_dir:
                wdir = Path(args.save_weights_dir)
                wdir.mkdir(parents=True, exist_ok=True)
                torch.save(m.state_dict(), wdir / f"cnn_16k_fair_f{fi}_s{args.seed}.pt")
            if dev.type == "cuda":
                m.cpu()
                torch.cuda.empty_cache()
            models.append(m); temps.append(T); fold_infos.append(info)
    else:
        for fi in folds_list:
            m, T, info = train_one_fold(args.mode, fi, args.seed, v1_meta, store, args, dev)
            if args.save_weights_dir:
                wdir = Path(args.save_weights_dir)
                wdir.mkdir(parents=True, exist_ok=True)
                # Keep small EfficientAT (~19.5 MB) and all floating BN/mel/norm buffers in FP32; preserve integer buffers
                keep_fp32_all = args.mode.startswith("ft_efficientat")
                fp32_tokens = ("running_mean", "running_var", "mel.", "norm")
                sd_save = {}
                for k, v in m.state_dict().items():
                    vc = v.detach().cpu()
                    if not vc.is_floating_point():
                        sd_save[k] = vc
                    elif keep_fp32_all or any(tok in k for tok in fp32_tokens):
                        sd_save[k] = vc.float()
                    else:
                        sd_save[k] = vc.half()
                torch.save(sd_save, wdir / f"{args.mode}_f{fi}_s{args.seed}.pt")
            if dev.type == "cuda":
                m.cpu()
                torch.cuda.empty_cache()
            models.append(m); temps.append(T); fold_infos.append(info)

    # Fit strictly disjoint source-only Temperature + Platt calibrators on held-out CV fold te_df
    # (strictly disjoint from BOTH train sessions tr_df AND model-selection sessions va_df) for external targets.
    from metaast import calibration_fit as cal_mod

    disjoint_calibrators = {}
    grp_col = F.SESSION if F.SESSION in v1_meta.columns else F.FILENAME
    for m_obj, fid in zip(models, folds_list):
        tr_df_f, va_df_f, te_df_f = fold_split(v1_meta, fid)
        te_wins, te_y, te_grps = [], [], []
        for fn, yv, gv in zip(te_df_f[F.FILENAME].astype(str), te_df_f["y"].astype(int), te_df_f[grp_col].astype(str)):
            w = store.load(fn)
            for s in window_starts(len(w), seg_len=SEG_SAMPLES, hop=int(2.5 * SR)):
                te_wins.append(w[s:s + SEG_SAMPLES].astype(np.float32))
                te_y.append(int(yv))
                te_grps.append(gv)
        _, _, te_lg = score_waves_5fold([m_obj], [1.0], te_wins, use_ast, dev, bs=args.eval_bs, return_logits=True)
        cal_params = cal_mod.fit_source_calibrators(
            te_lg[0],
            np.asarray(te_y, dtype=int),
            te_grps,
            train_groups=set(tr_df_f[grp_col].astype(str)),
            selection_groups=set(va_df_f[grp_col].astype(str)),
        )
        cal_params["fold"] = int(fid)
        cal_params["calibration_split"] = "heldout_source_cv_fold"
        disjoint_calibrators[f"fold_{fid}"] = cal_params
    cal_mod.save_calibrator(disjoint_calibrators, out_dir / f"q1_3b_{args.mode}_calibrators.json")

    (out_dir / f"q1_3b_{args.mode}_folds.json").write_text(json.dumps(fold_infos, indent=2))
    evaluate_all_suites(args.mode, models, temps, use_ast, args, dev, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
