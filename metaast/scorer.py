"""Authoritative versioned clip + window scorer, Brier/variance decompositions, and lossless prediction I/O.

Separates:
  * Ranking (AP, ROC-AUC)
  * Proper probability accuracy (Brier, NLL, equal-mass ECE at 10/15/20 bins)
  * Operating decisions (FPR, FNR, F1 at 0.5 and eligible EM)
  * Prevalence estimation (threshold counting CC, mean probability, eligible EM)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score

from metaast import adapt

EPS = 1e-6


def ece_equal_mass(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Permutation-stable equal-count ECE with deterministic tie-grouped bin assignment.

    Unlike unstable ``argsort`` on tied probabilities, identical score values share their mean
    label before quantile partitioning so row permutations produce identical ECE to machine precision.
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    if len(y) != len(p):
        raise ValueError(f"Length mismatch in ece_equal_mass: y={len(y)} vs p={len(p)}")
    if int(n_bins) <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins!r}")
    if len(y) == 0:
        return float("nan")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(p))):
        raise ValueError("Non-finite label or score passed to ece_equal_mass")

    # Collapse exact ties into weighted unique-score rows so row order NEVER affects bin boundaries
    uniq_p, inv = np.unique(p, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    mean_y = np.bincount(inv, weights=y) / counts
    # Expand each unique score uniformly using its tie-averaged mean_y (exact permutation invariance)
    p_sorted = np.repeat(uniq_p, counts.astype(int))
    y_sorted = np.repeat(mean_y, counts.astype(int))

    bins = np.array_split(np.arange(len(y_sorted)), min(int(n_bins), len(y_sorted)))
    err = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        err += (len(idx) / len(y_sorted)) * abs(float(p_sorted[idx].mean()) - float(y_sorted[idx].mean()))
    return float(err)


def score_binary_unit(
    y: np.ndarray,
    scores: np.ndarray,
    prior_src: float = adapt.SOURCE_PRIOR,
    is_zeroshot: bool = False,
    ece_bins_list: tuple[int, ...] = (10, 15, 20),
) -> dict:
    """Compute complete ranking, probability-accuracy, prevalence, and decision metrics on one unit (clip or window)."""
    y_in = np.asarray(y).reshape(-1)
    p_raw = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y_in) != len(p_raw):
        raise ValueError(f"Length mismatch: y={len(y_in)} vs scores={len(p_raw)}")
    if len(y_in) == 0:
        return {"valid": False, "n": 0, "reason": "empty"}
    if not (np.all(np.isfinite(y_in)) and np.all(np.isfinite(p_raw))):
        raise ValueError("Non-finite labels or scores detected")
    y = y_in.astype(int)
    if not np.array_equal(y_in, y) or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"score_binary_unit requires binary labels in {{0, 1}}, got {np.unique(y_in)}")
    if np.any(p_raw < 0.0) or np.any(p_raw > 1.0):
        raise ValueError("Scores passed to score_binary_unit must lie in [0, 1]")
    if not is_zeroshot and not (0.0 < float(prior_src) < 1.0):
        raise ValueError(f"prior_src must be strictly in (0, 1), got {prior_src!r}")

    p_clip = np.clip(p_raw, EPS, 1.0 - EPS)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    true_share = float(y.mean())
    both_classes = (n_pos > 0 and n_neg > 0)

    def _op(thr: float) -> dict:
        hat = p_clip >= thr
        pos = y == 1
        neg = y == 0
        return {
            "fpr": float((hat & neg).sum() / max(1, n_neg)),
            "fnr": float((~hat & pos).sum() / max(1, n_pos)),
            "f1": float(f1_score(y, hat, zero_division=0)),
        }

    cc_share = float((p_clip >= 0.5).mean())
    mean_p_share = float(p_raw.mean())
    out = {
        "valid": True,
        "n": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "true_share": true_share,
        "is_zeroshot": bool(is_zeroshot),
        "ap": float(average_precision_score(y, p_clip)) if both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y, p_clip)) if both_classes else float("nan"),
        "brier": float(np.mean((p_raw - y) ** 2)),
        "nll": float(log_loss(y, p_clip, labels=[0, 1])),
        "ece": ece_equal_mass(y, p_raw, n_bins=15),
        "ece_by_bins": {str(b): ece_equal_mass(y, p_raw, n_bins=b) for b in ece_bins_list},
        "cc_share_est": cc_share,
        "cc_share_abs_err": abs(cc_share - true_share),
        "mean_p_share_est": mean_p_share,
        "mean_p_share_abs_err": abs(mean_p_share - true_share),
        "op_05": _op(0.5),
    }
    if is_zeroshot:
        out.update({
            "em_eligible": False,
            "em_skipped_reason": "zeroshot_audioset_prior_not_05",
            "em_share_est": None,
            "em_share_abs_err": None,
            "em_thr": None,
            "em_ece": None,
            "em_brier": None,
            "op_em": None,
        })
    else:
        thr_em, pi_em = adapt.em_prior(p_clip, prior_src=prior_src)
        num = (pi_em / prior_src) * p_clip
        den = num + ((1.0 - pi_em) / (1.0 - prior_src)) * (1.0 - p_clip)
        p_em = np.clip(num / den, EPS, 1.0 - EPS)
        out.update({
            "em_eligible": True,
            "em_skipped_reason": None,
            "em_share_est": float(pi_em),
            "em_share_abs_err": abs(float(pi_em) - true_share),
            "em_thr": float(thr_em),
            "em_ece": ece_equal_mass(y, p_em, n_bins=15),
            "em_brier": float(np.mean((p_em - y) ** 2)),
            "op_em": _op(thr_em),
        })
    return out


def standardized_brier_decomposition(
    y1: np.ndarray,
    s1: np.ndarray,
    y2: np.ndarray,
    s2: np.ndarray,
    ref_shares: tuple[float, ...] = (0.05, 0.20, 0.32, 0.50),
    zero_tol: float = 1e-12,
) -> dict:
    """Decompose Group-2 minus Group-1 Brier score into negative-class and positive-class contributions.

    For each reference positive share ``p``:
      delta_brier(p) = (1 - p) * (E2[s^2 | y=0] - E1[s^2 | y=0]) + p * (E2[(1-s)^2 | y=1] - E1[(1-s)^2 | y=1]).
    When ``abs(delta_brier) <= zero_tol``, ``bg_fraction`` is returned as ``None`` (undefined).
    """
    y1_in, s1 = np.asarray(y1).reshape(-1), np.asarray(s1, dtype=np.float64).reshape(-1)
    y2_in, s2 = np.asarray(y2).reshape(-1), np.asarray(s2, dtype=np.float64).reshape(-1)
    if len(y1_in) != len(s1) or len(y2_in) != len(s2):
        raise ValueError("Length mismatch between labels and scores in standardized_brier_decomposition")
    if not (np.all(np.isfinite(y1_in)) and np.all(np.isfinite(y2_in)) and np.all(np.isfinite(s1)) and np.all(np.isfinite(s2))):
        raise ValueError("Non-finite labels or scores in standardized_brier_decomposition")
    y1, y2 = y1_in.astype(int), y2_in.astype(int)
    if (not np.array_equal(y1_in, y1)) or (not np.array_equal(y2_in, y2)) or (not set(np.unique(y1)).issubset({0, 1})) or (not set(np.unique(y2)).issubset({0, 1})):
        raise ValueError("standardized_brier_decomposition requires binary labels in {0, 1}")
    if (y1 == 0).sum() == 0 or (y1 == 1).sum() == 0 or (y2 == 0).sum() == 0 or (y2 == 1).sum() == 0:
        raise ValueError("Both groups must contain positive and negative items for standardized_brier_decomposition")
    mse_neg_1 = float(np.mean(s1[y1 == 0] ** 2))
    mse_neg_2 = float(np.mean(s2[y2 == 0] ** 2))
    mse_pos_1 = float(np.mean((1.0 - s1[y1 == 1]) ** 2))
    mse_pos_2 = float(np.mean((1.0 - s2[y2 == 1]) ** 2))
    d_neg = mse_neg_2 - mse_neg_1
    d_pos = mse_pos_2 - mse_pos_1

    by_share = {}
    for p in ref_shares:
        bg_term = (1.0 - p) * d_neg
        ac_term = p * d_pos
        total = bg_term + ac_term
        bg_frac = None if abs(total) <= zero_tol else float(bg_term / total)
        by_share[f"{p:.2f}"] = {
            "ref_pos_share": float(p),
            "bg_term": float(bg_term),
            "ac_term": float(ac_term),
            "signed_gap": float(total),
            "bg_fraction": bg_frac,
        }
    return {
        "raw_brier_g1": float(np.mean((s1 - y1) ** 2)),
        "raw_brier_g2": float(np.mean((s2 - y2) ** 2)),
        "raw_brier_gap": float(np.mean((s2 - y2) ** 2) - np.mean((s1 - y1) ** 2)),
        "mse_neg_g1": mse_neg_1,
        "mse_neg_g2": mse_neg_2,
        "mse_pos_g1": mse_pos_1,
        "mse_pos_g2": mse_pos_2,
        "delta_mse_neg": float(d_neg),
        "delta_mse_pos": float(d_pos),
        "by_ref_share": by_share,
    }


def interfit_variance_decomposition(y: np.ndarray, scores_k_by_n: np.ndarray) -> dict:
    """Exact bias-variance Brier identity across K fitted models on the same N items:

    mean_k(mean_n((s_{k,n} - y_n)^2)) == mean_n((mean_k(s_{k,n}) - y_n)^2) + mean_n(var_pop_k(s_{k,n})).
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    S = np.asarray(scores_k_by_n, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] == 0 or S.shape[1] == 0 or S.shape[1] != len(y):
        raise ValueError(f"Expected non-empty scores shape (K, {len(y)}), got {S.shape}")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(S))):
        raise ValueError("Non-finite values in interfit_variance_decomposition")
    mean_s = S.mean(axis=0)
    mean_individual_brier = float(np.mean((S - y[None, :]) ** 2))
    ensemble_brier = float(np.mean((mean_s - y) ** 2))
    mean_pop_variance = float(np.mean(np.var(S, axis=0, ddof=0)))
    residual = abs(mean_individual_brier - (ensemble_brier + mean_pop_variance))
    if residual >= 1e-12:
        raise RuntimeError(f"Brier variance identity residual too large: {residual}")
    return {
        "n_models": int(S.shape[0]),
        "n_items": int(S.shape[1]),
        "mean_individual_brier": mean_individual_brier,
        "ensemble_mean_brier": ensemble_brier,
        "mean_interfit_variance": mean_pop_variance,
        "identity_residual": float(residual),
    }


def save_keyed_predictions(df: pd.DataFrame, path: Path | str) -> Path:
    """Save lossless float64 keyed predictions sorted deterministically by key columns."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    key_cols = [c for c in ("filename", "window_start", "fold", "seed") if c in df.columns]
    out_df = df.sort_values(key_cols, kind="mergesort").reset_index(drop=True) if key_cols else df.copy()
    out_df.to_csv(p, index=False, float_format="%.17g")
    return p


def load_keyed_predictions(path: Path | str) -> pd.DataFrame:
    """Reload lossless float64 keyed predictions without float32 truncation."""
    return pd.read_csv(path, dtype={"filename": str})
