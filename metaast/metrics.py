"""Detection metrics (proposal 6.2). Thresholds are always chosen on validation scores."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def average_precision(y, s) -> float:
    return float(average_precision_score(y, s))


def roc_auc(y, s) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def best_f1_threshold(y_val, s_val) -> float:
    """Threshold that maximises F1 on the validation fold."""
    p, r, t = precision_recall_curve(y_val, s_val)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[int(np.argmax(f1[:-1]))]) if len(t) else 0.5


def f1_fnr_at_threshold(y, s, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(s) >= thr).astype(int)
    pos = y == 1
    fnr = float((pred[pos] == 0).mean()) if pos.any() else float("nan")
    return {"macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)), "fnr": fnr}


def fnr_at_fpr(y, s, fpr: float = 0.05) -> float:
    """FNR at the threshold where the false-positive rate on these scores is at most `fpr`.

    Decision rule: a window is called aircraft when its score is strictly above `thr`. FPR = mean(neg > thr) <= fpr
    (the "higher" quantile guarantees this even with tied negative scores) and a positive is missed when its score is
    <= thr, so FPR and FNR come from the same rule. Ties at the cutoff are therefore counted as negative calls."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    neg, pos = s[y == 0], s[y == 1]
    if not len(neg) or not len(pos):
        return float("nan")
    thr = np.quantile(neg, 1 - fpr, method="higher")
    return float((pos <= thr).mean())


def summary(y, s, thr: float) -> dict:
    out = {"ap": average_precision(y, s), "roc_auc": roc_auc(y, s), "fnr_at_5fpr": fnr_at_fpr(y, s, 0.05)}
    out.update(f1_fnr_at_threshold(y, s, thr))
    return out
