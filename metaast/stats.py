"""Significance tests (proposal 6.3). Never Wilcoxon on 5 folds as the primary test."""
from __future__ import annotations

import numpy as np
from scipy import stats as st

from .metrics import average_precision


def corrected_repeated_cv_ttest(d, n_train: int, n_test: int, k: int = 5, r: int = 3) -> dict:
    """Nadeau & Bengio (2003) / Bouckaert & Frank (2004) corrected repeated-CV t-test.
    d: k*r paired differences (e.g. AP of model A minus model B per fold x seed)."""
    d = np.asarray(d, dtype=float)
    if d.size != k * r:
        raise ValueError(f"expected {k * r} differences, got {d.size}")
    var = d.var(ddof=1)
    denom = np.sqrt((1 / (k * r) + n_test / n_train) * var)
    t = d.mean() / denom if denom > 0 else np.inf * np.sign(d.mean())
    df = k * r - 1
    p = 2 * st.t.sf(abs(t), df)
    return {"mean_diff": float(d.mean()), "t": float(t), "df": df, "p": float(p)}


def corrected_ci(d, n_train: int, n_test: int, k: int = 5, r: int = 3, level: float = 0.90) -> dict:
    """Two-sided CI of the mean difference with the Nadeau-Bengio variance correction. A 90 % CI inside [-m, +m] is the
    TOST equivalence test at alpha 0.05 for margin m."""
    d = np.asarray(d, dtype=float)
    se = np.sqrt((1 / (k * r) + n_test / n_train) * d.var(ddof=1))
    q = st.t.ppf(0.5 + level / 2, k * r - 1)
    return {"mean": float(d.mean()), "lo": float(d.mean() - q * se), "hi": float(d.mean() + q * se), "level": level}


def _blocks(n: int, block: int, groups=None) -> list[np.ndarray]:
    """Index blocks of `block` consecutive segments; with groups (e.g. recording ids, time-ordered within), blocks never
    cross a group boundary."""
    if groups is None:
        return [np.arange(s, min(s + block, n)) for s in range(0, n, block)]
    groups = np.asarray(groups)
    out = []
    for g in dict.fromkeys(groups.tolist()):
        idx = np.flatnonzero(groups == g)
        out += [idx[s:s + block] for s in range(0, len(idx), block)]
    return out


def block_bootstrap_ap_diff(y, s_a, s_b, block: int = 12, n_boot: int = 10_000, seed: int = 0, groups=None) -> dict:
    """Paired block bootstrap of AP(a) - AP(b) on time-ordered segments (12 x 5 s = 1-minute blocks).
    groups: recording id per segment so that no block spans two recordings (review 2026-12-11)."""
    y, s_a, s_b = (np.asarray(v) for v in (y, s_a, s_b))
    n = len(y)
    blocks = _blocks(n, block, groups)
    n_blocks = len(blocks)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_blocks, n_blocks)
        idx = np.concatenate([blocks[i] for i in pick])
        if y[idx].min() == y[idx].max():
            diffs[b] = np.nan
            continue
        diffs[b] = average_precision(y[idx], s_a[idx]) - average_precision(y[idx], s_b[idx])
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {
        "diff": average_precision(y, s_a) - average_precision(y, s_b),
        "ci95": [float(lo), float(hi)],
        "n_boot": int(np.isfinite(diffs).sum()),
    }


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
