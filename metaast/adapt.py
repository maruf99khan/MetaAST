"""Label-free adaptation to a new recording site (paper contributions 1-3).

All functions here see only unlabeled scores of the target site plus source-side quantities (training prior).

* ``em_prior``: prior-shift EM (Saerens, Latinne & Decaestecker 2002) -> site aircraft share and decision threshold.
* ``hmm_posterior``: two-state HMM over the site's 5-s windows (background <-> aircraft). Emissions are the model's
  likelihood ratios (posterior odds divided by the training prior odds); transitions come from an assumed mean aircraft
  event length (default 6 windows = 30 s) and the EM site prior. Forward-backward gives a temporally smoothed posterior.
* ``pseudo_labels``: confident HMM posteriors of one site half, used as soft targets for self-training.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6
# Effective training prior of the scores. Every model is trained with a class-balanced loss (AST: BCE pos_weight =
# n_neg / n_pos; CNN: sklearn-style balanced weights), so its posteriors correspond to a 50 % aircraft prior, not to the
# 33 % clip share (625 / 1,895). Fixed 2026-12-13 (DECISIONS 23, from the paper gap audit).
SOURCE_PRIOR = 0.5
# Value used before the fix. The recorded stage-3 self-training runs (2026-12-11/12) built their HMM pseudo-labels with it.
LEGACY_SOURCE_PRIOR = 625 / 1895


def em_prior(p: np.ndarray, prior_src: float = SOURCE_PRIOR, iters: int = 200, tol: float = 1e-8) -> tuple[float, float]:
    """Returns (score threshold equivalent to adjusted posterior 0.5, estimated target prior)."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    s = float(np.clip(prior_src, EPS, 1 - EPS))
    t = s
    for _ in range(iters):
        a, b = (t / s) * p, ((1 - t) / (1 - s)) * (1 - p)
        t_new = float(np.mean(a / (a + b)))
        if abs(t_new - t) < tol:
            t = t_new
            break
        t = t_new
    t = float(np.clip(t, EPS, 1 - EPS))
    return 1.0 / (1.0 + (t / s) / ((1 - t) / (1 - s))), t


def hmm_posterior_diagnostics(
    p: np.ndarray,
    prior_src: float = SOURCE_PRIOR,
    event_windows: float = 6.0,
    site_prior: float | None = None,
    min_prior: float = 0.02,
    causal: bool = False,
) -> dict:
    """Two-state HMM posterior with full transition, saturation, clamp, and offline-vs-causal diagnostics.

    When ``causal=False`` (default), runs offline forward-backward smoothing P(z_t=1 | x_{1:T}).
    When ``causal=True``, runs strict forward-only filtering P(z_t=1 | x_{1:t}) with zero lookahead.
    """
    p_raw = np.asarray(p, dtype=np.float64).reshape(-1)
    T = len(p_raw)
    if T == 0:
        raise ValueError("hmm_posterior_diagnostics requires at least one window score")
    if not np.all(np.isfinite(p_raw)):
        raise ValueError("Non-finite window scores passed to hmm_posterior_diagnostics")
    if not (0.0 < float(prior_src) < 1.0):
        raise ValueError(f"prior_src must be strictly in (0, 1), got {prior_src!r}")
    if not (0.0 < float(min_prior) < 0.5):
        raise ValueError(f"min_prior must be strictly in (0, 0.5), got {min_prior!r}")
    p = np.clip(p_raw, EPS, 1 - EPS)
    if causal and site_prior is None:
        # Strictly causal mode: never peek at future windows via full-recording EM!
        # Default to fixed source prior unless caller supplies an explicit past/LORO site_prior.
        raw_prior = float(prior_src)
        prior_source = "fixed_causal_default"
    elif site_prior is None:
        raw_prior = float(em_prior(p, prior_src)[1])
        prior_source = "offline_em"
    else:
        raw_prior = float(site_prior)
        prior_source = "explicit_site_prior"
    clamped_flag = bool(raw_prior < min_prior or raw_prior > 1.0 - min_prior)
    pi = float(np.clip(raw_prior, min_prior, 1 - min_prior))

    d_ac = max(float(event_windows), 1.0 + EPS)
    max_stat = d_ac / (d_ac + 1.0)  # e.g., 6/7 = 0.8571 when event_windows=6
    raw_bg_windows = d_ac * (1.0 - pi) / pi
    stationary_saturated = bool(raw_bg_windows < 1.0 + EPS)
    bg_windows = max(raw_bg_windows, 1.0 + EPS)

    stay_ac = 1.0 - 1.0 / d_ac
    stay_bg = 1.0 - 1.0 / bg_windows
    A = np.array([[stay_bg, 1.0 - stay_bg], [1.0 - stay_ac, stay_ac]], dtype=np.float64)
    p01, p10 = A[0, 1], A[1, 0]
    achieved_stationary = float(p01 / (p01 + p10))

    lr = (p / (1.0 - p)) / (prior_src / (1.0 - prior_src))
    e = np.stack([np.ones_like(lr), lr], 1)
    e /= e.sum(1, keepdims=True)
    f = np.zeros((T, 2), dtype=np.float64)
    f[0] = np.array([1.0 - pi, pi]) * e[0]
    f[0] /= f[0].sum()
    for t in range(1, T):
        f[t] = (f[t - 1] @ A) * e[t]
        f[t] /= f[t].sum()

    if causal:
        post = f[:, 1].copy()
    else:
        b = np.ones((T, 2), dtype=np.float64)
        for t in range(T - 2, -1, -1):
            b[t] = A @ (e[t + 1] * b[t + 1])
            b[t] /= b[t].sum()
        q = f * b
        post = q[:, 1] / q.sum(1)

    return {
        "posterior": post,
        "raw_prior": raw_prior,
        "clamped_prior": pi,
        "clamped_flag": clamped_flag,
        "max_stationary_prior": float(max_stat),
        "stationary_saturated": stationary_saturated,
        "achieved_stationary_prior": achieved_stationary,
        "transition_matrix": A,
        "causal": bool(causal),
        "prior_source": prior_source,
    }


def hmm_posterior(p: np.ndarray, prior_src: float = SOURCE_PRIOR, event_windows: float = 6.0,
                  site_prior: float | None = None, min_prior: float = 0.02) -> tuple[np.ndarray, float]:
    """Forward-backward posterior P(aircraft at window t | all windows of the site). Returns (posterior, site prior)."""
    diag = hmm_posterior_diagnostics(
        p, prior_src=prior_src, event_windows=event_windows,
        site_prior=site_prior, min_prior=min_prior, causal=False,
    )
    return diag["posterior"], diag["clamped_prior"]


def bbse_prior(
    p_target: np.ndarray,
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Black-Box Shift Estimation (Lipton et al. 2018) on binary classifier predictions.

    Estimates target positive prevalence by inverting the confusion matrix C_{ij} = P_src(y_hat=i, y=j)
    fitted strictly on disjoint labeled source calibration data ``(y_cal, p_cal)``.
    Reports condition number and infeasibility explicitly without silently clipping raw estimates.
    """
    yt = np.asarray(y_cal).reshape(-1)
    pc = np.asarray(p_cal, dtype=np.float64).reshape(-1)
    pt = np.asarray(p_target, dtype=np.float64).reshape(-1)
    if len(yt) != len(pc):
        raise ValueError(f"BBSE length mismatch: len(y_cal)={len(yt)} != len(p_cal)={len(pc)}")
    if len(pt) == 0:
        raise ValueError("BBSE requires at least one target prediction in p_target")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(pc)) and np.all(np.isfinite(pt))):
        raise ValueError("Non-finite values passed to bbse_prior")
    yt_int = yt.astype(int)
    if not np.array_equal(yt, yt_int) or not set(np.unique(yt_int)).issubset({0, 1}):
        raise ValueError(f"BBSE requires binary y_cal in {{0, 1}}, got unique values {np.unique(yt)}")
    yt = yt_int
    hat_c = (pc >= threshold).astype(int)
    hat_t = (pt >= threshold).astype(int)

    n_cal = len(yt)
    if n_cal == 0 or (yt == 0).sum() == 0 or (yt == 1).sum() == 0:
        raise ValueError("BBSE requires both positive and negative source calibration samples")

    # Joint confusion matrix C[pred, true] = P_src(y_hat=pred, y=true)
    C = np.zeros((2, 2), dtype=np.float64)
    for i in (0, 1):
        for j in (0, 1):
            C[i, j] = float(((hat_c == i) & (yt == j)).mean())
    src_prior = np.array([float((yt == 0).mean()), float((yt == 1).mean())], dtype=np.float64)
    mu_t = np.array([float((hat_t == 0).mean()), float((hat_t == 1).mean())], dtype=np.float64)

    cond = float(np.linalg.cond(C))
    ill_conditioned = bool((not np.isfinite(cond)) or cond > 1e4)
    if ill_conditioned or abs(float(np.linalg.det(C))) < 1e-12:
        return {
            "raw_prior_pos": float("nan"),
            "clipped_prior_pos": float("nan"),
            "weights": [float("nan"), float("nan")],
            "cond_number": cond,
            "ill_conditioned": True,
            "infeasible": True,
        }
    w = np.linalg.solve(C, mu_t)
    pi_pos_raw = float(w[1] * src_prior[1])
    infeasible = bool((not np.isfinite(pi_pos_raw)) or pi_pos_raw < 0.0 or pi_pos_raw > 1.0 or np.any(~np.isfinite(w)) or np.any(w < 0.0))
    return {
        "raw_prior_pos": pi_pos_raw,
        "clipped_prior_pos": float(np.clip(pi_pos_raw, 0.0, 1.0)),
        "weights": [float(w[0]), float(w[1])],
        "cond_number": cond,
        "ill_conditioned": False,
        "infeasible": infeasible,
    }


def pseudo_labels(p: np.ndarray, conf: float = 0.9, **hmm_kw) -> tuple[np.ndarray, np.ndarray]:
    """Soft targets q and a keep-mask (q > conf or q < 1 - conf) for one contiguous stretch of a site."""
    q, _ = hmm_posterior(p, **hmm_kw)
    return q, (q > conf) | (q < 1 - conf)
