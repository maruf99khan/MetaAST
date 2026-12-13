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


def hmm_posterior(p: np.ndarray, prior_src: float = SOURCE_PRIOR, event_windows: float = 6.0,
                  site_prior: float | None = None, min_prior: float = 0.02) -> tuple[np.ndarray, float]:
    """Forward-backward posterior P(aircraft at window t | all windows of the site). Returns (posterior, site prior)."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    if site_prior is None:
        site_prior = em_prior(p, prior_src)[1]
    pi = float(np.clip(site_prior, min_prior, 1 - min_prior))
    lr = (p / (1 - p)) / (prior_src / (1 - prior_src))
    stay_ac = 1 - 1 / max(event_windows, 1.0 + EPS)
    bg_windows = max(event_windows * (1 - pi) / pi, 1.0 + EPS)
    stay_bg = 1 - 1 / bg_windows
    A = np.array([[stay_bg, 1 - stay_bg], [1 - stay_ac, stay_ac]])
    e = np.stack([np.ones_like(lr), lr], 1)
    e /= e.sum(1, keepdims=True)
    T = len(p)
    f, b = np.zeros((T, 2)), np.ones((T, 2))
    f[0] = np.array([1 - pi, pi]) * e[0]
    f[0] /= f[0].sum()
    for t in range(1, T):
        f[t] = (f[t - 1] @ A) * e[t]
        f[t] /= f[t].sum()
    for t in range(T - 2, -1, -1):
        b[t] = A @ (e[t + 1] * b[t + 1])
        b[t] /= b[t].sum()
    q = f * b
    return q[:, 1] / q.sum(1), pi


def pseudo_labels(p: np.ndarray, conf: float = 0.9, **hmm_kw) -> tuple[np.ndarray, np.ndarray]:
    """Soft targets q and a keep-mask (q > conf or q < 1 - conf) for one contiguous stretch of a site."""
    q, _ = hmm_posterior(p, **hmm_kw)
    return q, (q > conf) | (q < 1 - conf)
