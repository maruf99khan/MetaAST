import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from deploy_threshold import em_prior_threshold, gmm_threshold, metrics, otsu_threshold  # noqa: E402


def _scores(prior, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prior).astype(int)
    x = np.where(y == 1, rng.normal(1.5, 1, n), rng.normal(-1.5, 1, n))
    # exact posterior for equal priors: logit = 2 * mu * x / sigma^2 = 3x (calibrated source model)
    return y, 1 / (1 + np.exp(-3 * x))


def test_em_recovers_shifted_prior():
    # calibrated for prior 0.5 (equal-variance logits symmetric around 0), target prior 0.15
    y, p = _scores(0.15)
    thr, t = em_prior_threshold(p, 0.5)
    assert abs(t - y.mean()) < 0.03
    assert 0.5 < thr < 1


def test_unsupervised_thresholds_separate_two_modes():
    y, p = _scores(0.2, seed=1)
    for thr in (gmm_threshold(p), otsu_threshold(p)):
        m = metrics(y, p, thr)
        assert m["fpr"] < 0.15 and m["fnr"] < 0.15  # Bayes error ~7 % at this overlap


def test_metrics_false_alarms_per_hour():
    y = np.array([0] * 720)  # 720 x 5 s = 1 h
    p = np.zeros(720)
    p[:10] = 0.9
    assert metrics(y, p, 0.5)["fa_per_h"] == 10


def test_hmm_smooths_isolated_false_alarm():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from metaast.adapt import hmm_posterior

    p = np.full(200, 0.02)
    p[50] = 0.9            # one isolated spike: should be suppressed
    p[100:110] = 0.95      # a 50-s event: should survive
    q, pi = hmm_posterior(p, site_prior=0.05)
    assert q[50] < 0.5 and q[100:110].min() > 0.5 and q[:40].max() < 0.1
