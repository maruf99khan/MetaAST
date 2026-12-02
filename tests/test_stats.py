import numpy as np

from metaast import metrics, stats


def test_corrected_ttest_is_more_conservative_than_naive():
    rng = np.random.default_rng(0)
    d = rng.normal(0.01, 0.01, 15)
    res = stats.corrected_repeated_cv_ttest(d, n_train=950, n_test=320)
    naive_t = d.mean() / (d.std(ddof=1) / np.sqrt(15))
    assert abs(res["t"]) < abs(naive_t)
    assert res["df"] == 14 and 0 <= res["p"] <= 1


def test_holm_matches_hand_computation():
    adj = stats.holm([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_block_bootstrap_identical_models_ci_contains_zero():
    rng = np.random.default_rng(1)
    y = (rng.random(240) < 0.2).astype(int)
    s = rng.random(240) + y
    res = stats.block_bootstrap_ap_diff(y, s, s, n_boot=200)
    assert res["diff"] == 0 and res["ci95"][0] <= 0 <= res["ci95"][1]


def test_fnr_at_fpr():
    y = np.array([0] * 100 + [1] * 10)
    s = np.concatenate([np.linspace(0, 1, 100), np.full(10, 2.0)])
    assert metrics.fnr_at_fpr(y, s, 0.05) == 0.0
