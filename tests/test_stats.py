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


def test_fnr_at_fpr_ties_use_one_rule():
    """Audit 2026-12-14: with tied scores at the cutoff, FPR and FNR must come from the same rule (score > thr)."""
    y = np.array([0] * 20 + [1] * 4)
    s = np.array([0.1] * 18 + [0.5, 0.5] + [0.5, 0.5, 0.9, 0.9])
    # 95th percentile of negatives ('higher') = 0.5; negatives above 0.5: none -> FPR 0 <= 5 %
    # positives at 0.5 are not above the cutoff -> 2 of 4 missed
    assert metrics.fnr_at_fpr(y, s, 0.05) == 0.5
    thr = np.quantile(s[y == 0], 0.95, method="higher")
    assert (s[y == 0] > thr).mean() <= 0.05


def test_probe_deploy_report_runs_on_synthetic_rows():
    import sys
    from pathlib import Path

    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import probe_deploy

    rows = [{"model": "m", "fold": k, "src_ece": 0.1, "env_ece": 0.03, "env_brier": 0.04, "env_ap": 0.95,
             "hmm6_ap": 0.97, "share_err": 0.03, "em_fpr": 0.01, "em_fnr": 0.16, "em_f1": 0.88, "em_fa_per_h": 5.0,
             "half_fpr": 0.02, "half_fnr": 0.1, "half_f1": 0.89, "half_fa_per_h": 13.0} for k in range(1, 6)]
    text = probe_deploy.report(pd.DataFrame(rows))
    assert "| m | 10.00 ± 0.00 | 3.00 ± 0.00 |" in text
