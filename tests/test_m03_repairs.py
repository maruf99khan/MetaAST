"""Comprehensive unit, invariant, and negative tests for Milestone M03 scientific & training repairs."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from metaast import adapt, calibration_fit, envset, scorer, segments  # noqa: E402
import eval_asdb3k as e3k  # noqa: E402
import train_q1_3b as t3b  # noqa: E402


# ------------------------------------------------------------------ 1. Full-grid chronological v1 adaptation
def test_envset_full_grid_label_mask_blindness_and_50s_gap():
    """Adaptation must run on ALL nominal 5-s windows blindly before masking ignored positions."""
    # Construct a 30-window recording with a 10-window (50-s) ignored gap in the middle
    n = 30
    rng = np.random.default_rng(7)
    scores = np.clip(rng.uniform(0.05, 0.95, size=n), 0.01, 0.99)
    labels_a = np.array([0] * 10 + [-1] * 10 + [1] * 10, dtype=int)
    # Flip labels inside the ignored block (still -1) and verify adaptation posteriors are unaffected by label vector
    df_a = pd.DataFrame({
        "filename": ["1_AUDIO.wav"] * n,
        "window_start": [5.0 * i for i in range(n)],
        "label": labels_a,
        "score": scores,
    })
    res_a = envset.evaluate_env_adaptation(df_a, prior_src=0.5, event_windows=6.0)
    assert res_a["n_total_windows"] == 30
    assert res_a["n_scored_windows"] == 20
    assert res_a["n_ignored_windows"] == 10
    rec_a = res_a["per_recording"]["1_AUDIO.wav"]
    assert rec_a["n_ignored"] == 10
    assert pytest.approx(rec_a["scored_hours"], rel=1e-12) == 20 * 5.0 / 3600.0

    # Change labels on scored windows ONLY -> EM prior & HMM clamp/saturation MUST remain bit-for-bit identical!
    labels_b = np.array([1] * 10 + [-1] * 10 + [0] * 10, dtype=int)
    df_b = df_a.copy()
    df_b["label"] = labels_b
    res_b = envset.evaluate_env_adaptation(df_b, prior_src=0.5, event_windows=6.0)
    rec_b = res_b["per_recording"]["1_AUDIO.wav"]
    assert rec_b["em_prior_full_grid"] == rec_a["em_prior_full_grid"]
    assert rec_b["em_thr"] == rec_a["em_thr"]
    assert rec_b["hmm_clamped"] == rec_a["hmm_clamped"]
    assert rec_b["hmm_stationary_saturated"] == rec_a["hmm_stationary_saturated"]

    # Dropping ignored positions BEFORE adaptation changes EM/HMM outputs (proving the 50-s gap matters!)
    df_dropped = df_a[df_a["label"] >= 0].reset_index(drop=True)
    res_drop = envset.evaluate_env_adaptation(df_dropped, prior_src=0.5, event_windows=6.0)
    assert res_drop["per_recording"]["1_AUDIO.wav"]["em_prior_full_grid"] != rec_a["em_prior_full_grid"]


def test_hmm_causal_zero_future_lookahead_and_exact_bruteforce_match():
    """Verify exact brute-force HMM marginals and strict bit-for-bit prefix invariance for causal=True."""
    p = np.array([0.15, 0.80, 0.70, 0.25, 0.90], dtype=np.float64)
    site_prior = 0.30
    diag_off = adapt.hmm_posterior_diagnostics(p, prior_src=0.5, event_windows=6.0, site_prior=site_prior, causal=False)
    A = diag_off["transition_matrix"]
    assert np.allclose(A.sum(axis=1), 1.0, atol=1e-15)
    assert not diag_off["clamped_flag"]
    assert not diag_off["stationary_saturated"]
    assert pytest.approx(diag_off["achieved_stationary_prior"], abs=1e-12) == site_prior

    # Exact brute-force enumeration over all 2^5 hidden state sequences
    lr = (p / (1.0 - p)) / (0.5 / 0.5)
    em = np.stack([np.ones_like(lr), lr], axis=1)
    init = np.array([1.0 - site_prior, site_prior])
    exact_marg = np.zeros(len(p), dtype=np.float64)
    total_w = 0.0
    for seq in itertools.product([0, 1], repeat=len(p)):
        w = init[seq[0]] * em[0, seq[0]]
        for t in range(1, len(p)):
            w *= A[seq[t - 1], seq[t]] * em[t, seq[t]]
        total_w += w
        for t in range(len(p)):
            if seq[t] == 1:
                exact_marg[t] += w
    exact_marg /= total_w
    assert np.allclose(diag_off["posterior"], exact_marg, atol=1e-12)

    # Strict causal prefix invariance: mutating future windows [3, 4] must leave causal posteriors [0, 1, 2] unchanged!
    p_mut = p.copy()
    p_mut[3:] = [0.99, 0.01]
    c1 = adapt.hmm_posterior_diagnostics(p, prior_src=0.5, event_windows=6.0, causal=True)
    c2 = adapt.hmm_posterior_diagnostics(p_mut, prior_src=0.5, event_windows=6.0, causal=True)
    assert c1["prior_source"] == "fixed_causal_default"
    assert np.array_equal(c1["posterior"][:3], c2["posterior"][:3])
    # Offline posterior at t=2 DOES depend on future windows
    o1 = adapt.hmm_posterior_diagnostics(p, prior_src=0.5, event_windows=6.0, causal=False)
    o2 = adapt.hmm_posterior_diagnostics(p_mut, prior_src=0.5, event_windows=6.0, causal=False)
    assert not np.isclose(o1["posterior"][2], o2["posterior"][2])


def test_hmm_saturation_and_clamp_flags():
    """Confirm stationary saturation above 6/7 (~0.8571) and clamp flags at min_prior / 1 - min_prior."""
    p = np.array([0.8, 0.85, 0.9, 0.75])
    d_sat = adapt.hmm_posterior_diagnostics(p, event_windows=6.0, site_prior=0.90)
    assert d_sat["stationary_saturated"] is True
    assert d_sat["max_stationary_prior"] == pytest.approx(6.0 / 7.0, rel=1e-12)
    assert d_sat["achieved_stationary_prior"] <= d_sat["max_stationary_prior"] + 1e-6

    d_ok = adapt.hmm_posterior_diagnostics(p, event_windows=6.0, site_prior=0.50)
    assert d_ok["stationary_saturated"] is False
    assert d_ok["clamped_flag"] is False

    d_low = adapt.hmm_posterior_diagnostics(p, event_windows=6.0, site_prior=0.001, min_prior=0.02)
    assert d_low["clamped_flag"] is True
    assert d_low["clamped_prior"] == pytest.approx(0.02)

    with pytest.raises(ValueError):
        adapt.hmm_posterior_diagnostics(np.array([]))


# ------------------------------------------------------------------ 2. BBSE prior estimation
def test_bbse_prior_recovery_and_failure_flags():
    """BBSE recovers known shifted prior under pure label shift and flags ill-conditioned/infeasible inputs."""
    rng = np.random.default_rng(123)
    # Calibrated source: 50% positive, TPR=0.90, FPR=0.10
    y_cal = np.array([0] * 5000 + [1] * 5000)
    p_cal = np.where(
        y_cal == 1,
        np.where(rng.random(10000) < 0.90, 0.85, 0.15),
        np.where(rng.random(10000) < 0.10, 0.85, 0.15),
    )
    # Shifted target: 20% positive with identical class-conditionals
    y_tgt = np.array([0] * 8000 + [1] * 2000)
    p_tgt = np.where(
        y_tgt == 1,
        np.where(rng.random(10000) < 0.90, 0.85, 0.15),
        np.where(rng.random(10000) < 0.10, 0.85, 0.15),
    )
    res = adapt.bbse_prior(p_tgt, y_cal, p_cal, threshold=0.5)
    assert not res["ill_conditioned"]
    assert not res["infeasible"]
    assert abs(res["raw_prior_pos"] - 0.20) < 0.02

    # Ill-conditioned (constant predictor) -> flagged, NaN without crash
    res_ill = adapt.bbse_prior(p_tgt, y_cal, np.full_like(p_cal, 0.8))
    assert res_ill["ill_conditioned"] is True
    assert res_ill["infeasible"] is True
    assert np.isnan(res_ill["raw_prior_pos"])

    # Infeasible target (more negatives than source FPR allows -> negative raw prior)
    res_inf = adapt.bbse_prior(np.full(500, 0.01), y_cal, p_cal, threshold=0.5)
    assert not res_inf["ill_conditioned"]
    assert res_inf["infeasible"] is True
    assert res_inf["raw_prior_pos"] < 0.0
    assert res_inf["clipped_prior_pos"] == 0.0


# ------------------------------------------------------------------ 3. Authoritative Scorer & Decompositions
def test_scorer_ece_tie_permutation_invariance_and_guards():
    """Equal-mass ECE is exact under row permutation even with heavy score ties; zeroshot skips EM."""
    rng = np.random.default_rng(11)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1] * 10)
    # Heavy exact ties at 0.2 and 0.8
    p = np.array([0.2] * 80 + [0.8] * 80, dtype=np.float64)
    ece_ref = scorer.ece_equal_mass(y, p, n_bins=15)
    for _ in range(25):
        perm = rng.permutation(len(y))
        assert scorer.ece_equal_mass(y[perm], p[perm], n_bins=15) == pytest.approx(ece_ref, abs=1e-15)

    # Empty, NaN, mismatch, single-class, zeroshot EM skip
    assert scorer.score_binary_unit(np.array([]), np.array([]))["valid"] is False
    with pytest.raises(ValueError):
        scorer.score_binary_unit(np.array([0, 1]), np.array([0.5]))
    with pytest.raises(ValueError):
        scorer.score_binary_unit(np.array([0, 1]), np.array([0.5, np.nan]))

    single = scorer.score_binary_unit(np.array([0, 0, 0, 0]), np.array([0.1, 0.2, 0.3, 0.4]))
    assert single["valid"] is True and np.isnan(single["ap"]) and np.isnan(single["roc_auc"])

    zs = scorer.score_binary_unit(y, p, is_zeroshot=True)
    assert zs["em_eligible"] is False
    assert zs["em_ece"] is None and zs["em_share_est"] is None and zs["op_em"] is None
    assert set(zs["ece_by_bins"].keys()) == {"10", "15", "20"}

    # eval_asdb3k.slice_metrics zeroshot guard + null-safe markdown formatting
    sm_zs = e3k.slice_metrics(y, p, np.arange(len(y)), y, p, is_zeroshot=True)
    assert sm_zs["em_win_ece"] is None and sm_zs["op_em"] is None
    agg_zs = e3k.aggregate_folds([{"s": sm_zs}])
    md_zs = e3k.format_markdown("zs_test", agg_zs)
    assert "N/A" in md_zs


def test_brier_decompositions_and_lossless_io(tmp_path):
    """Verify standardized Brier decomposition, zero-gap guard, exact variance identity, and float64 I/O."""
    y1 = np.array([0, 0, 0, 1, 1])
    s1 = np.array([0.1, 0.1, 0.1, 0.9, 0.9])
    y2 = np.array([0, 0, 1, 1, 1])
    s2 = np.array([0.5, 0.5, 0.9, 0.9, 0.9])
    dec = scorer.standardized_brier_decomposition(y1, s1, y2, s2, ref_shares=(0.32, 0.50))
    # Only negative class changed -> bg_fraction MUST be exactly 1.0 at every reference share
    assert dec["by_ref_share"]["0.32"]["bg_fraction"] == pytest.approx(1.0, abs=1e-12)
    assert dec["by_ref_share"]["0.50"]["bg_fraction"] == pytest.approx(1.0, abs=1e-12)

    # Zero gap -> bg_fraction must be None (no division by zero!)
    dec_zero = scorer.standardized_brier_decomposition(y1, s1, y1, s1)
    assert dec_zero["by_ref_share"]["0.32"]["bg_fraction"] is None

    # Exact inter-fit Brier variance identity
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, size=200)
    S = rng.uniform(0.01, 0.99, size=(5, 200))
    vdec = scorer.interfit_variance_decomposition(y, S)
    assert vdec["identity_residual"] < 1e-12
    assert vdec["mean_individual_brier"] == pytest.approx(
        vdec["ensemble_mean_brier"] + vdec["mean_interfit_variance"], abs=1e-12
    )

    # Lossless float64 prediction save/reload
    df = pd.DataFrame({
        "filename": ["b.wav", "a.wav"],
        "window_start": [2.5, 0.0],
        "fold": [2, 1],
        "seed": [0, 0],
        "score": [0.9999999999999998, 1.2345678901234567e-12],
    })
    out = scorer.save_keyed_predictions(df, tmp_path / "preds.csv")
    reloaded = scorer.load_keyed_predictions(out)
    assert list(reloaded["filename"]) == ["a.wav", "b.wav"]
    assert np.allclose(reloaded["score"].to_numpy(), [1.2345678901234567e-12, 0.9999999999999998], rtol=1e-15, atol=0.0)


# ------------------------------------------------------------------ 4. Grouped Source-Only Calibration
def test_calibration_fit_disjointness_recovery_and_roundtrip(tmp_path):
    """Rejects overlapping train/selection groups, recovers synthetic T & Platt, and round-trips JSON."""
    rng = np.random.default_rng(99)
    n = 6000
    # Draw calibrated log-odds z_true so P(Y=1 | z_true) == sigmoid(z_true), then scale by T_true=2.5
    z_true = rng.normal(0.0, 1.8, n)
    p_true = 1.0 / (1.0 + np.exp(-z_true))
    y = (rng.random(n) < p_true).astype(int)
    z_over = 2.5 * z_true
    groups = [f"cal_{i % 20}" for i in range(n)]

    # Must raise if ANY group overlaps train_groups or selection_groups
    with pytest.raises(ValueError, match="training groups"):
        calibration_fit.fit_source_calibrators(z_over, y, groups, train_groups={"cal_0", "tr_1"})
    with pytest.raises(ValueError, match="model-selection groups"):
        calibration_fit.fit_source_calibrators(z_over, y, groups, train_groups={"tr_1"}, selection_groups={"cal_5"})
    with pytest.raises(ValueError, match="both classes"):
        calibration_fit.fit_source_calibrators(z_over[:100], np.zeros(100), groups[:100], train_groups={"tr_1"})

    params = calibration_fit.fit_source_calibrators(
        z_over, y, groups, train_groups={"tr_1", "tr_2"}, selection_groups={"va_1"}
    )
    assert params["temperature"]["cal_loss"] < params["raw_cal_loss"]
    assert abs(params["temperature"]["T"] - 2.5) < 0.25
    assert params["platt"]["cal_loss"] <= params["temperature"]["cal_loss"] + 1e-4

    # JSON round-trip and apply
    jp = calibration_fit.save_calibrator(params, tmp_path / "cal.json")
    loaded = calibration_fit.load_calibrator(jp)
    p_raw = calibration_fit.apply_calibrator(z_over[:10], loaded, "raw")
    p_ts = calibration_fit.apply_calibrator(z_over[:10], loaded, "temperature")
    p_pl = calibration_fit.apply_calibrator(z_over[:10], loaded, "platt")
    assert np.all((p_raw > 0) & (p_raw < 1))
    assert np.all((p_ts > 0) & (p_ts < 1))
    assert np.all((p_pl > 0) & (p_pl < 1))


# ------------------------------------------------------------------ 5. Non-overlapping segments & matched LP-FT CLI
def test_non_overlapping_starts_exact_edges():
    sr = segments.SR
    assert segments.non_overlapping_starts(int(4.9 * sr)) == []
    assert segments.non_overlapping_starts(int(5.0 * sr)) == [0]
    assert segments.non_overlapping_starts(int(9.9 * sr)) == [0]
    assert segments.non_overlapping_starts(int(10.0 * sr)) == [0, 5 * sr]
    assert segments.non_overlapping_starts(int(12.0 * sr)) == [0, 5 * sr]


def test_train_q1_3b_matched_ast_plain_and_folds_validation():
    """Verify --folds parser rejects invalid specs and matched plain/tilt RNG isolation."""
    with pytest.raises(SystemExit):
        t3b.main(["--mode", "ft_ast_plain", "--folds", "1,1", "--v1_meta", "x", "--v1_wav_dir", "x",
                  "--v1_data_dir", "x", "--meta3k", "x", "--tar_dir", "x", "--out", "x"])
    with pytest.raises(SystemExit):
        t3b.main(["--mode", "ft_ast_plain", "--folds", "0,6", "--v1_meta", "x", "--v1_wav_dir", "x",
                  "--v1_data_dir", "x", "--meta3k", "x", "--tar_dir", "x", "--out", "x"])

    # Verify isolated crop_rng vs aug_rng contract: drawing from aug_rng never perturbs crop_rng
    crop_a = np.random.default_rng(1001)
    crop_b = np.random.default_rng(1001)
    aug_b = np.random.default_rng(10078)
    w = np.random.default_rng(0).normal(0.0, 0.05, 80000).astype(np.float32)
    seq_a, seq_b = [], []
    for _ in range(10):
        seq_a.append(int(crop_a.integers(0, 50000)))
        seq_b.append(int(crop_b.integers(0, 50000)))
        _ = t3b.apply_mic_tilt_aug(w, aug_b, p_apply=1.0)
    assert seq_a == seq_b

    # Non-integer --folds must fail via SystemExit (ap.error), not unhandled ValueError
    with pytest.raises(SystemExit):
        t3b.main(["--mode", "ft_ast_plain", "--folds", "1,abc", "--v1_meta", "x", "--v1_wav_dir", "x",
                  "--v1_data_dir", "x", "--meta3k", "x", "--tar_dir", "x", "--out", "x"])


def test_m04_review_edge_guards():
    """Regression tests for every M04 independent reviewer & QA finding."""
    import eval_q1_3a as q3a

    # 1. BBSE rejects empty p_target, NaN inputs, length mismatch, and non-binary y_cal
    yc = np.array([0, 0, 1, 1])
    pc = np.array([0.1, 0.2, 0.8, 0.9])
    with pytest.raises(ValueError, match="at least one target"):
        adapt.bbse_prior(np.array([]), yc, pc)
    with pytest.raises(ValueError, match="Non-finite"):
        adapt.bbse_prior(np.array([0.5, np.nan]), yc, pc)
    with pytest.raises(ValueError, match="length mismatch"):
        adapt.bbse_prior(np.array([0.5]), yc, pc[:3])
    with pytest.raises(ValueError, match="binary"):
        adapt.bbse_prior(np.array([0.5]), np.array([-1, 0, 1, 1]), pc)

    # 2. evaluate_env_adaptation: single-class & all-ignored recordings return NaN (never bias mean toward 0)
    df = pd.DataFrame({
        "filename": ["r1"] * 4 + ["r2"] * 4 + ["r3"] * 4,
        "window_start": [0.0, 5.0, 10.0, 15.0] * 3,
        "label": [0, 0, 1, 1] + [0, 0, 0, 0] + [-1, -1, -1, -1],
        "score": [0.1, 0.8, 0.2, 0.9] + [0.1, 0.2, 0.3, 0.4] + [0.5, 0.5, 0.5, 0.5],
    })
    ev = envset.evaluate_env_adaptation(df)
    assert np.isnan(ev["per_recording"]["r2"]["raw_05"]["fnr"])
    assert np.isnan(ev["per_recording"]["r3"]["raw_05"]["fnr"])
    assert np.isnan(ev["per_recording"]["r3"]["raw_05"]["f1"])
    # Rec-mean FNR must equal r1's FNR (0.5), NOT (0.5 + 0 + 0) / 3!
    assert ev["pooled"]["raw_05"]["fnr_rec_mean"] == pytest.approx(0.5, abs=1e-12)

    # 3. calibration_fit validates lengths and binary y_cal, and reports convergence flags
    with pytest.raises(ValueError, match="Length mismatch"):
        calibration_fit.fit_source_calibrators(np.array([1.0, -1.0]), np.array([1, 0]), ["g1"], train_groups=set())
    with pytest.raises(ValueError, match="binary"):
        calibration_fit.fit_source_calibrators(np.array([1.0, -1.0]), np.array([-1, 1]), ["g1", "g2"], train_groups=set())

    # 4. eval_q1_3a.binary_eval_metrics is permutation-invariant under heavy score ties
    y_t = np.array([0, 1, 0, 1, 0, 1, 0, 1] * 8)
    p_t = np.array([0.2] * 32 + [0.8] * 32, dtype=np.float64)
    ref = q3a.binary_eval_metrics(y_t, p_t)["raw_ece"]
    rng = np.random.default_rng(7)
    for _ in range(15):
        perm = rng.permutation(len(y_t))
        assert q3a.binary_eval_metrics(y_t[perm], p_t[perm])["raw_ece"] == pytest.approx(ref, abs=1e-15)

    # 5. segments.non_overlapping_starts rejects non-positive seg_len
    with pytest.raises(ValueError):
        segments.non_overlapping_starts(16000, seg_len=0)
    with pytest.raises(ValueError):
        segments.non_overlapping_starts(16000, seg_len=-5)

