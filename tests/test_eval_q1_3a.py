"""Unit tests for scripts/eval_q1_3a.py (pure-math PSD, SNR mixing, ESC-50/US8K metrics, semi-synthetic streams)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_q1_3a as q3a  # noqa: E402


def test_mix_at_snr_matches_target_db():
    rng = np.random.default_rng(0)
    sig = rng.normal(0, 0.2, 80000).astype(np.float32)
    noise = rng.normal(0, 0.05, 80000).astype(np.float32)
    for target_db in (-10.0, 0.0, 10.0):
        mixed = q3a.mix_at_snr(sig, noise, target_db)
        assert mixed.shape == sig.shape and mixed.dtype == np.float32
        # Recover added signal component (no clipping at these scales)
        added = mixed.astype(np.float64) - noise.astype(np.float64)
        actual_db = 20.0 * np.log10(np.sqrt(np.mean(added ** 2)) / np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
        assert abs(actual_db - target_db) < 0.05


def test_welch_psd_and_spectral_tilt():
    t = np.arange(80000) / 16000.0
    # Low-frequency tone (250 Hz) vs high-frequency tone (3000 Hz)
    low = np.sin(2 * np.pi * 250.0 * t).astype(np.float32)
    high = np.sin(2 * np.pi * 3000.0 * t).astype(np.float32)
    f_l, p_l = q3a.welch_psd_db(low)
    f_h, p_h = q3a.welch_psd_db(high)
    s_l = q3a.spectral_shape_stats(f_l, p_l)
    s_h = q3a.spectral_shape_stats(f_h, p_h)
    assert s_l["band_lt500hz"] > 0.95
    assert s_h["band_ge2000hz"] > 0.95
    assert s_l["tilt_db_per_octave_125_4000hz"] < s_h["tilt_db_per_octave_125_4000hz"]


def test_binary_eval_metrics_low_prior_and_distractors():
    rng = np.random.default_rng(1)
    n = 2000
    y = np.zeros(n, dtype=int)
    y[:40] = 1  # 2% prior like ESC-50
    cats = np.array(["airplane"] * 40 + ["engine"] * 40 + ["rain"] * 1920)
    # Well-calibrated posteriors under prior 0.5 shifted to 0.02 via likelihood ratio
    p = np.where(y == 1, rng.uniform(0.75, 0.98, n), rng.uniform(0.005, 0.15, n))
    p[40:80] = rng.uniform(0.4, 0.7, 40)  # make 'engine' the top distractor
    m = q3a.binary_eval_metrics(y, p, cats)
    assert m["n"] == 2000 and m["n_pos"] == 40
    assert m["ap"] > 0.9
    assert m["em_share_est"] < 0.10
    assert "engine" in m["top_distractors"]
    assert m["top_distractors"]["engine"]["fpr_05"] > m["top_distractors"]["rain"]["fpr_05"]


def test_negative_only_metrics_us8k():
    p = np.array([0.8, 0.95, 0.1, 0.2, 0.6, 0.05])
    cats = np.array(["engine_idling", "engine_idling", "dog_bark", "dog_bark", "siren", "siren"])
    m = q3a.negative_only_metrics(p, cats)
    assert m["n_windows"] == 6
    assert abs(m["fpr_05"] - 0.5) < 1e-9
    assert abs(m["per_class"]["engine_idling"]["fpr_05"] - 1.0) < 1e-9
    assert abs(m["per_class"]["dog_bark"]["fpr_05"] - 0.0) < 1e-9


def test_semisynth_stream_and_hmm_stages():
    rng = np.random.default_rng(2)
    bg = [rng.normal(0, 0.05, 80000).astype(np.float32) for _ in range(30)]
    ac_ev = [[rng.normal(0, 0.1, 80000).astype(np.float32) for _ in range(4)] for _ in range(40)]
    waves, y = q3a.build_semisynth_stream(bg, ac_ev, target_prior=0.20, n_windows=720, seed=7)
    assert len(waves) == 720 and len(y) == 720
    assert 0.17 <= y.mean() <= 0.23
    # Realistic overlapping noisy posteriors: HMM-6 should improve AP over raw
    p = np.clip(np.where(y == 1, rng.normal(0.72, 0.25, 720), rng.normal(0.22, 0.22, 720)), 0.01, 0.99)
    st = q3a.score_stream_stages(y, p)
    assert st["hmm6"]["ap"] > st["ap"]
    assert "fa_per_h" in st["hmm6"]
