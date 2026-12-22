"""Unit tests for scripts/train_q1_3b.py (physics mic-tilt EQ augmentation and balanced temperature scaling)."""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_q1_3a as q3a  # noqa: E402
import train_q1_3b as t3b  # noqa: E402


def test_mic_tilt_aug_preserves_shape_rms_and_varies_spectrum():
    rng = np.random.default_rng(42)
    white = rng.normal(0, 0.05, 80000).astype(np.float32)
    rms_orig = float(np.sqrt(np.mean(white.astype(np.float64) ** 2)))
    tilts = []
    for _ in range(12):
        aug = t3b.apply_mic_tilt_aug(white, rng, p_apply=1.0, max_tilt_db_oct=6.0)
        assert aug.shape == white.shape and aug.dtype == np.float32
        assert np.all(np.isfinite(aug))
        rms_aug = float(np.sqrt(np.mean(aug.astype(np.float64) ** 2)))
        assert abs(rms_aug - rms_orig) / rms_orig < 0.05
        f, pdb = q3a.welch_psd_db(aug)
        tilts.append(q3a.spectral_shape_stats(f, pdb)["tilt_db_per_octave_125_4000hz"])
    # Spectral tilt should vary substantially across draws (both negative and positive tilts)
    assert max(tilts) - min(tilts) > 5.0


def test_balanced_temperature_recovers_overconfident_logits_under_imbalance():
    rng = np.random.default_rng(0)
    # Generate calibrated latent logits z, draw y ~ Bernoulli(sigmoid(z)), then oversample positives 4:1 (80/20 imbalance)
    z_all = rng.normal(0.0, 2.0, 5000)
    y_all = (rng.random(5000) < expit(z_all)).astype(int)
    pos_idx = np.flatnonzero(y_all == 1)[:1600]
    neg_idx = np.flatnonzero(y_all == 0)[:400]
    idx = np.concatenate([pos_idx, neg_idx])
    z_cal = z_all[idx]
    y = y_all[idx]
    # Inflate logits 3x (true temperature = 3.0 under balanced prior)
    overconf_z = z_cal * 3.0
    T = t3b.fit_balanced_temperature(overconf_z, y)
    assert 2.4 <= T <= 3.6, f"Expected T near 3.0, got {T}"
    p_raw = expit(overconf_z)
    p_cal = t3b.apply_temperature_to_probs(p_raw, T)
    assert abs(p_cal.mean() - expit(overconf_z / T).mean()) < 1e-4
