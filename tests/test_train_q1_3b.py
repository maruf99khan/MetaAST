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
    # Edge cases: silence, short (<64), DC preservation (no +18 dB DC blowup), and peak <= 0.99
    zeros = np.zeros(80000, dtype=np.float32)
    assert np.all(t3b.apply_mic_tilt_aug(zeros, rng, p_apply=1.0) == 0.0)
    short = np.ones(32, dtype=np.float32) * 0.1
    assert np.allclose(t3b.apply_mic_tilt_aug(short, rng, p_apply=1.0), short)
    loud_dc = (rng.normal(0, 0.5, 80000) + 0.2).astype(np.float32)
    aug_loud = t3b.apply_mic_tilt_aug(loud_dc, rng, p_apply=1.0)
    assert float(np.max(np.abs(aug_loud))) <= 0.9901 and abs(float(np.mean(aug_loud))) < 0.6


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
    nonsat = np.abs(overconf_z) <= 12.0  # inside [1e-6, 1-1e-6] probability clip
    assert np.allclose(p_cal[nonsat], expit(overconf_z[nonsat] / T), atol=1e-4)


def test_lpft_tracker_never_locks_onto_lp_warmup_epoch():
    """Regression test for Critical Bug #1: 100% val AP during LP warmup must NEVER lock out FT epochs."""
    import pytest
    tracker = t3b.LPFTCheckpointTracker(lp_epochs=2, patience=2)
    # LP epochs 0 & 1 achieve perfect 1.000 AP -> must NOT capture best_state or consume patience
    assert tracker.update(0, 1.000, lambda: {"ep": 0}, np.array([5.0, -5.0])) is False
    assert tracker.update(1, 1.000, lambda: {"ep": 1}, np.array([5.0, -5.0])) is False
    assert tracker.best_state is None and tracker.best_ep == -1 and tracker.bad == 0
    assert tracker.lp_last_ap == 1.000

    # FT epochs 2, 3, 4, 5
    assert tracker.update(2, 0.985, lambda: {"ep": 2}, np.array([2.0, -2.0])) is False
    assert tracker.best_ep == 2 and tracker.best_state == {"ep": 2}
    assert tracker.update(3, 0.992, lambda: {"ep": 3}, np.array([3.0, -3.0])) is False
    assert tracker.best_ep == 3 and tracker.best_state == {"ep": 3} and tracker.bad == 0
    assert tracker.update(4, 0.990, lambda: {"ep": 4}, np.array([2.5, -2.5])) is False
    assert tracker.bad == 1
    assert tracker.update(5, 0.989, lambda: {"ep": 5}, np.array([2.1, -2.1])) is True  # patience=2 reached
    assert tracker.best_ep == 3 and tracker.best_ap == 0.992 and tracker.best_state == {"ep": 3}

    # lp_epochs=0 tracks immediately from epoch 0, and NaN AP fails loudly
    t0 = t3b.LPFTCheckpointTracker(lp_epochs=0, patience=2)
    assert t0.update(0, 0.91, lambda: {"ep": 0}, np.array([1.0])) is False
    assert t0.best_ep == 0 and t0.best_state == {"ep": 0}
    with pytest.raises(ValueError):
        t0.update(1, float("nan"), lambda: {"ep": 1}, np.array([1.0]))


def test_record_push_failure_propagates_nonzero_exit(monkeypatch):
    """Regression test for High Bug: record.py --push must return non-zero when cmd_push fails."""
    import record as rec_mod
    from types import SimpleNamespace
    monkeypatch.setattr(rec_mod, "new_run_dir", lambda name: ("id1", Path("records")))
    monkeypatch.setattr(rec_mod, "environment", lambda: {})
    monkeypatch.setattr(rec_mod, "finish", lambda *a, **kw: None)
    monkeypatch.setattr(rec_mod, "cmd_push", lambda a: 1)
    args = SimpleNamespace(name="t", note="", command_text="", log="", collect=[], max_mb=5.0, push=True)
    assert rec_mod.cmd_collect(args) == 1
