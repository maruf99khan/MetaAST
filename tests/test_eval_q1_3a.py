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
    f_l, p_l, st_l = q3a.welch_psd_audible(low)
    f_h, p_h, st_h = q3a.welch_psd_audible(high)
    s_l = q3a.spectral_shape_stats(f_l, p_l)
    s_h = q3a.spectral_shape_stats(f_h, p_h)
    assert st_l["band_60_500hz"] > 0.95
    assert st_h["band_2000_7500hz"] > 0.95
    assert abs(st_l["band_60_500hz"] + st_l["band_500_2000hz"] + st_l["band_2000_7500hz"] - 1.0) < 1e-6
    assert s_l["tilt_db_per_octave_125_4000hz"] < s_h["tilt_db_per_octave_125_4000hz"]


def test_psd_dc_and_sub60_rumble_invariance():
    rng = np.random.default_rng(7)
    t = np.arange(80000) / 16000.0
    base = (0.05 * rng.normal(size=len(t)) + 0.1 * np.sin(2 * np.pi * 800.0 * t)).astype(np.float32)
    # 1) Massive pure DC offset must leave audible [60, 7500] Hz PSD identically invariant (<1e-4 dB)
    dc_only = (base + 0.8).astype(np.float32)
    f1, pdb1, st1 = q3a.welch_psd_audible(base)
    _, pdb_dc, st_dc = q3a.welch_psd_audible(dc_only)
    aud = (f1 >= 60.0) & (f1 <= 7500.0)
    assert np.max(np.abs(pdb1[aud] - pdb_dc[aud])) < 1e-3
    assert abs(st1["band_500_2000hz"] - st_dc["band_500_2000hz"]) < 1e-4

    # 2) Massive DC + 25 Hz PDM rumble: across the 125-7500 Hz band, PSD remains invariant (<0.15 dB)
    corrupted = (base + 0.8 + 0.6 * np.sin(2 * np.pi * 25.0 * t)).astype(np.float32)
    _, pdb2, st2 = q3a.welch_psd_audible(corrupted)
    hi = (f1 >= 125.0) & (f1 <= 7500.0)
    assert np.max(np.abs(pdb1[hi] - pdb2[hi])) < 0.15
    assert abs(st1["band_500_2000hz"] - st2["band_500_2000hz"]) < 0.02
    # Sub-60 Hz share must cleanly isolate the injected 25 Hz rumble
    assert st2["sub60_ac_share"] > 0.70 and st1["sub60_ac_share"] < 0.05
    # Two spectrally distinct unit-audible-power signals cannot have an all-negative difference spectrum
    low_heavy = (0.2 * np.sin(2 * np.pi * 200.0 * t) + 0.05 * rng.normal(size=len(t))).astype(np.float32)
    _, pdb_lo, _ = q3a.welch_psd_audible(low_heavy)
    # Multi-clip heterogeneous linear-mean PSD must integrate to strictly 1.0 over [60, 7500] Hz (zero Jensen offset)
    mat_db = np.stack([pdb1, pdb_lo], axis=0)
    mean_lin = np.mean(10.0 ** (mat_db.astype(np.float64) / 10.0), axis=0)
    assert abs(float(np.sum(mean_lin[aud])) - 1.0) < 1e-5
    diff = pdb_lo[aud] - pdb1[aud]
    assert np.any(diff > 0.5) and np.any(diff < -0.5)


def test_parse_fold_checkpoints_ignores_timestamp_order(tmp_path):
    import pytest
    names = [
        "2026-12-22_0500_ast_f5_s0.pt",
        "2026-12-21_2200_ast_f3_s0.pt",
        "2026-12-22_0100_ast_f1_s0.pt",
        "2026-12-21_2300_ast_f4_s0.pt",
        "2026-12-22_0200_ast_f2_s0.pt",
    ]
    for nm in names:
        (tmp_path / nm).write_bytes(b"x")
    parsed = q3a.parse_fold_checkpoints(str(tmp_path / "*_ast_f*_s0.pt"))
    assert [fi for fi, _ in parsed] == [1, 2, 3, 4, 5]
    for fi, p in parsed:
        assert f"_f{fi}_" in Path(p).name
    # Empty pattern must fail
    with pytest.raises(ValueError):
        q3a.parse_fold_checkpoints("")
    # Ambiguous multi-token filename (e.g., f2_run_ast_f5_s0.pt) must fail loudly
    amb_dir = tmp_path / "amb"
    amb_dir.mkdir()
    for fi in range(1, 5):
        (amb_dir / f"ast_f{fi}_s0.pt").write_bytes(b"x")
    (amb_dir / "f2_run_ast_f5_s0.pt").write_bytes(b"x")
    with pytest.raises(ValueError):
        q3a.parse_fold_checkpoints(str(amb_dir / "*.pt"))
    # Duplicate fold must fail loudly
    (tmp_path / "2026-12-22_0999_ast_f2_s0.pt").write_bytes(b"x")
    with pytest.raises((AssertionError, ValueError)):
        q3a.parse_fold_checkpoints(str(tmp_path / "*_ast_f*_s0.pt"))


def test_snr_disjoint_bg_split():
    import pytest
    pos_c, pos_n, neg_b = q3a.split_disjoint_bg_for_snr(n_bg=350, n_pos=99, neg_per_pos=4, seed=42)
    assert len(pos_c) == 70 and len(pos_n) == 70 and len(neg_b) == 280
    assert len(set(pos_n.tolist())) == 70
    assert len(set(neg_b.tolist())) == 280
    assert set(pos_n.tolist()).isdisjoint(set(neg_b.tolist()))
    # Exact 20% prior
    assert abs(len(pos_c) / (len(pos_c) + len(neg_b)) - 0.20) < 1e-9
    with pytest.raises(ValueError):
        q3a.split_disjoint_bg_for_snr(n_bg=3, n_pos=5, neg_per_pos=4)


def test_zeroshot_skips_prior05_em_and_distractor_agg_no_zero_imputation():
    import json
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    p = np.array([0.85, 0.72, 0.05, 0.02, 0.08, 0.01, 0.03, 0.04])
    zs_m = q3a.binary_eval_metrics(y, p, is_zeroshot=True)
    assert zs_m["em_ece"] is None and zs_m["op_em"] is None and zs_m["em_thr"] is None
    assert zs_m["ap"] == 1.0 and zs_m["raw_ece"] < 0.2
    # Must serialize cleanly to JSON and aggregate defensively without TypeError
    assert json.loads(json.dumps(zs_m))["em_ece"] is None
    zs_agg = q3a._agg_fold_dicts([zs_m, zs_m])
    assert zs_agg["em_ece"] is None and zs_agg["op_em"] is None and zs_agg["ap"]["mean"] == 1.0

    # 10 negative categories: c9 is rank #9 in fold 1 (fpr=0.4) and rank #1 in fold 2 (fpr=0.8) -> mean MUST be 0.6
    cats = np.array(["airplane"] * 10 + [f"c{i}" for i in range(10) for _ in range(10)])
    y_full = np.array([1] * 10 + [0] * 100)
    p1 = np.full(110, 0.1)
    p1[:10] = 0.9
    for i in range(9):
        # c0..c8 have fpr 0.5..0.9 in fold 1; c9 has 0.4 (rank #10 -> outside .head(8)!)
        k = int(round((0.5 + 0.04 * i) * 10))
        p1[10 + i * 10:10 + i * 10 + k] = 0.8
    p1[100:104] = 0.8  # c9: 0.4 in fold 1

    p2 = np.full(110, 0.1)
    p2[:10] = 0.9
    p2[100:108] = 0.8  # c9: 0.8 in fold 2
    d1 = q3a.binary_eval_metrics(y_full, p1, cats)
    d2 = q3a.binary_eval_metrics(y_full, p2, cats)
    agg = q3a._agg_fold_dicts([d1, d2])
    assert "c9" in agg["top_distractors"]
    assert abs(agg["top_distractors"]["c9"]["fpr_05"] - 0.60) < 1e-6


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
    waves, y = q3a.build_semisynth_stream(bg, ac_ev, target_prior=0.20, n_windows=720, seed=7, additive_snr_db=6.0)
    assert len(waves) == 720 and len(y) == 720
    assert 0.17 <= y.mean() <= 0.23
    pos_rms = float(np.mean([np.sqrt(np.mean(w ** 2)) for w, lb in zip(waves, y) if lb == 1]))
    neg_rms = float(np.mean([np.sqrt(np.mean(w ** 2)) for w, lb in zip(waves, y) if lb == 0]))
    assert pos_rms > neg_rms * 1.4
    # High-amplitude event clipping test: uniform event scaling must preserve rise-fall envelope and stay <= 0.99
    loud_bg = [np.clip(rng.normal(0, 0.22, 80000), -0.8, 0.8).astype(np.float32) for _ in range(10)]
    env_ev = [[
        rng.normal(0, 0.2, 80000).astype(np.float32),
        rng.normal(0, 0.8, 80000).astype(np.float32),  # loud overhead peak (>0.99 after +6 dB)
        rng.normal(0, 0.2, 80000).astype(np.float32),
    ]]
    w_clip, y_clip = q3a.build_semisynth_stream(loud_bg, env_ev, target_prior=0.10, n_windows=60, seed=3, additive_snr_db=6.0)
    assert max(float(np.max(np.abs(w))) for w in w_clip) <= 0.9901
    pos_runs = np.flatnonzero(y_clip == 1)
    i0 = int(pos_runs[0])
    r0 = float(np.sqrt(np.mean(w_clip[i0] ** 2)))
    r1 = float(np.sqrt(np.mean(w_clip[i0 + 1] ** 2)))
    r2 = float(np.sqrt(np.mean(w_clip[i0 + 2] ** 2)))
    assert r1 > r0 * 1.5 and r1 > r2 * 1.5
    # Realistic overlapping noisy posteriors: HMM-6 should improve AP over raw
    p = np.clip(np.where(y == 1, rng.normal(0.72, 0.25, 720), rng.normal(0.22, 0.22, 720)), 0.01, 0.99)
    st = q3a.score_stream_stages(y, p)
    assert st["hmm6"]["ap"] > st["ap"]
    assert "fa_per_h" in st["hmm6"]
