import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import calibration  # noqa: E402


def test_ece_perfect_and_bad():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert calibration.ece(y, p) < 0.02
    assert calibration.ece(y, np.clip(p + 0.3, 0, 1)) > 0.2


def test_shift_prior_roundtrip_and_threshold():
    p = np.array([0.1, 0.5, 0.9])
    q = calibration.shift_prior(calibration.shift_prior(p, 0.5, 0.2), 0.2, 0.5)
    assert np.allclose(p, q)
    thr = calibration.threshold_for_share(0.5, 0.2)
    assert abs(calibration.shift_prior(np.array([thr]), 0.5, 0.2)[0] - 0.5) < 1e-9


def test_bbse_recovers_share():
    rng = np.random.default_rng(1)
    yv = rng.uniform(size=5000) < 0.5
    pv = np.where(yv, rng.uniform(0.3, 1, yv.size), rng.uniform(0, 0.7, yv.size))
    ys = rng.uniform(size=20000) < 0.15
    ps = np.where(ys, rng.uniform(0.3, 1, ys.size), rng.uniform(0, 0.7, ys.size))
    assert abs(calibration.bbse_share(pv, yv.astype(int), ps) - 0.15) < 0.05


def test_platt_prior_shift_recovers_target_calibration():
    """Platt fitted on an imbalanced source window set (78% pos) is miscalibrated at 20% target prior
    until shifted to the target prior."""
    rng = np.random.default_rng(42)
    n_src = 8000
    y_src = (rng.uniform(size=n_src) < 0.78).astype(int)
    z_src = np.where(y_src == 1, rng.normal(1.0, 1.0, n_src), rng.normal(-1.0, 1.0, n_src))
    p_src = 1.0 / (1.0 + np.exp(-z_src))
    platt = calibration.Platt(y_src, p_src)
    src_share = float(y_src.mean())

    n_tgt = 8000
    y_tgt = (rng.uniform(size=n_tgt) < 0.20).astype(int)
    z_tgt = np.where(y_tgt == 1, rng.normal(1.0, 1.0, n_tgt), rng.normal(-1.0, 1.0, n_tgt))
    p_tgt = 1.0 / (1.0 + np.exp(-z_tgt))
    pc_unadj = platt(p_tgt)
    pc_adj = calibration.shift_prior(pc_unadj, src_share, 0.20)
    assert calibration.ece(y_tgt, pc_unadj) > 0.10
    assert calibration.ece(y_tgt, pc_adj) < 0.02
