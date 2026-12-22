"""Unit and end-to-end tests for Milestone M08, M09, M10, and M11 analysis & control scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_m08_reliability as m08  # noqa: E402
import analyze_m11_monitoring as m11  # noqa: E402
import run_m09_acoustic_controls as m09  # noqa: E402
import run_m10_prior_shift as m10  # noqa: E402
from metaast import calibration_fit  # noqa: E402


def _make_synthetic_3k_win_preds(path: Path, n_clips_per_mic: int = 40) -> Path:
    rng = np.random.default_rng(123)
    rows = []
    dates_m1 = ["2024-01-10", "2024-01-11", "2024-02-05"]
    dates_m2 = ["2024-04-12", "2024-04-13", "2024-04-14"]
    for mic, dates in (("1", dates_m1), ("2", dates_m2)):
        for i in range(n_clips_per_mic):
            y = 1 if i < (n_clips_per_mic // 3) else 0
            hx = f"HEX{i:03d}" if y == 1 else "000000"
            dt = dates[i % len(dates)]
            fn = f"{hx}_{dt}_10-00_0_{mic}.wav"
            for fold in (1, 2, 3, 4, 5):
                for ws in (0.0, 2.5, 5.0):
                    # Mic 2 background gets slightly higher false-positive tail
                    loc_mean = 2.0 if y == 1 else (-2.5 if mic == "1" else -0.8)
                    z = float(rng.normal(loc_mean, 0.8))
                    p = float(1.0 / (1.0 + np.exp(-z)))
                    rows.append({
                        "filename": fn,
                        "window_start": ws,
                        "label": y,
                        "fold": fold,
                        "seed": 0,
                        "logit": z,
                        "score": p,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, compression="gzip")
    return path


def test_m08_reliability_and_calibration_end_to_end(tmp_path):
    win_p = _make_synthetic_3k_win_preds(tmp_path / "ast_ckpt_3k_win_preds.csv.gz")
    # Save matching calibrators JSON
    cals = {
        f"fold_{f}": {
            "temperature": {"T": 1.4, "cal_loss": 0.2, "converged": True, "fallback_used": False},
            "platt": {"a": 0.8, "b": -0.2, "cal_loss": 0.19, "converged": True, "fallback_used": False},
        }
        for f in range(1, 6)
    }
    calibration_fit.save_calibrator(cals, tmp_path / "ast_ckpt_calibrators.json")

    out_dir = tmp_path / "m08_out"
    rc = m08.main(["--input_dir", str(tmp_path), "--out", str(out_dir)])
    assert rc == 0
    res = json.loads((out_dir / "m08_reliability_summary.json").read_text())["ast_ckpt"]
    assert set(res["by_calibration"].keys()) == {"raw", "temperature", "platt"}
    raw_m2 = res["by_calibration"]["raw"]["slices"]["mic2"]
    assert raw_m2["interfit_variance_decomp"]["identity_residual"] < 1e-12
    assert set(raw_m2["clip_ece_by_bins"].keys()) == {"10", "15", "20"}
    assert len(res["by_calibration"]["raw"]["mic2_lodo_sensitivity_ens"]) == 3
    assert "0.32" in res["by_calibration"]["raw"]["standardized_brier_mic2_vs_mic1_ens"]["by_ref_share"]
    assert (out_dir / "m08_reliability_summary.md").is_file()


def test_m09_perturbations_crops_and_duration_baseline():
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.05, 80000).astype(np.float32)

    # Bypass is exact bit-for-bit identity; sham rFFT roundtrip is < 1e-6
    assert np.array_equal(m09.apply_perturbation(w, "bypass_0db"), w)
    sham = m09.apply_perturbation(w, "sham_rfft_roundtrip")
    assert np.max(np.abs(sham - w)) < 1e-6

    for kind in m09.PERTURBATIONS:
        out = m09.apply_perturbation(w, kind)
        assert out.dtype == np.float32
        assert len(out) == len(w)
        assert np.all(np.isfinite(out))

    long_w = rng.normal(0.0, 0.05, 160000).astype(np.float32)
    c_center = m09.equal_duration_crop(long_w, mode="center")
    c_rand = m09.equal_duration_crop(long_w, mode="random", rng=rng)
    assert len(c_center) == 80000 and len(c_rand) == 80000
    assert np.array_equal(c_center, long_w[40000:120000])

    # Duration-only baseline
    meta = pd.DataFrame({
        "label": [0] * 30 + [1] * 20 + [0] * 20 + [1] * 10,
        "mic": ["1"] * 50 + ["2"] * 30,
    })
    durs = np.concatenate([
        rng.uniform(8, 12, 30), rng.uniform(20, 40, 20),
        rng.uniform(8, 12, 20), rng.uniform(20, 40, 10),
    ])
    dres = m09.duration_only_baseline(meta, durs, seed=0)
    assert dres["cv5_roc_auc"]["mean"] > 0.90
    assert dres["train_mic1_test_mic2"]["roc_auc"] > 0.90


def test_m10_prior_shift_end_to_end(tmp_path):
    win_p = _make_synthetic_3k_win_preds(tmp_path / "ast_ckpt_3k_win_preds.csv.gz", n_clips_per_mic=60)
    out_dir = tmp_path / "m10_out"
    rc = m10.main(["--input_dir", str(tmp_path), "--out", str(out_dir), "--seed", "0"])
    assert rc == 0
    res = json.loads((out_dir / "m10_prior_shift.json").read_text())["ast_ckpt"]
    assert set(res["regimes"].keys()) == {"prevalence_only_mic1", "background_shift_mic2_bg", "combined_mic2_full"}
    r05 = res["regimes"]["prevalence_only_mic1"]["0.05"]
    assert set(r05["methods"].keys()) == {"cc", "mean_p", "em", "bbse", "oracle"}
    assert r05["methods"]["oracle"]["abs_err"]["mean"] == pytest.approx(0.0, abs=1e-12)
    assert (out_dir / "m10_prior_shift.md").is_file()


def test_m11_monitoring_end_to_end(tmp_path):
    rng = np.random.default_rng(5)
    rows = []
    for rec in range(1, 7):
        for s in range(30):
            lab = -1 if (10 <= s < 15) else (1 if (20 <= s < 25) else 0)
            for fold in (1, 2, 3, 4, 5):
                p = float(rng.uniform(0.65, 0.95) if lab == 1 else rng.uniform(0.05, 0.35))
                rows.append({
                    "filename": f"{rec}_AUDIO.wav",
                    "window_start": float(s * 5),
                    "label": lab,
                    "label_raw": "ignore" if lab == -1 else str(lab),
                    "fold": fold,
                    "seed": 0,
                    "score": p,
                })
    v1_p = tmp_path / "ast_ckpt_v1_fullgrid_preds.csv"
    pd.DataFrame(rows).to_csv(v1_p, index=False)

    out_dir = tmp_path / "m11_out"
    rc = m11.main(["--input_dir", str(tmp_path), "--out", str(out_dir)])
    assert rc == 0
    res = json.loads((out_dir / "m11_monitoring.json").read_text())["ast_ckpt"]
    assert res["n_total_windows"] == 180
    assert res["n_scored_windows"] == 150
    assert res["n_ignored_windows"] == 30
    assert set(res["per_fold_aggregate"].keys()) == {"raw_05", "em", "median", "hmm_offline", "hmm_causal"}
    assert set(res["loro_sensitivity"].keys()) == {f"{r}_AUDIO.wav" for r in range(1, 7)}
    assert "1.00" in res["cost_curves_rec_mean"]["hmm_causal"]
    assert (out_dir / "m11_monitoring.md").is_file()
