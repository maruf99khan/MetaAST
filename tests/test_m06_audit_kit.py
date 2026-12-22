"""Unit tests for Milestone M06 blinded 100-clip listening audit kit & Horvitz-Thompson analyzer."""
from __future__ import annotations

import io
import sys
import tarfile
import wave
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_m06_audit_kit as m06  # noqa: E402


def _wav_bytes(n_samples: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(n_samples, dtype=np.int16).tobytes())
    return buf.getvalue()


def test_m06_stratified_kit_blindness_weights_and_analysis(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    pred_rows = []
    # Build synthetic population of 400 clips covering all 4 (mic, label) groups and all score bands
    specs = [("1", 0, 140), ("2", 0, 120), ("1", 1, 80), ("2", 1, 60)]
    idx = 0
    for mic, lab, cnt in specs:
        for k in range(cnt):
            idx += 1
            fn = f"{'000000' if lab == 0 else f'HEX{idx:03d}'}_2024-04-{(k % 20) + 1:02d}_10-00_0_{mic}.wav"
            rows.append({"filename": fn, "date": f"2024-04-{(k % 20) + 1:02d}", "class": lab, "mic": mic, "location": "0"})
            sc = float(rng.choice([0.02, 0.25, 0.75, 0.96]))
            for fold in (1, 2):
                pred_rows.append({"filename": fn, "label": lab, "score": sc, "fold": fold})

    meta_p = tmp_path / "postv1_meta.csv"
    preds_p = tmp_path / "ast_preds.csv"
    pd.DataFrame(rows).to_csv(meta_p, index=False)
    pd.DataFrame(pred_rows).to_csv(preds_p, index=False)

    tar_p = tmp_path / "fold_1_postv1.tar"
    raw = _wav_bytes(16000)
    with tarfile.open(tar_p, "w") as tf:
        for r in rows:
            ti = tarfile.TarInfo(name=r["filename"])
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    out_dir = tmp_path / "kit"
    design = m06.build_kit(meta_p, tmp_path, preds_p, out_dir, seed=42)
    assert design["sample_n"] == 100
    assert design["population_N"] == 400
    assert design["weight_sum"] == pytest.approx(400.0, abs=1e-9)
    assert design["group_counts"] == {"mic1_y0": 35, "mic2_y0": 35, "mic1_y1": 15, "mic2_y1": 15}

    # Verify ZIP contains ONLY opaque filenames and zero metadata leakage!
    zip_p = out_dir / "audit_100_blinded.zip"
    with zipfile.ZipFile(zip_p, "r") as zf:
        names = set(zf.namelist())
        assert "audit_sheet_blank.csv" in names
        assert "README_LISTENER.txt" in names
        assert "audit_key_SEALED.csv" not in names
        wavs = [n for n in names if n.startswith("audio/") and n.endswith(".wav")]
        assert len(wavs) == 100
        assert all(n.startswith("audio/clip_") for n in wavs)
        blank = pd.read_csv(io.BytesIO(zf.read("audit_sheet_blank.csv")))
        assert list(blank.columns) == ["audit_id", "verdict", "confidence", "notes"]
        assert len(blank) == 100

    # Simulate completed sheet and verify Horvitz-Thompson analysis
    key_df = pd.read_csv(out_dir / "audit_key_SEALED.csv")
    scored = pd.DataFrame({
        "audit_id": key_df["audit_id"],
        "verdict": ["absent"] * 80 + ["audible"] * 15 + ["uncertain"] * 5,
        "confidence": ["high"] * 95 + ["low"] * 5,
    })
    scored_p = tmp_path / "completed.csv"
    scored.to_csv(scored_p, index=False)
    ana = m06.analyze_audit_sheet(scored_p, out_dir / "audit_key_SEALED.csv")
    assert ana["n_audited"] == 100
    for grp, st in ana["by_group"].items():
        assert 0.0 <= st["weighted_error_rate_strict"] <= st["weighted_error_rate_upper_incl_uncertain"] <= 1.0
        assert st["weighted_error_ci95_strict"][0] <= st["weighted_error_rate_strict"] <= st["weighted_error_ci95_strict"][1]

    # Verify analytical label-flip sensitivity bounds
    import json
    import analyze_m06_sensitivity as m06s

    ana_p = tmp_path / "ana.json"
    ana_p.write_text(json.dumps(ana), encoding="utf-8")
    sens = m06s.compute_m06_sensitivity(scored_p, out_dir / "audit_key_SEALED.csv", ana_p, preds_p)
    assert sens["n_audited"] == 100
    assert set(sens["ast_5fit_ens_sensitivity"].keys()) >= {
        "nominal",
        "stratum_expected_brier",
        "best_case_ht_point",
        "best_case_ci95_upper",
        "worst_case_ci95_upper",
        "stratum_best_case",
    }
    assert sens["ast_5fit_ens_sensitivity"]["best_case_ci95_upper"]["mic2_fpr05"] <= sens["ast_5fit_ens_sensitivity"]["worst_case_ci95_upper"]["mic2_fpr05"]
