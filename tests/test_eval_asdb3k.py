import io
import tarfile
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_asdb3k as e3k  # noqa: E402


def _wav_bytes(n_samples: int, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.zeros(n_samples, dtype=np.int16).tobytes())
    return buf.getvalue()


def test_leakage_guard_rejects_v1_dates(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({
        "filename": ["000000_2023-05-23_10-00_0_1.wav"],
        "date": ["2023-05-23"],
        "class": [0],
    }).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Leakage guard"):
        e3k.load_postv1_meta(p)


def test_iter_tar_wavs_and_slice_evaluation(tmp_path):
    rows = [
        {"filename": "000000_2023-11-01_10-00_0_1.wav", "date": "2023-11-01", "class": 0, "hex_id": "000000"},
        {"filename": "AAA111_2023-11-01_10-05_0_1.wav", "date": "2023-11-01", "class": 1, "hex_id": "AAA111"},
        {"filename": "000000_2023-12-01_10-00_0_2.wav", "date": "2023-12-01", "class": 0, "hex_id": "000000"},
        {"filename": "BBB222_2023-12-01_10-05_4_2.wav", "date": "2023-12-01", "class": 1, "hex_id": "BBB222"},
        {"filename": "000000_2023-12-01_10-10_4_2.wav", "date": "2023-12-01", "class": 0, "hex_id": "000000"},
    ]
    mp = tmp_path / "postv1_meta.csv"
    pd.DataFrame(rows).to_csv(mp, index=False)
    meta = e3k.load_postv1_meta(mp)
    assert set(meta["mic"]) == {"1", "2"}
    assert set(meta["location"]) == {"0", "4"}

    tp = tmp_path / "fold_0_postv1.tar"
    raw = _wav_bytes(16000 * 10)
    with tarfile.open(tp, "w") as tf:
        for r in rows:
            ti = tarfile.TarInfo(name=r["filename"])
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    loaded = list(e3k.iter_tar_wavs(tmp_path, meta))
    assert len(loaded) == 5
    assert all(arr.shape == (160000,) for _, _, arr in loaded)

    # Also test unpacked directory layout (how Kaggle Datasets unpacks .tar files)
    unpacked = tmp_path / "unpacked" / "fold_1_postv1"
    unpacked.mkdir(parents=True)
    for r in rows:
        (unpacked / r["filename"]).write_bytes(raw)
    loaded_u = list(e3k.iter_tar_wavs(tmp_path / "unpacked", meta))
    assert len(loaded_u) == 5
    assert all(arr.shape == (160000,) for _, _, arr in loaded_u)

    # Synthetic perfect scores -> AP = 1.0, low ECE on all slices
    wrows = []
    for _, r, _ in loaded:
        sc = 0.95 if r["label"] == 1 else 0.05
        for ws in (0.0, 2.5, 5.0):
            wrows.append({"filename": r["filename"], "window_start": ws, "label": r["label"], "score": sc})
    wdf = pd.DataFrame(wrows)
    res = e3k.evaluate_slices(wdf, meta, v1_hex_ids={"AAA111"})
    for s in ("all_postv1", "mic1_temporal", "mic2_pdm_hardware", "loc345_unseen_sites", "unseen_airframes"):
        assert res[s]["valid"]
        assert res[s]["clip_ap"] == pytest.approx(1.0)
        assert res[s]["raw_win_ece"] < 0.06
    assert res["unseen_airframes"]["n_pos_clips"] == 1  # only BBB222
    agg = e3k.aggregate_folds([res, res])
    md = e3k.format_markdown("ast_ckpt", agg)
    assert "mic2_pdm_hardware" in md and "loc345_unseen_sites" in md


def test_permutation_check_separates_real_from_null():
    rng = np.random.default_rng(0)
    X_tr = np.vstack([rng.normal(2.0, 1.0, (200, 8)), rng.normal(-2.0, 1.0, (200, 8))])
    y_tr = np.array([1] * 200 + [0] * 200)
    X_te = np.vstack([rng.normal(2.0, 1.0, (100, 8)), rng.normal(-2.0, 1.0, (100, 8))])
    y_te = np.array([1] * 100 + [0] * 100)
    res = e3k.permutation_check_embeddings(X_tr, y_tr, X_te, y_te, n_perm=40, seed=0)
    assert res["real_auc"] > 0.95
    assert abs(res["perm_mean_auc"] - 0.5) < 0.1
    assert res["p_value"] < 0.05
