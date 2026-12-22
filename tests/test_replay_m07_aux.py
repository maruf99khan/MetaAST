"""End-to-end CPU unit test for scripts/replay_m07_aux.py (CNN replay + disjoint calibrators + full-grid v1 + 3K)."""
from __future__ import annotations

import io
import json
import sys
import tarfile
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from metaast import features as fx  # noqa: E402
from metaast.models.cnn_mfcc import CNNMFCC  # noqa: E402
import replay_m07_aux as r07  # noqa: E402


def _write_wav(path: Path, n_samples: int, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(path.name)) % 10000)
    pcm = np.clip(rng.normal(0, 2000, n_samples), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _wav_bytes(n_samples: int, sr: int) -> bytes:
    buf = io.BytesIO()
    rng = np.random.default_rng(1)
    pcm = np.clip(rng.normal(0, 2000, n_samples), -32768, 32767).astype(np.int16)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_replay_m07_cnn_end_to_end_cpu(tmp_path):
    v1_dir = tmp_path / "v1"
    # Build tiny 5-fold v1 metadata (2 clips per fold: 1 bg + 1 ac) with audio/<class>/<fn>
    rows = []
    for f in range(1, 6):
        for lab in (0, 1):
            fn = f"clip_f{f}_y{lab}.wav"
            _write_wav(v1_dir / "audio" / str(lab) / fn, fx.SAMPLE_RATE * 10, fx.SAMPLE_RATE)
            rows.append({
                "filename": fn, "class": lab, "fold": str(f), "train-test": "train",
                "date": f"2023-01-0{f}", "time": "10:00:00", "session": f"sess_{f}",
                "offset": 0.0, "duration": 10.0,
            })
    v1_meta_p = v1_dir / "sample_meta.csv"
    pd.DataFrame(rows).to_csv(v1_meta_p, index=False)

    # Env audio: 6 recordings, 4 windows each (with an "ignore" in the middle!)
    env_map = {}
    for n in range(1, 7):
        _write_wav(v1_dir / "env_audio" / f"{n}_AUDIO.wav", fx.SAMPLE_RATE * 20, fx.SAMPLE_RATE)
        env_map[str(n - 1)] = ["0", "ignore", "1", "0"]
    pd.DataFrame(env_map).to_csv(v1_dir / "environment_class_mappings.csv", index=False)

    # Tiny 3K dataset (4 clips across mic 1 and mic 2)
    d3k_dir = tmp_path / "d3k"
    d3k_dir.mkdir()
    m3_rows = [
        {"filename": "000000_2024-01-01_10-00_0_1.wav", "date": "2024-01-01", "class": 0, "mic": "1", "location": "0"},
        {"filename": "AAA111_2024-01-01_10-05_0_1.wav", "date": "2024-01-01", "class": 1, "mic": "1", "location": "0"},
        {"filename": "000000_2024-04-12_10-00_0_2.wav", "date": "2024-04-12", "class": 0, "mic": "2", "location": "0"},
        {"filename": "BBB222_2024-04-12_10-05_0_2.wav", "date": "2024-04-12", "class": 1, "mic": "2", "location": "0"},
    ]
    meta3k_p = d3k_dir / "postv1_meta.csv"
    pd.DataFrame(m3_rows).to_csv(meta3k_p, index=False)
    wb = _wav_bytes(16000 * 10, 16000)
    with tarfile.open(d3k_dir / "fold_1_postv1.tar", "w") as tf:
        for r in m3_rows:
            ti = tarfile.TarInfo(name=r["filename"])
            ti.size = len(wb)
            tf.addfile(ti, io.BytesIO(wb))

    # Save 5 dummy CNN checkpoints
    wdir = tmp_path / "weights"
    wdir.mkdir()
    m = CNNMFCC()
    for f in range(1, 6):
        torch.save(m.state_dict(), wdir / f"cnn_mfcc_f{f}_s0.pt")

    out_dir = tmp_path / "out"
    rc = r07.main([
        "--mode", "cnn_ckpt",
        "--v1_meta", str(v1_meta_p),
        "--v1_wav_dir", str(v1_dir),
        "--v1_data_dir", str(v1_dir),
        "--meta3k", str(meta3k_p),
        "--tar_dir", str(d3k_dir),
        "--cnn_glob", str(wdir / "cnn_mfcc_f*_s0.pt"),
        "--out", str(out_dir),
    ])
    assert rc == 0
    v1_fg = pd.read_csv(out_dir / "cnn_ckpt_v1_fullgrid_preds.csv")
    assert len(v1_fg) == 6 * 4 * 5  # 6 recs * 4 full-grid windows (incl. ignore) * 5 folds
    assert (v1_fg["label"] == -1).sum() == 6 * 5
    cals = json.loads((out_dir / "cnn_ckpt_calibrators.json").read_text())
    assert set(cals.keys()) == {f"fold_{i}" for i in range(1, 6)}
    assert (out_dir / "cnn_ckpt_3k_win_preds.csv.gz").is_file()
    assert (out_dir / "cnn_ckpt_3k_clip_preds.csv").is_file()
