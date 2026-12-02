"""CNN-MFCC port and environmental-set evaluator on synthetic data (no dataset needed)."""
import numpy as np
import pandas as pd
import pytest
import torch

sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")

from metaast import envset, features as fx
from metaast.models.cnn_mfcc import CNNMFCC


def test_cnn_shapes_match_keras():
    m = CNNMFCC()
    assert m.flat_dim == 32 * 26 * 1  # Keras: (216,13) -> ... -> (26,1,32)
    assert sum(p.numel() for p in m.parameters()) == 40385
    assert m(torch.zeros(3, fx.FRAMES_PER_SEGMENT, fx.N_MFCC)).shape == (3,)


def test_published_segments_pad_and_frame_windows_do_not():
    y = np.random.default_rng(0).standard_normal(int(12.3 * fx.SAMPLE_RATE)).astype(np.float32)
    assert fx.published_segments(y).shape == (3, 216, 13)  # 5 + 5 + padded 2.3
    w, starts = fx.frame_windows(fx.mfcc(y))
    assert w.shape[1:] == (216, 13) and starts[0] == 0 and starts[-1] > 7.0
    with pytest.raises(ValueError):
        fx.frame_windows(fx.mfcc(y[: 4 * fx.SAMPLE_RATE]))


def _fake_env(tmp_path, sr=22050):
    rng = np.random.default_rng(0)
    (tmp_path / "env_audio").mkdir()
    cols = {}
    for n in range(1, 7):
        labs = ["ignore" if s == 3 else str(s % 2) for s in range(10)]
        audio = []
        for lab in labs:
            seg = 0.01 * rng.standard_normal(5 * sr)
            if lab == "1":
                seg += 0.5  # constant offset marks aircraft
            audio.append(seg)
        audio.append(np.zeros(sr))  # partial tail, dropped
        sf.write(tmp_path / "env_audio" / f"{n}_AUDIO.wav", np.concatenate(audio).astype(np.float32), sr)
        cols[str(n - 1)] = labs
    pd.DataFrame(cols).to_csv(tmp_path / "environment_class_mappings.csv", index=False)


def test_env_grid_ignore_and_metrics(tmp_path):
    _fake_env(tmp_path)
    df = envset.score_env(lambda w: w.mean(axis=1), str(tmp_path))
    assert len(df) == 6 * 9  # 10 grid segments, 1 ignore, tail dropped
    assert set(df["label"]) == {0, 1} and (df["window_start"] % 5 == 0).all()
    assert not (df["window_start"] == 15.0).any()  # segment 3 is "ignore"
    m = envset.env_metrics(df, threshold=0.25)
    assert m["ap"] == pytest.approx(1.0) and m["fnr"] == 0.0 and len(m["ap_per_recording"]) == 6
