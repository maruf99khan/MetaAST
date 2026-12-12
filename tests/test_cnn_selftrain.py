"""CNN self-training control (cnn_baseline.py --selftrain) end to end on a tiny synthetic dataset (CPU)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cnn_baseline  # noqa: E402
from synth import make_meta  # noqa: E402
from test_cnn_envset import _fake_env  # noqa: E402

SR = 22050


def _fake_clips(root: Path, meta):
    rng = np.random.default_rng(1)
    for _, r in meta.iterrows():
        d = root / "audio" / str(r["class"])
        d.mkdir(parents=True, exist_ok=True)
        n = int((r["offset"] + r["duration"] + 0.5) * SR)
        y = 0.01 * rng.standard_normal(n) + (0.5 if r["class"] == 1 else 0.0)
        sf.write(d / r["filename"], y.astype(np.float32), SR)


def test_cnn_selftrain_tiny(tmp_path):
    meta = make_meta(n_sessions=12, per_session=4, seed=0)
    meta["duration"] = meta["duration"].clip(upper=12.0)
    meta.to_csv(tmp_path / "sample_meta.csv", index=False)
    _fake_clips(tmp_path, meta)
    _fake_env(tmp_path)
    out = tmp_path / "out"
    cnn_baseline.main(["--protocol", "metaast", "--tiny", "--data_dir", str(tmp_path), "--fold", "1", "--seed", "0",
                       "--variant", "cnn_mfcc_st", "--score_final", "--selftrain", "--st_rounds", "1", "--st_epochs", "1",
                       "--out", str(out)])
    j = json.loads(next(out.glob("cnn_mfcc_st*.json")).read_text())
    st = j["selftrain"]
    assert set(st) >= {"AtoB", "BtoA", "env_ap_source", "env_ap_adapted", "settings"}
    assert 0.0 <= st["env_ap_adapted"] <= 1.0
    pred = next(out.glob("*_env_selftrain_pred.csv"))
    import pandas as pd
    df = pd.read_csv(pred)
    assert len(df) == 6 * 9 and set(df["split"]) == {"env_st_AtoB", "env_st_BtoA"}


def test_selftrain_flag_needs_final_scoring():
    with pytest.raises(SystemExit):
        cnn_baseline.parse_args(["--protocol", "metaast", "--data_dir", ".", "--selftrain"])
