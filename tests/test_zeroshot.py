"""zeroshot.py end to end on synthetic clips and a synthetic environmental set (CPU, no downloads)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import zeroshot  # noqa: E402
from test_env_score import make_env  # noqa: E402


def test_zeroshot_tiny_writes_baselines(tmp_path):
    env = tmp_path / "env"
    make_env(env)
    out = tmp_path / "out"
    s = zeroshot.main(["--tiny", "--data_dir", str(env), "--out", str(out), "--bs", "8"])
    for col in ("zs_max", "zs_aircraft"):
        assert len(s[col]["test_fold_clip_ap"]["per_fold"]) == 5
        assert s[col]["env"]["n_segments"] == 11
    assert len(s["probe"]["env_ap"]["per_fold"]) == 5
    assert json.loads((out / "zeroshot.json").read_text())["primary_score"] == "zs_max"
    env_pred = pd.read_csv(out / "zeroshot_env_pred.csv")
    assert {"zs_max", "zs_aircraft", "probe_f1", "probe_f5"} <= set(env_pred.columns) and len(env_pred) == 11
    win = pd.read_csv(out / "zeroshot_pred.csv")
    assert win["zs_max"].between(0, 1).all() and (win["zs_max"] >= win["zs_aircraft"] - 1e-6).all()


def test_zeroshot_tiny_512_frames(tmp_path):
    env = tmp_path / "env"
    make_env(env)
    s = zeroshot.main(["--tiny", "--frames", "512", "--data_dir", str(env), "--out", str(tmp_path / "o"), "--bs", "8"])
    assert s["frames"] == 512 and s["zs_max"]["env"]["n_segments"] == 11
