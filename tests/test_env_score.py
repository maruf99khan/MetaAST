"""train.py --score_env end to end on a tiny synthetic environmental set (CPU, no downloads)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train  # noqa: E402


def make_env(root: Path, seconds: int = 12, sr: int = 22050) -> None:
    (root / "env_audio").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for n in range(1, 7):
        sf.write(root / "env_audio" / f"{n}_AUDIO.wav", rng.normal(0, 0.1, seconds * sr).astype("float32"), sr)
    labels = {str(n): ["0", "1"] for n in range(6)}
    labels["5"] = ["ignore", "1"]
    pd.DataFrame(labels).to_csv(root / "environment_class_mappings.csv", index=False)


def test_score_env_writes_metrics_and_predictions(tmp_path):
    env = tmp_path / "env"
    make_env(env)
    out = tmp_path / "out"
    for variant in ("ast", "m2"):
        train.main(["--variant", variant, "--tiny", "--score_env", "--data_dir", str(env), "--out", str(out / variant)])
        summ = json.loads(next((out / variant).glob("*.json")).read_text())
        assert summ["env"]["n_segments"] == 11  # 12 segments, one ignored
        assert 0.0 <= summ["env"]["ap"] <= 1.0
        pred = pd.read_csv(next((out / variant).glob("*_env_pred.csv")))
        assert len(pred) == 11 and set(pred["label"]) == {0, 1}
