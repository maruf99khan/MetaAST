"""scripts/selftrain_table.py on synthetic self-training predictions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import selftrain_table  # noqa: E402


def _run(root: Path, seed: int, fold: int):
    rng = np.random.default_rng(seed * 10 + fold)
    d = root / "runs" / f"r{seed}{fold}" / "files" / "x"
    d.mkdir(parents=True)
    n = 120
    y = (rng.random(n) < 0.3).astype(int)
    src = np.clip(0.2 + 0.4 * y + rng.normal(0, 0.25, n), 0.01, 0.99)
    st = np.clip(0.1 + 0.7 * y + rng.normal(0, 0.15, n), 0.01, 0.99)
    pd.DataFrame({"filename": ["1_AUDIO.wav"] * n, "window_start": np.arange(n) * 5.0, "label": y,
                  "score_src": src, "score": st}).to_csv(d / f"ast_f{fold}_s{seed}_env_selftrain_pred.csv", index=False)
    (d / f"ast_f{fold}_s{seed}.json").write_text(json.dumps(
        {"fold": fold, "seed": seed, "n_train": 978, "n_test": 280, "selftrain": {}}))


def test_table_reports_gain(tmp_path):
    for s in (0, 1):
        for k in range(1, 6):
            _run(tmp_path, s, k)
    out = tmp_path / "out.md"
    assert selftrain_table.main(["--records", str(tmp_path), "--out", str(out)]) == 0
    text = out.read_text()
    assert "| AST (pseudo-label prior 0.33) | raw score |" in text and "| AST (pseudo-label prior 0.33) | + HMM |" in text and "10/10" in text
    assert "CNN-MFCC" not in text


def test_table_collects_cnn_prior_05_separately(tmp_path):
    rng = np.random.default_rng(7)
    for fold in range(1, 6):
        d = tmp_path / "runs" / f"cnn_st05_f{fold}" / "files" / "x"
        d.mkdir(parents=True)
        n = 120
        y = (rng.random(n) < 0.25).astype(int)
        src = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.2, n), 0.01, 0.99)
        st = np.clip(0.2 + 0.52 * y + rng.normal(0, 0.2, n), 0.01, 0.99)
        pd.DataFrame({"filename": ["1_AUDIO.wav"] * n, "window_start": np.arange(n) * 5.0, "label": y,
                      "score_src": src, "score": st}).to_csv(d / f"cnn_mfcc_f{fold}_s0_env_selftrain_pred.csv", index=False)
        (d / f"cnn_mfcc_f{fold}_s0.json").write_text(json.dumps(
            {"fold": fold, "seed": 0, "n_train": 900, "n_test": 280, "selftrain": {"settings": {"st_prior": 0.5}}}))
    out = tmp_path / "out_cnn.md"
    assert selftrain_table.main(["--records", str(tmp_path), "--out", str(out)]) == 0
    text = out.read_text()
    assert "| CNN-MFCC (pseudo-label prior 0.5) | raw score |" in text
    assert "| CNN-MFCC | raw score |" not in text
