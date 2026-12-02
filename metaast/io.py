"""Run outputs: results/runs/{variant}/{variant}_f{fold}_s{seed}.json and ..._pred.csv."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

PRED_COLUMNS = ["split", "filename", "window_start", "label", "score"]


def run_name(variant: str, fold: int, seed: int) -> str:
    return f"{variant}_f{fold}_s{seed}"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def write_run(out_dir: str, name: str, summary: dict, pred: pd.DataFrame) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp, pp = out / f"{name}.json", out / f"{name}_pred.csv"
    jp.write_text(json.dumps(summary, indent=2, default=float))
    pred[PRED_COLUMNS].to_csv(pp, index=False)
    return jp, pp
