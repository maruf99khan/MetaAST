#!/usr/bin/env python
"""Environmental test set evaluator.

  inspect   check the env audio and label mapping (run once on the real data)
  score     score an existing env prediction file (<run>_env_pred.csv)

Model inference happens in the training scripts through
``metaast.envset.score_env(predict_fn, ...)``, which writes the prediction file;
this script only reads it, so every model is scored by the same code.

Examples
  python scripts/eval_env.py inspect --data_dir /kaggle/input/aerosonicdb-v112
  python scripts/eval_env.py score --pred results/runs/cnn_mfcc/cnn_mfcc_f1_s0_env_pred.csv \
      --threshold_from results/runs/cnn_mfcc/cnn_mfcc_f1_s0.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metaast import envset  # noqa: E402


def cmd_inspect(a):
    import soundfile as sf

    mapping = a.mapping or os.path.join(a.data_dir, "environment_class_mappings.csv")
    raw = pd.read_csv(mapping, dtype=str)
    print(f"{mapping}: {raw.shape[0]} rows, columns {list(raw.columns)}")
    labels = envset.load_env_labels(mapping)
    tot = {"0": 0, "1": 0, "ignore": 0}
    ok = True
    for fname, lab in labels.items():
        path = os.path.join(a.data_dir, "env_audio", fname)
        info = sf.info(path)
        n_grid = int(info.frames // (info.samplerate * envset.SEGMENT_SECONDS))
        counts = {k: int((lab == k).sum()) for k in tot}
        for k in tot:
            tot[k] += counts[k]
        match = "OK" if n_grid == len(lab) else "MISMATCH"
        ok &= n_grid == len(lab)
        print(f"{fname}: {info.duration / 3600:.3f} h, {info.samplerate} Hz, {info.channels} ch, "
              f"{n_grid} grid segments, {len(lab)} labels [{match}], counts {counts}")
    kept = tot["0"] + tot["1"]
    print(f"total: {sum(tot.values())} labelled segments "
          f"({sum(tot.values()) * 5 / 3600:.2f} h), ignore {tot['ignore']}, "
          f"kept {kept}, aircraft {tot['1']} ({tot['1'] / max(kept, 1):.1%})")
    if not ok:
        print("WARNING: grid/label count mismatch; score_env uses the shorter of the two.")


def cmd_score(a):
    df = pd.read_csv(a.pred)
    thr = a.threshold
    if a.threshold_from:
        with open(a.threshold_from) as f:
            val = json.load(f)["val"]
        # env scores are 5-s segments, so use the window-level validation threshold
        thr = val.get("window_threshold", val["threshold"])
    m = envset.env_metrics(df, threshold=thr)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(m, f, indent=2)
    print(json.dumps(m, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect")
    i.add_argument("--data_dir", required=True)
    i.add_argument("--mapping")
    s = sub.add_parser("score")
    s.add_argument("--pred", required=True)
    s.add_argument("--threshold", type=float, help="decision threshold chosen on the validation fold")
    s.add_argument("--threshold_from", help="run JSON whose validation threshold to use (window-level if present)")
    s.add_argument("--out")
    a = p.parse_args()
    {"inspect": cmd_inspect, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
