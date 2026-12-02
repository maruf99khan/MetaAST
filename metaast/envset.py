"""AeroSonicDB environmental test set: 6 one-hour urban recordings labelled every 5 s.

Layout and label convention follow the dataset authors' own extractor
(aerosonicdb/features/extract_env_mfccs.py, branch report-results-2023):

* audio: ``<data_dir>/env_audio/{n}_AUDIO.wav`` for n = 1..6
* labels: ``<data_dir>/environment_class_mappings.csv`` with one column per
  recording, named "0".."5" (column n-1 holds recording n); row s is the label of
  the non-overlapping 5-s segment starting at 5*s seconds; values "0", "1" or
  "ignore". Segments run from 0 to floor(len / 5 s); the partial tail is dropped.
* "ignore" segments (transitions) are excluded, as in the paper and proposal 5.1.

The layout above is taken from the reference code, not from inspecting the files:
run ``python scripts/eval_env.py inspect`` on the real data once to confirm it.

The evaluator is model-agnostic: ``score_env`` takes a ``predict_fn`` that maps a
batch of 5-s waveforms (B, samples) at ``sr`` Hz to aircraft probabilities (B,).
"""
from __future__ import annotations

import os
import warnings
from typing import Callable, Iterator

import numpy as np
import pandas as pd

SEGMENT_SECONDS = 5
N_RECORDINGS = 6
BLOCK_SEGMENTS = 12  # 1-minute blocks for the paired block bootstrap (proposal 6.3)


def env_filename(n: int) -> str:
    return f"{n}_AUDIO.wav"


def load_env_labels(mapping_csv: str) -> dict[str, np.ndarray]:
    """Map each env filename to its per-segment labels as strings ("0", "1", "ignore")."""
    df = pd.read_csv(mapping_csv, dtype=str)
    out = {}
    for n in range(1, N_RECORDINGS + 1):
        col = str(n - 1)
        if col not in df.columns:
            raise KeyError(f"column {col!r} missing from {mapping_csv}; columns are {list(df.columns)}")
        labels = df[col].dropna().str.strip().str.lower()
        # Labels can be stored as "0.0"/"1.0" if the CSV was re-saved; normalise.
        labels = labels.replace({"0.0": "0", "1.0": "1"})
        bad = set(labels.unique()) - {"0", "1", "ignore"}
        if bad:
            raise ValueError(f"unexpected labels {bad} in column {col}")
        out[env_filename(n)] = labels.to_numpy()
    return out


def _load(path: str, sr: int) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def iter_env_segments(data_dir: str, mapping_csv: str | None = None, sr: int = 22050,
                      keep_ignore: bool = False) -> Iterator[tuple[str, int, str, np.ndarray]]:
    """Yield (filename, segment index, label, waveform) on the dataset's 5-s grid."""
    mapping_csv = mapping_csv or os.path.join(data_dir, "environment_class_mappings.csv")
    labels = load_env_labels(mapping_csv)
    seg = SEGMENT_SECONDS * sr
    for fname, lab in labels.items():
        y = _load(os.path.join(data_dir, "env_audio", fname), sr)
        n_audio = len(y) // seg
        if n_audio != len(lab):
            warnings.warn(f"{fname}: {n_audio} full 5-s segments in audio but {len(lab)} labels; "
                          f"using the first {min(n_audio, len(lab))}")
        for s in range(min(n_audio, len(lab))):
            if lab[s] == "ignore" and not keep_ignore:
                continue
            yield fname, s, lab[s], y[s * seg:(s + 1) * seg]


def score_env(predict_fn: Callable[[np.ndarray], np.ndarray], data_dir: str,
              mapping_csv: str | None = None, sr: int = 22050, batch_size: int = 64) -> pd.DataFrame:
    """Run ``predict_fn`` over every non-ignore env segment.

    Returns a DataFrame with the run-file columns (filename, window_start, label,
    score) plus ``block`` (recording + 1-minute block id) for the block bootstrap.
    """
    rows, buf = [], []

    def flush():
        if not buf:
            return
        probs = np.asarray(predict_fn(np.stack([b[3] for b in buf])), dtype=np.float64).reshape(-1)
        for (f, s, lab, _), p in zip(buf, probs):
            rows.append((f, float(s * SEGMENT_SECONDS), int(lab), float(p), f"{f}#{s // BLOCK_SEGMENTS}"))
        buf.clear()

    for item in iter_env_segments(data_dir, mapping_csv, sr=sr):
        buf.append(item)
        if len(buf) == batch_size:
            flush()
    flush()
    return pd.DataFrame(rows, columns=["filename", "window_start", "label", "score", "block"]).assign(split="env")


def env_metrics(df: pd.DataFrame, threshold: float | None = None) -> dict:
    """Segment-level metrics on the environmental set (AP, ROC-AUC, FNR at 5% FPR).

    ``threshold`` must come from the validation fold (proposal 6.2); when given,
    macro-F1 and FNR at that threshold are added.
    """
    from metaast import metrics

    y = df["label"].to_numpy().astype(int)
    p = df["score"].to_numpy().astype(float)
    out = {"n_segments": int(len(y)), "n_positive": int(y.sum()),
           "positive_rate": float(y.mean()) if len(y) else float("nan"),
           "ap": metrics.average_precision(y, p), "roc_auc": metrics.roc_auc(y, p),
           "fnr_at_5fpr": metrics.fnr_at_fpr(y, p, 0.05)}
    if threshold is not None:
        out["threshold"] = float(threshold)
        out.update(metrics.f1_fnr_at_threshold(y, p, threshold))
    out["ap_per_recording"] = {f: metrics.average_precision(g["label"], g["score"])
                               for f, g in df.groupby("filename") if g["label"].nunique() == 2}
    return out
