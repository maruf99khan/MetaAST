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
              mapping_csv: str | None = None, sr: int = 22050, batch_size: int = 64,
              keep_ignore: bool = False) -> pd.DataFrame:
    """Run ``predict_fn`` over env segments (non-ignore by default; full chronological grid if ``keep_ignore=True``).

    When ``keep_ignore=True``, ignored transition windows are preserved chronologically with ``label = -1``
    and ``label_raw = "ignore"`` so downstream EM/HMM/median filters run strictly on the uninterrupted
    5-s timeline and apply the scoring mask ONLY when computing evaluation metrics.
    """
    rows, buf = [], []

    def flush():
        if not buf:
            return
        probs = np.asarray(predict_fn(np.stack([b[3] for b in buf])), dtype=np.float64).reshape(-1)
        for (f, s, lab, _), p in zip(buf, probs):
            lab_int = -1 if lab == "ignore" else int(lab)
            if keep_ignore:
                rows.append((f, float(s * SEGMENT_SECONDS), lab_int, str(lab), float(p), f"{f}#{s // BLOCK_SEGMENTS}"))
            else:
                rows.append((f, float(s * SEGMENT_SECONDS), lab_int, float(p), f"{f}#{s // BLOCK_SEGMENTS}"))
        buf.clear()

    for item in iter_env_segments(data_dir, mapping_csv, sr=sr, keep_ignore=keep_ignore):
        buf.append(item)
        if len(buf) == batch_size:
            flush()
    flush()
    cols = (["filename", "window_start", "label", "label_raw", "score", "block"]
            if keep_ignore else ["filename", "window_start", "label", "score", "block"])
    return pd.DataFrame(rows, columns=cols).assign(split="env")


def score_env_full_grid(predict_fn: Callable[[np.ndarray], np.ndarray], data_dir: str,
                        mapping_csv: str | None = None, sr: int = 22050, batch_size: int = 64) -> pd.DataFrame:
    """Score ALL nominal 5-s windows chronologically (4,320 on AeroSonicDB v1.1.2) without dropping ignored positions."""
    return score_env(predict_fn, data_dir, mapping_csv=mapping_csv, sr=sr, batch_size=batch_size, keep_ignore=True)


def evaluate_env_adaptation(df: pd.DataFrame, prior_src: float = 0.5, event_windows: float = 6.0,
                            median_k: int = 5, causal_prior: float | None = None) -> dict:
    """Evaluate raw, EM, median, offline HMM, and strictly causal forward-only HMM chronologically per recording.

    CRITICAL INVARIANTS:
      1. Adaptation runs on ALL chronologically ordered rows in each recording (including ``label == -1``
         ignored positions) and is 100% blind to labels/masks. Only AFTER producing all window posteriors
         are rows restricted to ``label >= 0`` for metric computation.
      2. ``hmm_causal`` uses strictly forward-only filtering with ``site_prior=causal_prior`` (defaults to
         ``prior_src``) so future windows ``t+1..T`` NEVER influence ``t`` either through backward smoothing
         OR through full-recording EM prior estimation.
    """
    from scipy.ndimage import median_filter
    from sklearn.metrics import average_precision_score, f1_score, log_loss
    from metaast import adapt

    if len(df) == 0:
        raise ValueError("evaluate_env_adaptation requires a non-empty DataFrame")
    if not (0.0 < float(prior_src) < 1.0):
        raise ValueError(f"prior_src must be strictly in (0, 1), got {prior_src!r}")
    d = df.sort_values(["filename", "window_start"], kind="mergesort").reset_index(drop=True)
    n_total = len(d)
    raw_scores_in = d["score"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(raw_scores_in)):
        raise ValueError("Non-finite scores passed to evaluate_env_adaptation")
    scored_mask = d["label"].to_numpy(dtype=int) >= 0

    raw_p = np.clip(raw_scores_in, 1e-6, 1.0 - 1e-6)
    em_p = np.zeros(n_total, dtype=np.float64)
    med_p = np.zeros(n_total, dtype=np.float64)
    hmm_off_p = np.zeros(n_total, dtype=np.float64)
    hmm_causal_p = np.zeros(n_total, dtype=np.float64)

    per_rec: dict[str, dict] = {}
    n_clamped = 0
    n_saturated = 0
    n_clamped_causal = 0
    n_saturated_causal = 0

    for rec, g in d.groupby("filename", sort=True):
        idx = g.index.to_numpy()
        pr = raw_p[idx]
        # Blind adaptation on complete recording grid (NEVER inspects labels or ignore mask!)
        thr_em, pi_em = adapt.em_prior(pr, prior_src=prior_src)
        num = (pi_em / prior_src) * pr
        den = num + ((1.0 - pi_em) / (1.0 - prior_src)) * (1.0 - pr)
        em_p[idx] = np.clip(num / den, 1e-6, 1.0 - 1e-6)
        med_p[idx] = median_filter(pr, size=int(median_k), mode="nearest")

        diag_off = adapt.hmm_posterior_diagnostics(pr, prior_src=prior_src, event_windows=event_windows, causal=False)
        diag_cau = adapt.hmm_posterior_diagnostics(
            pr,
            prior_src=prior_src,
            event_windows=event_windows,
            site_prior=(prior_src if causal_prior is None else float(causal_prior)),
            causal=True,
        )
        hmm_off_p[idx] = diag_off["posterior"]
        hmm_causal_p[idx] = diag_cau["posterior"]
        n_clamped += int(diag_off["clamped_flag"])
        n_saturated += int(diag_off["stationary_saturated"])
        n_clamped_causal += int(diag_cau["clamped_flag"])
        n_saturated_causal += int(diag_cau["stationary_saturated"])

        # Mask ONLY for scoring
        ym = g["label"].to_numpy(dtype=int)
        sm = ym >= 0
        ys = ym[sm]
        n_sc = int(sm.sum())
        scored_hours = n_sc * (SEGMENT_SECONDS / 3600.0)
        rec_stats = {
            "n_total": int(len(idx)),
            "n_scored": n_sc,
            "n_ignored": int(len(idx) - n_sc),
            "scored_hours": float(scored_hours),
            "true_share_scored": float(ys.mean()) if n_sc else float("nan"),
            "em_prior_full_grid": float(pi_em),
            "em_thr": float(thr_em),
            "hmm_clamped": bool(diag_off["clamped_flag"]),
            "hmm_stationary_saturated": bool(diag_off["stationary_saturated"]),
            "hmm_causal_clamped": bool(diag_cau["clamped_flag"]),
            "hmm_causal_stationary_saturated": bool(diag_cau["stationary_saturated"]),
        }
        for name, arr in (("raw_05", pr[sm]), ("em", em_p[idx][sm]), ("median", med_p[idx][sm]),
                          ("hmm_offline", hmm_off_p[idx][sm]), ("hmm_causal", hmm_causal_p[idx][sm])):
            if n_sc == 0:
                rec_stats[name] = {
                    "ap": float("nan"),
                    "fp_win_per_scored_h": float("nan"),
                    "fpr": float("nan"),
                    "fnr": float("nan"),
                    "f1": float("nan"),
                    "brier": float("nan"),
                }
                continue
            hat = arr >= 0.5
            pos = ys == 1
            neg = ys == 0
            n_pos = int(pos.sum())
            n_neg = int(neg.sum())
            fp = int((hat & neg).sum())
            fn = int((~hat & pos).sum())
            rec_stats[name] = {
                "ap": float(average_precision_score(ys, arr)) if (n_pos > 0 and n_neg > 0) else float("nan"),
                "fp_win_per_scored_h": float(fp / scored_hours) if (n_neg > 0 and scored_hours > 0.0) else float("nan"),
                "fpr": float(fp / n_neg) if n_neg > 0 else float("nan"),
                "fnr": float(fn / n_pos) if n_pos > 0 else float("nan"),
                "f1": float(f1_score(ys, hat, zero_division=0)),
                "brier": float(np.mean((arr - ys) ** 2)),
            }
        per_rec[str(rec)] = rec_stats

    def _safe_nanmean(vals: list[float]) -> float:
        a = np.asarray(vals, dtype=np.float64)
        valid = a[np.isfinite(a)]
        return float(valid.mean()) if len(valid) else float("nan")

    y_all = d.loc[scored_mask, "label"].to_numpy(dtype=int)
    n_scored_all = int(scored_mask.sum())
    scored_hours_all = float(n_scored_all * (SEGMENT_SECONDS / 3600.0))
    pooled = {}
    for name, vec in (("raw_05", raw_p[scored_mask]), ("em", em_p[scored_mask]), ("median", med_p[scored_mask]),
                      ("hmm_offline", hmm_off_p[scored_mask]), ("hmm_causal", hmm_causal_p[scored_mask])):
        if n_scored_all == 0:
            pooled[name] = {
                "ap": float("nan"),
                "brier": float("nan"),
                "nll": float("nan"),
                "fp_win_per_scored_h_pooled": float("nan"),
                "fp_win_per_scored_h_rec_mean": float("nan"),
                "fnr_pooled": float("nan"),
                "fnr_rec_mean": float("nan"),
                "f1_pooled": float("nan"),
            }
            continue
        hat = vec >= 0.5
        pos = y_all == 1
        neg = y_all == 0
        n_pos = int(pos.sum())
        n_neg = int(neg.sum())
        fp = int((hat & neg).sum())
        fn = int((~hat & pos).sum())
        pooled[name] = {
            "ap": float(average_precision_score(y_all, vec)) if (n_pos > 0 and n_neg > 0) else float("nan"),
            "brier": float(np.mean((vec - y_all) ** 2)),
            "nll": float(log_loss(y_all, np.clip(vec, 1e-6, 1.0 - 1e-6), labels=[0, 1])),
            "fp_win_per_scored_h_pooled": float(fp / scored_hours_all) if (n_neg > 0 and scored_hours_all > 0.0) else float("nan"),
            "fp_win_per_scored_h_rec_mean": _safe_nanmean([r[name]["fp_win_per_scored_h"] for r in per_rec.values()]),
            "fnr_pooled": float(fn / n_pos) if n_pos > 0 else float("nan"),
            "fnr_rec_mean": _safe_nanmean([r[name]["fnr"] for r in per_rec.values()]),
            "f1_pooled": float(f1_score(y_all, hat, zero_division=0)),
        }
    return {
        "n_total_windows": int(n_total),
        "n_scored_windows": n_scored_all,
        "n_ignored_windows": int(n_total - n_scored_all),
        "n_recordings": int(len(per_rec)),
        "hmm_clamped_count": int(n_clamped),
        "hmm_saturated_count": int(n_saturated),
        "hmm_causal_clamped_count": int(n_clamped_causal),
        "hmm_causal_saturated_count": int(n_saturated_causal),
        "pooled": pooled,
        "per_recording": per_rec,
    }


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
