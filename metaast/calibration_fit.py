"""Grouped source-only calibration (Temperature Scaling and Platt Scaling) with strict split disjointness."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit


def fit_source_calibrators(
    logits_cal: np.ndarray,
    y_cal: np.ndarray,
    groups_cal: np.ndarray | list,
    train_groups: set,
    selection_groups: set | None = None,
) -> dict:
    """Fit class-balanced Temperature Scaling and Platt (slope + intercept) on strictly disjoint source groups.

    Raises ``ValueError`` if ANY calibration group overlaps ``train_groups`` or ``selection_groups``,
    or if either class is absent from the calibration set.
    """
    z = np.asarray(logits_cal, dtype=np.float64).reshape(-1)
    y_in = np.asarray(y_cal).reshape(-1)
    g_arr = np.asarray(groups_cal).reshape(-1)
    if not (len(z) == len(y_in) == len(g_arr)):
        raise ValueError(
            f"Length mismatch in fit_source_calibrators: logits={len(z)}, y={len(y_in)}, groups={len(g_arr)}"
        )
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(y_in))):
        raise ValueError("Non-finite logits or labels passed to fit_source_calibrators")
    y_int = y_in.astype(int)
    if not np.array_equal(y_in, y_int) or not set(np.unique(y_int)).issubset({0, 1}):
        raise ValueError(f"fit_source_calibrators requires binary y_cal in {{0, 1}}, got {np.unique(y_in)}")
    y = y_int.astype(np.float64)

    g_set = {str(g) for g in g_arr}
    tr_set = {str(g) for g in train_groups}
    overlap_tr = g_set & tr_set
    if overlap_tr:
        raise ValueError(f"Calibration groups overlap training groups: {sorted(overlap_tr)[:5]}")
    if selection_groups is not None:
        sel_set = {str(g) for g in selection_groups}
        overlap_sel = g_set & sel_set
        if overlap_sel:
            raise ValueError(f"Calibration groups overlap model-selection groups: {sorted(overlap_sel)[:5]}")

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Calibration requires both classes, got n_pos={n_pos}, n_neg={n_neg}")

    # Equal class weights (effective balanced prior = 0.5, invariant to clip-length imbalance)
    w = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)

    def _bce(zt: np.ndarray) -> float:
        return float(np.sum(w * (np.maximum(zt, 0.0) - zt * y + np.log1p(np.exp(-np.abs(zt))))))

    # 1. Temperature Scaling: z / T (T > 0)
    res_t = minimize_scalar(lambda T: _bce(z / T), bounds=(0.25, 10.0), method="bounded")
    t_ok = bool(res_t.success and np.isfinite(res_t.x))
    T_opt = float(res_t.x) if t_ok else 1.0

    # 2. Platt Scaling: a * z + b (a > 0)
    res_p = minimize(
        lambda ab: _bce(ab[0] * z + ab[1]) + 1e-6 * (ab[0] - 1.0) ** 2 + 1e-6 * ab[1] ** 2,
        x0=np.array([1.0 / T_opt, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.05, 10.0), (-10.0, 10.0)],
    )
    p_ok = bool(res_p.success and np.all(np.isfinite(res_p.x)))
    a_opt, b_opt = (float(res_p.x[0]), float(res_p.x[1])) if p_ok else (1.0, 0.0)

    return {
        "n_samples": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_groups": int(len(g_set)),
        "effective_prior": 0.5,
        "temperature": {"T": T_opt, "cal_loss": _bce(z / T_opt), "converged": t_ok, "fallback_used": (not t_ok)},
        "platt": {"a": a_opt, "b": b_opt, "cal_loss": _bce(a_opt * z + b_opt), "converged": p_ok, "fallback_used": (not p_ok)},
        "raw_cal_loss": _bce(z),
    }


def apply_calibrator(logits: np.ndarray, params: dict, method: str) -> np.ndarray:
    """Apply saved ``raw``, ``temperature``, or ``platt`` calibration to logits -> probabilities."""
    z = np.asarray(logits, dtype=np.float64)
    if method == "raw":
        return expit(z)
    if method == "temperature":
        return expit(z / float(params["temperature"]["T"]))
    if method == "platt":
        return expit(float(params["platt"]["a"]) * z + float(params["platt"]["b"]))
    raise ValueError(f"Unknown calibration method: {method!r}")


def save_calibrator(params: dict, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(params, indent=2), encoding="utf-8")
    return p


def load_calibrator(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
