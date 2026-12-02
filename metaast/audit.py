"""Metadata leakage audit (proposal Section 4 and rule 6.4).

Each feature group is fed, alone, to a small classifier on the official folds.
Groups built from Class A or B fields should predict the label almost perfectly
(this proves the audit is wired correctly). Groups built from Class C context
should not: if the context-only model's validation ROC-AUC exceeds the pre-set
limit (0.70), rule 6.4 removes the most predictive fields and re-runs.

Protocol (proposal 6.1): for official fold k as test, fold k+1 (1 after 5) is
validation, the other three train the model. Only rows with train_test == "train"
are used; the held-out test split is never touched by the audit.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from metaast import fields as F

CONTEXT_GATE = 0.70  # pre-registered limit on context-only validation ROC-AUC (rule 6.4)
LEAK_EXPECTED = 0.90  # A/B groups below this suggest the audit is mis-wired


@dataclass
class Group:
    name: str
    klass: str  # "A", "B" or "C"
    cols: list[str]
    model: str = "mlp"  # "mlp" or "logreg"
    gate: bool = False  # the context-only gate group
    note: str = ""


@dataclass
class AuditResult:
    summary: pd.DataFrame
    per_fold: pd.DataFrame
    gate: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def _expand_cyclic(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Replace hour/month with sin/cos pairs; return frame and new column list."""
    out = df.copy()
    new_cols = []
    for c in cols:
        if c in F.CLASS_C_CYCLIC:
            period = F.CLASS_C_CYCLIC[c]
            v = pd.to_numeric(out[c], errors="coerce")
            out[f"{c}_sin"] = np.sin(2 * np.pi * v / period)
            out[f"{c}_cos"] = np.cos(2 * np.pi * v / period)
            new_cols += [f"{c}_sin", f"{c}_cos"]
        else:
            new_cols.append(c)
    return out, new_cols


def _is_categorical(df: pd.DataFrame, col: str) -> bool:
    if col in F.CLASS_C_CATEGORICAL or col == "filename_hex":
        return True
    if col in F.CLASS_A_NUMERIC or col in F.CLASS_B or col in F.WEATHER_FIELDS:
        return False
    if col.endswith("_sin") or col.endswith("_cos"):
        return False
    return not pd.api.types.is_numeric_dtype(df[col])


def _make_model(kind: str, cat_cols: list[str], num_cols: list[str], seed: int) -> Pipeline:
    transformers = []
    if cat_cols:
        transformers.append((
            "cat",
            make_pipeline(
                SimpleImputer(strategy="constant", fill_value="__missing__"),
                OneHotEncoder(handle_unknown="ignore", max_categories=64),
            ),
            cat_cols,
        ))
    if num_cols:
        transformers.append((
            "num",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                StandardScaler(),
            ),
            num_cols,
        ))
    pre = ColumnTransformer(transformers, sparse_threshold=0.0)
    if kind == "logreg":
        clf = LogisticRegression(max_iter=2000, random_state=seed)
    else:
        clf = MLPClassifier(
            hidden_layer_sizes=(32,), alpha=1e-3, max_iter=500, random_state=seed
        )
    return Pipeline([("pre", pre), ("clf", clf)])


def _prep_frame(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    sub, cols2 = _expand_cyclic(df, cols)
    sub = sub[cols2].copy()
    cat = [c for c in cols2 if _is_categorical(sub, c)]
    num = [c for c in cols2 if c not in cat]
    for c in cat:
        sub[c] = sub[c].astype(object).where(sub[c].notna(), None).astype(str)
        sub.loc[sub[c].isin(["None", "nan"]), c] = np.nan
    for c in num:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    return sub, cat, num


# ---------------------------------------------------------------------------
# groups
# ---------------------------------------------------------------------------
def default_groups(df: pd.DataFrame, context_fields: list[str] | None = None) -> list[Group]:
    """Audit groups, keeping only columns present in df."""
    have = set(df.columns)
    ctx = [c for c in (context_fields or F.CLASS_C_BASE + F.WEATHER_FIELDS) if c in have]
    groups = [
        Group("duration_only", "B", ["duration"], model="logreg",
              note="artefact demonstration (proposal Table: duration-only LR)"),
        Group("artefacts_all_B", "B", [c for c in F.CLASS_B if c in have]),
        Group("aircraft_fields_A", "A", [c for c in F.CLASS_A if c in have],
              note="leakage demonstration (aircraft-fields-only MLP)"),
        Group("context_C", "C", ctx, gate=True, note="shortcut gate for M2 (rule 6.4)"),
        Group("sensor_C", "C", [c for c in ["mic", "location"] if c in have]),
        Group("time_C", "C", [c for c in ["hour", "month"] if c in have]),
        Group("weather_C", "C", [c for c in F.WEATHER_FIELDS if c in have]),
    ]
    for c in ctx:
        groups.append(Group(f"field_{c}", "C", [c]))
    return [g for g in groups if g.cols]


# ---------------------------------------------------------------------------
# cross-validation
# ---------------------------------------------------------------------------
def fold_plan(folds: list[int]) -> list[tuple[int, int, list[int]]]:
    """(test, val, train) triples: val is the next fold, wrapping around."""
    folds = sorted(folds)
    plan = []
    for i, k in enumerate(folds):
        v = folds[(i + 1) % len(folds)]
        plan.append((k, v, [f for f in folds if f not in (k, v)]))
    return plan


def _score(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def run_group(df: pd.DataFrame, y: np.ndarray, folds: pd.Series, g: Group,
              seeds: list[int]) -> pd.DataFrame:
    X, cat, num = _prep_frame(df, g.cols)
    rows = []
    for test_k, val_k, train_ks in fold_plan(sorted(folds.dropna().unique().tolist())):
        tr = folds.isin(train_ks).to_numpy()
        va = (folds == val_k).to_numpy()
        te = (folds == test_k).to_numpy()
        for seed in seeds:
            model = _make_model(g.model, cat, num, seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(X[tr], y[tr])
            pv = model.predict_proba(X[va])[:, 1]
            pt = model.predict_proba(X[te])[:, 1]
            va_auc, va_ap = _score(y[va], pv)
            te_auc, te_ap = _score(y[te], pt)
            rows.append(dict(group=g.name, test_fold=int(test_k), val_fold=int(val_k),
                             seed=seed, val_roc_auc=va_auc, val_ap=va_ap,
                             test_roc_auc=te_auc, test_ap=te_ap,
                             n_train=int(tr.sum()), n_test=int(te.sum())))
    return pd.DataFrame(rows)


def _verdict(g: Group, val_auc: float, test_auc: float) -> str:
    if g.klass in ("A", "B"):
        if test_auc >= LEAK_EXPECTED:
            return "leaks label (expected; never an input)"
        return "WARNING: expected near 1.0, check audit wiring"
    if val_auc > CONTEXT_GATE:
        return f"FAIL: above {CONTEXT_GATE:.2f}, apply rule 6.4" if g.gate else f"above {CONTEXT_GATE:.2f}: shortcut risk"
    return "pass" if g.gate else "low"


def summarise(per_fold: pd.DataFrame, groups: list[Group]) -> pd.DataFrame:
    by = {g.name: g for g in groups}
    agg = per_fold.groupby("group", sort=False).agg(
        val_roc_auc=("val_roc_auc", "mean"), val_roc_auc_std=("val_roc_auc", "std"),
        val_roc_auc_max_fold=("val_roc_auc", "max"),
        test_roc_auc=("test_roc_auc", "mean"), test_roc_auc_std=("test_roc_auc", "std"),
        test_ap=("test_ap", "mean"), test_ap_std=("test_ap", "std"),
    ).reset_index()
    agg.insert(1, "class", [by[n].klass for n in agg["group"]])
    agg.insert(2, "fields", [" ".join(by[n].cols) for n in agg["group"]])
    agg.insert(3, "model", [by[n].model for n in agg["group"]])
    agg["verdict"] = [_verdict(by[n], v, t) for n, v, t in
                      zip(agg["group"], agg["val_roc_auc"], agg["test_roc_auc"])]
    return agg


def run_audit(df: pd.DataFrame, seeds: list[int] = (0, 1, 2),
              context_fields: list[str] | None = None) -> AuditResult:
    """Run every group on the CV part of df, then apply rule 6.4 if needed."""
    cv = df[F.is_train(df)].reset_index(drop=True)
    y = F.label_of(cv)
    folds = F.fold_of(cv)
    if folds.isna().any():
        raise ValueError(f"{int(folds.isna().sum())} train rows have no numeric fold")
    seeds = list(seeds)

    groups = default_groups(cv, context_fields)
    per_fold = pd.concat([run_group(cv, y, folds, g, seeds) for g in groups], ignore_index=True)
    summary = summarise(per_fold, groups)

    # Rule 6.4: drop the most predictive context field until the gate passes.
    gate_row = summary.loc[summary["group"] == "context_C"]
    ctx = next((g.cols for g in groups if g.gate), [])
    history = []
    if not gate_row.empty:
        val = float(gate_row["val_roc_auc"].iloc[0])
        history.append(dict(fields=list(ctx), val_roc_auc=val))
        single = summary[summary["group"].str.startswith("field_")].set_index("group")["val_roc_auc"]
        remaining = list(ctx)
        step = 0
        while val > CONTEXT_GATE and len(remaining) > 1:
            step += 1
            ranked = sorted(remaining, key=lambda c: -single.get(f"field_{c}", 0.0))
            drop = ranked[0]
            remaining = [c for c in remaining if c != drop]
            g = Group(f"context_C_rule64_step{step}_minus_{drop}", "C", remaining, gate=True,
                      note=f"rule 6.4 re-run after removing {drop}")
            pf = run_group(cv, y, folds, g, seeds)
            per_fold = pd.concat([per_fold, pf], ignore_index=True)
            groups.append(g)
            val = float(pf["val_roc_auc"].mean())
            history.append(dict(fields=list(remaining), dropped=drop, val_roc_auc=val))
        summary = summarise(per_fold, groups)
        passed = val <= CONTEXT_GATE
        gate = dict(
            limit=CONTEXT_GATE,
            initial_fields=list(ctx),
            initial_val_roc_auc=history[0]["val_roc_auc"],
            passed=passed,
            approved_context_fields=list(remaining) if passed else [],
            rule_6_4_applied=len(history) > 1,
            history=history,
        )
    else:
        gate = dict(limit=CONTEXT_GATE, passed=False, approved_context_fields=[],
                    error="no context fields found")

    # Wiring check: A and B demonstrations must leak.
    ab = summary[summary["class"].isin(["A", "B"])]
    gate["wiring_ok"] = bool((ab["test_roc_auc"] >= LEAK_EXPECTED).all()) if not ab.empty else False
    gate["seeds"] = seeds
    return AuditResult(summary=summary, per_fold=per_fold, gate=gate)


# ---------------------------------------------------------------------------
# split sanity checks (proposal 6.6) and hex_id overlap (Section 4)
# ---------------------------------------------------------------------------
def split_checks(df: pd.DataFrame, segment_s: float = 5.0) -> dict:
    out: dict = {}
    y = F.label_of(df)
    split = df[F.SPLIT].astype(str).str.strip().str.lower()
    fold = df[F.FOLD].astype(str)
    bucket = np.where(split == "train", "fold_" + fold, split)

    out["n_clips"] = int(len(df))
    out["clips_per_bucket"] = {
        str(b): dict(n=int((bucket == b).sum()), aircraft=int(y[bucket == b].sum()))
        for b in sorted(set(bucket))
    }

    dup = df[F.FILENAME].duplicated(keep=False)
    out["duplicate_filenames"] = int(dup.sum())

    if F.SESSION in df.columns:
        per_sess = pd.Series(bucket).groupby(df[F.SESSION].astype(str).to_numpy()).nunique()
        leaky = per_sess[per_sess > 1]
        out["sessions"] = int(len(per_sess))
        out["sessions_in_multiple_buckets"] = int(len(leaky))
        out["sessions_in_multiple_buckets_examples"] = leaky.index[:10].tolist()
    else:
        out["sessions"] = None
        out["sessions_in_multiple_buckets"] = None
        out["note_session"] = "no 'session' column; session overlap not checked"

    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce")
        tr, te = d[split == "train"], d[split == "test"]
        if len(tr) and len(te):
            out["last_train_date"] = str(tr.max().date())
            out["first_test_date"] = str(te.min().date())
            out["test_after_train"] = bool(te.min() > tr.max())

    if F.DURATION in df.columns:
        dur = pd.to_numeric(df[F.DURATION], errors="coerce")
        out["duration_by_class"] = {
            ("aircraft" if k == 1 else "background"): dict(
                min=float(dur[y == k].min()), median=float(dur[y == k].median()),
                max=float(dur[y == k].max()))
            for k in (0, 1) if (y == k).any()
        }
        out["clips_shorter_than_segment"] = int((dur < segment_s).sum())

    if F.HEX_ID in df.columns:
        ac = df[(y == 1)].copy()
        ac_bucket = pd.Series(bucket[y == 1], index=ac.index)
        hx = ac[F.HEX_ID].astype(str)
        n_buckets = ac_bucket.groupby(hx).nunique()
        multi = n_buckets[n_buckets > 1]
        out["hex_ids_aircraft"] = int(hx.nunique())
        out["hex_ids_in_multiple_buckets"] = int(len(multi))
        out["aircraft_clips_with_hex_in_other_bucket"] = int(hx.isin(multi.index).sum())
        tr_hex = set(hx[split[y == 1] == "train"])
        te_hex = set(hx[split[y == 1] == "test"])
        out["test_hex_ids_seen_in_train"] = int(len(te_hex & tr_hex))
        out["test_hex_ids"] = int(len(te_hex))
        # hex x bucket count matrix size is small; keep the top offenders
        top = ac.assign(b=ac_bucket).groupby(hx)["b"].agg(lambda s: sorted(set(s)))
        top = top[top.map(len) > 1].sort_values(key=lambda s: -s.map(len)).head(10)
        out["hex_overlap_examples"] = {k: v for k, v in top.items()}
    else:
        out["note_hex"] = "no 'hex_id' column; overlap not checked"

    hard_fail = []
    if out["duplicate_filenames"]:
        hard_fail.append("duplicate filenames")
    if out.get("sessions_in_multiple_buckets"):
        hard_fail.append("sessions span several folds/splits")
    if out.get("clips_shorter_than_segment"):
        hard_fail.append(f"clips shorter than {segment_s:g} s would need padding")
    out["hard_failures"] = hard_fail
    return out
