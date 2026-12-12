"""Class C context fields: weather join and encoding into per-field values for M2/FiLM/late fusion.

Each field has a kind:
  cat     categorical, embedded by lookup (index 0 = unseen level)
  cyclic  periodic number (hour, month, wind direction), encoded as sin/cos
  num     standardised number
Missing values are flagged in a boolean mask; the model swaps in a learned "missing" token.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import fields as F

# name -> (kind, period for cyclic)
FIELD_KINDS: dict[str, tuple[str, float]] = {
    "mic": ("cat", 0),
    "location": ("cat", 0),
    "hour": ("cyclic", 24),
    "month": ("cyclic", 12),
    "temperature_2m": ("num", 0),
    "relative_humidity_2m": ("num", 0),
    "wind_speed_10m": ("num", 0),
    "wind_direction_10m": ("cyclic", 360),
    "precipitation": ("num", 0),
    # Positive control only (train.py --pos_control): a synthetic field that agrees with the label on a set share of
    # clips. Never part of a field group, so "all" and the audit never include it.
    "pos_ctrl": ("cat", 0),
}
POS_CONTROL = "pos_ctrl"

FIELD_GROUPS = {
    "sensor": ["mic", "location"],
    "time": ["hour", "month"],
    "weather": list(F.WEATHER_FIELDS),
}
FIELD_GROUPS["all"] = FIELD_GROUPS["sensor"] + FIELD_GROUPS["time"] + FIELD_GROUPS["weather"]


def resolve_fields(groups: str) -> list[str]:
    """'all' or a comma list of groups/fields, e.g. 'sensor,time'."""
    out: list[str] = []
    for g in groups.split(","):
        g = g.strip()
        names = FIELD_GROUPS.get(g, [g])
        for n in names:
            if n not in FIELD_KINDS:
                raise ValueError(f"Unknown context field '{n}'")
            if n in F.CLASS_A or n in F.CLASS_B:
                raise ValueError(f"'{n}' is Class A/B and may never be a model input")
            if n not in out:
                out.append(n)
    return out


def join_weather(df: pd.DataFrame, weather_csv: str | None) -> pd.DataFrame:
    """Left-join hourly weather on (location, date, hour). Unmatched rows keep NaN (-> missing).
    weather.csv columns: location, date (YYYY-MM-DD), hour, plus F.WEATHER_FIELDS.
    df["date"] must already be YYYY-MM-DD (fields.add_time_fields does this)."""
    df = df.copy()
    if not weather_csv:
        for w in F.WEATHER_FIELDS:
            df[w] = np.nan
        return df
    w = pd.read_csv(weather_csv)
    keys = list(F.WEATHER_KEYS)
    w["date"] = w["date"].astype(str)
    w["location"] = w["location"].astype(str)
    w["hour"] = pd.to_numeric(w["hour"]).astype(np.int64)
    left = df.assign(location=df["location"].astype(str), hour=df["hour"].astype(np.int64))
    merged = left.merge(w[keys + F.WEATHER_FIELDS], on=keys, how="left", validate="many_to_one")
    df[F.WEATHER_FIELDS] = merged[F.WEATHER_FIELDS].to_numpy()
    return df


@dataclass
class ContextSpec:
    names: list[str]
    kinds: list[str] = field(default_factory=list)
    periods: list[float] = field(default_factory=list)
    vocab: dict[str, dict[str, int]] = field(default_factory=dict)
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, train_df: pd.DataFrame, names: list[str]) -> "ContextSpec":
        """Vocabularies and standardisation come from the training folds only."""
        spec = cls(names=list(names))
        for n in names:
            kind, period = FIELD_KINDS[n]
            spec.kinds.append(kind)
            spec.periods.append(float(period))
            col = train_df[n]
            if kind == "cat":
                levels = sorted(col.dropna().astype(str).unique())
                spec.vocab[n] = {lv: i + 1 for i, lv in enumerate(levels)}  # 0 = unseen
            elif kind == "num":
                v = pd.to_numeric(col, errors="coerce")
                spec.mean[n] = float(np.nanmean(v)) if v.notna().any() else 0.0
                sd = float(np.nanstd(v)) if v.notna().any() else 1.0
                spec.std[n] = sd if sd > 0 else 1.0
        return spec

    def n_levels(self, name: str) -> int:
        return len(self.vocab.get(name, {})) + 1

    def encode(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """-> values (N, F) float32 and missing (N, F) bool.
        cat: level index; cyclic: raw value / period (in [0, 1)); num: standardised value."""
        n = len(df)
        vals = np.zeros((n, len(self.names)), dtype=np.float32)
        miss = np.zeros((n, len(self.names)), dtype=bool)
        for j, (name, kind, period) in enumerate(zip(self.names, self.kinds, self.periods)):
            col = df[name]
            if kind == "cat":
                s = col.astype("string")
                idx = s.map(lambda v: self.vocab[name].get(str(v), 0) if pd.notna(v) else 0)
                vals[:, j] = idx.to_numpy(dtype=np.float32)
                miss[:, j] = s.isna().to_numpy()
            else:
                v = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64)
                miss[:, j] = np.isnan(v)
                v = np.nan_to_num(v, nan=0.0)
                if kind == "cyclic":
                    vals[:, j] = (v % period) / period
                else:
                    vals[:, j] = (v - self.mean[name]) / self.std[name]
        return vals, miss


def add_pos_control(df: pd.DataFrame, agree: float, label_col: str = "y", seed: int = 0) -> pd.DataFrame:
    """M2 positive control (DECISIONS 17): add a synthetic context field equal to the label on a share ``agree`` of the
    clips and to the other class elsewhere. The draw depends only on ``seed`` and the clip order by filename, so every
    fold and training seed sees the same field. It tests whether the gates *can* open when a field carries label
    information; it is never a real input."""
    if not 0.5 < agree <= 1.0:
        raise ValueError(f"pos_control agreement must be in (0.5, 1], got {agree}")
    df = df.copy()
    order = np.argsort(df[F.FILENAME].astype(str).to_numpy(), kind="stable")
    flip = np.empty(len(df), dtype=bool)
    flip[order] = np.random.default_rng(seed).random(len(df)) >= agree
    y = df[label_col].astype(int).to_numpy()
    df[POS_CONTROL] = np.where(flip, 1 - y, y).astype(str)
    return df
