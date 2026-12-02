"""Field classes and column handling for AeroSonicDB sample_meta.csv.

Owned by the leakage-audit work. Other modules (data.py, train.py) import the
constants and helpers below instead of hard-coding column names.

Field classes follow the proposal (Section 4, leakage audit plan):

  A  defined only for aircraft      -> auxiliary targets (M1) only, never inputs
  B  recording artefacts            -> never used; removed by fixed 5-s segments
  C  label-independent context      -> model input (M2) only after the audit gate
  D  grouping keys                  -> splitting and leakage checks only

Column names were taken from the dataset authors' own loader code
(github.com/aerosonicdb/AeroSonicDB-YPAD0523, main branch): the raw header uses
"train-test", "fold", "filename", "date", "time", "location", "mic", "class",
"subclass", "offset", "duration", ... After normalise_columns() the split column
is "train_test". In that code, background rows carry 0 (not NaN) in aircraft
fields such as altitude and mtow, and filenames start with the aircraft hex id
("000000" for background).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# --- core column names (after normalise_columns) ---------------------------
FILENAME = "filename"
LABEL = "class"
FOLD = "fold"
SPLIT = "train_test"
SESSION = "session"
SUBCLASS = "subclass"
HEX_ID = "hex_id"
DATE = "date"
TIME = "time"
OFFSET = "offset"
DURATION = "duration"
FILE_LENGTH = "file_length"

# --- field classes -----------------------------------------------------------
# Class A: aircraft attributes, defined only when the label is aircraft.
CLASS_A = [
    "hex_id", "reg", "altitude", "airframe", "engtype", "engnum", "shortdesc",
    "typedesig", "manu", "model", "engmanu", "engmodel", "engfamily",
    "fueltype", "propmanu", "propmodel", "mtow", "subclass",
]
# Class A fields that are numeric (everything else is treated as categorical).
CLASS_A_NUMERIC = ["altitude", "engnum", "mtow"]

# Class B: recording artefacts. "filename_hex" is derived (hex prefix of the
# filename, all zeros for background).
CLASS_B = ["duration", "file_length", "offset", "filename_hex"]

# Class C: label-independent context. hour and month are derived from date/time.
CLASS_C_BASE = ["mic", "location", "hour", "month"]
CLASS_C_CATEGORICAL = ["mic", "location"]
CLASS_C_CYCLIC = {"hour": 24, "month": 12}

# Class D: grouping keys.
CLASS_D = ["session", "fold", "train_test", "hex_id"]

# Weather columns written by scripts/fetch_weather.py (hourly ERA5 via Open-Meteo).
WEATHER_FIELDS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
]
WEATHER_KEYS = ["location", "date", "hour"]

# Values that mean "aircraft" / "background" in the class column.
_POSITIVE = {"1", "aircraft", "true", "yes"}
_NEGATIVE = {"0", "background", "false", "no", "silence"}


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and strip headers, and turn '-' and spaces into '_'.

    "train-test" becomes "train_test". Returns a copy.
    """
    out = df.copy()
    out.columns = [re.sub(r"[\s\-]+", "_", str(c).strip().lower()) for c in out.columns]
    return out


def label_of(df: pd.DataFrame) -> np.ndarray:
    """Binary label as int64, 1 = aircraft, 0 = background.

    Accepts 0/1 integers, floats, or strings such as "aircraft"/"background".
    Raises ValueError on any value it cannot map, so a schema change is loud.
    """
    col = df[LABEL]
    vals = col.astype(str).str.strip().str.lower()
    vals = vals.str.replace(r"\.0+$", "", regex=True)  # "1.0" -> "1"
    pos = vals.isin(_POSITIVE)
    neg = vals.isin(_NEGATIVE)
    bad = ~(pos | neg)
    if bad.any():
        raise ValueError(
            f"Unrecognised values in '{LABEL}': {sorted(vals[bad].unique())[:10]}"
        )
    return pos.to_numpy().astype(np.int64)


def _parse_hour(t: pd.Series) -> pd.Series:
    # Accept "09-05-46", "09:05:46", "9:05", "090546", or numeric hours.
    s = t.astype(str).str.strip()
    hh = s.str.extract(r"^(\d{1,2})[-:.]")[0]
    compact = s.str.extract(r"^(\d{2})\d{4}$")[0]
    hh = hh.fillna(compact)
    numeric = pd.to_numeric(s, errors="coerce")
    hh = pd.to_numeric(hh, errors="coerce").fillna(numeric)
    return hh


def add_time_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Add integer 'hour' (0-23) and 'month' (1-12) from the date/time columns.

    Also normalises 'date' to a YYYY-MM-DD string, which is the weather join key.
    Times are used as given in the CSV (no timezone conversion here).
    Returns a copy; raises ValueError if any row cannot be parsed.
    """
    out = df.copy()
    dates = pd.to_datetime(out[DATE].astype(str).str.strip(), errors="coerce")
    hours = _parse_hour(out[TIME])
    bad = dates.isna() | hours.isna() | (hours < 0) | (hours > 23)
    if bad.any():
        sample = out.loc[bad, [DATE, TIME]].head(5).to_dict("records")
        raise ValueError(f"Could not parse date/time for {int(bad.sum())} rows, e.g. {sample}")
    out[DATE] = dates.dt.strftime("%Y-%m-%d")
    out["hour"] = hours.astype(np.int64)
    out["month"] = dates.dt.month.astype(np.int64)
    return out


def add_artefact_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived Class B columns (currently 'filename_hex'). Returns a copy."""
    out = df.copy()
    stem = out[FILENAME].astype(str).str.split("_").str[0]
    out["filename_hex"] = stem
    return out


def load_meta(path: str) -> pd.DataFrame:
    """Read sample_meta.csv and apply normalise_columns + add_time_fields."""
    df = pd.read_csv(path)
    df = normalise_columns(df)
    df = add_time_fields(df)
    df = add_artefact_fields(df)
    return df


def is_train(df: pd.DataFrame) -> pd.Series:
    """Rows in the cross-validation part (train_test == 'train')."""
    return df[SPLIT].astype(str).str.strip().str.lower().eq("train")


def fold_of(df: pd.DataFrame) -> pd.Series:
    """Fold as nullable int (NaN for rows without a numeric fold)."""
    return pd.to_numeric(df[FOLD], errors="coerce").astype("Int64")
