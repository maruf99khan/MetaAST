"""Synthetic sample_meta.csv with the real AeroSonicDB column layout (tests only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

AIRCRAFT_COLS = ["hex_id", "reg", "altitude", "airframe", "engtype", "engnum", "shortdesc",
                 "typedesig", "manu", "model", "engmanu", "engmodel", "engfamily",
                 "fueltype", "propmanu", "propmodel", "mtow"]


def make_meta(n_sessions: int = 60, per_session: int = 10, seed: int = 0,
              hour_leak: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hexes = [f"{rng.integers(0, 16**6):06x}" for _ in range(40)]
    rows = []
    for s in range(n_sessions):
        split = "test" if s >= n_sessions - 6 else "train"
        fold = (s % 5) + 1 if split == "train" else "test"  # GUESS for test rows
        day = pd.Timestamp("2022-12-01") + pd.Timedelta(days=s)
        loc, mic = int(rng.integers(0, 2)), int(rng.integers(0, 2))
        for i in range(per_session):
            y = int(rng.random() < 0.33)
            hour = int(rng.integers(6, 19))
            if hour_leak:
                hour = int(rng.integers(6, 10)) if y else int(rng.integers(14, 19))
            t = f"{hour:02d}-{rng.integers(0, 60):02d}-{rng.integers(0, 60):02d}"
            hx = hexes[rng.integers(0, len(hexes))] if y else "000000"
            dur = float(rng.uniform(18, 60)) if y else float(rng.uniform(8, 10))
            r = {"train-test": split, "fold": fold,
                 "filename": f"{hx}_{day.date()}_{t}_{loc}_{mic}_{s}_{i}.wav",
                 "date": str(day.date()), "time": t, "location": loc, "mic": mic,
                 "class": y, "subclass": int(rng.integers(1, 4)) if y else 0,
                 "session": s, "offset": float(rng.uniform(0, 2)), "duration": dur,
                 "file_length": dur + float(rng.uniform(2, 4))}
            for c in AIRCRAFT_COLS:
                if c == "hex_id":
                    r[c] = hx if y else np.nan
                elif c in ("altitude", "mtow", "engnum"):
                    r[c] = float(rng.integers(500, 3000)) if y else 0
                else:
                    r[c] = f"{c}_{rng.integers(0, 4)}" if y else np.nan
            rows.append(r)
    return pd.DataFrame(rows)
