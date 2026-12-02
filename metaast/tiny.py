"""Synthetic AeroSonicDB-shaped data for the --tiny CPU smoke test. Not for any reported number."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .segments import SR


def make_tiny_dataset(root: str, clips_per_fold: int = 4, seed: int = 0) -> tuple[str, str, str]:
    """Writes sample_meta.csv, weather.csv and wav/*.npy under root. Returns their paths."""
    rng = np.random.default_rng(seed)
    root_p = Path(root)
    wav = root_p / "wav"
    wav.mkdir(parents=True, exist_ok=True)
    rows = []
    session = 0
    for fold in ["1", "2", "3", "4", "5", "test"]:
        session += 1
        for k in range(clips_per_fold):
            is_ac = k % 2 == 0
            dur = rng.uniform(8, 12) if is_ac else rng.uniform(8, 10)
            t = np.arange(int(dur * SR)) / SR
            x = 0.05 * rng.standard_normal(t.size)
            if is_ac:
                x += 0.3 * np.sin(2 * np.pi * rng.uniform(80, 300) * t)
            name = f"{'1' if is_ac else '0'}_tiny_{fold}_{k}.wav"
            np.save(wav / (Path(name).stem + ".npy"), x.astype(np.float32))
            hour = int(rng.integers(0, 24))
            rows.append({
                "filename": name, "class": int(is_ac), "subclass": 1 if is_ac else 0,
                "train-test": "test" if fold == "test" else "train",
                "fold": fold if fold != "test" else "", "session": f"s{session}",
                "location": int(rng.integers(0, 3)), "mic": int(rng.integers(1, 3)),
                "date": "2023-05-%02d" % int(rng.integers(1, 29)), "time": f"{hour:02d}:30:00",
                "offset": 0, "duration": round(dur, 2), "file_length": round(dur, 2),
                "engtype": rng.choice(["Jet", "Turboprop", "Piston"]) if is_ac else np.nan,
                "engnum": int(rng.choice([1, 2, 4])) if is_ac else np.nan,
                "mtow": float(rng.uniform(2e3, 8e4)) if is_ac else np.nan,
                "altitude": float(rng.uniform(500, 5000)) if is_ac else np.nan,
            })
    meta = pd.DataFrame(rows)
    meta_p = root_p / "sample_meta.csv"
    meta.to_csv(meta_p, index=False)
    w = meta[["location", "date", "time"]].copy()
    w["hour"] = w["time"].str[:2].astype(int)
    w = w.drop(columns="time").drop_duplicates(["location", "date", "hour"])
    for c, lo, hi in [("temperature_2m", 5, 35), ("relative_humidity_2m", 20, 100), ("wind_speed_10m", 0, 40),
                      ("wind_direction_10m", 0, 360), ("precipitation", 0, 2)]:
        w[c] = rng.uniform(lo, hi, len(w))
    weather_p = root_p / "weather.csv"
    w.to_csv(weather_p, index=False)
    return str(meta_p), str(weather_p), str(wav)
