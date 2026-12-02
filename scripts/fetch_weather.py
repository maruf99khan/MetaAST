#!/usr/bin/env python
"""Fetch hourly ERA5 weather for each recording site from Open-Meteo (CPU, internet ON).

Usage (Kaggle CPU notebook with internet, then save weather.csv as dataset
aerosonicdb-weather):

    python scripts/fetch_weather.py \
        --meta /kaggle/input/aerosonicdb-v112/sample_meta.csv \
        --locations /kaggle/input/aerosonicdb-v112/locations.json \
        --out /kaggle/working/weather.csv

Output columns: location, date (YYYY-MM-DD), hour, temperature_2m,
relative_humidity_2m, wind_speed_10m, wind_direction_10m, precipitation.
Joined to clips on (location, date, hour). Hours are in --timezone, which must
match the timezone of the date/time columns in sample_meta.csv (check the
dataset README). If locations.json cannot be parsed, pass coordinates with
--coords "0=-34.79,138.63;1=..." using the location codes from sample_meta.csv.

Data: ERA5 reanalysis (Hersbach et al., 2020) via the Open-Meteo historical
API (Zippenfenig, 2023); attribution required.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaast import fields as F  # noqa: E402

API = "https://archive-api.open-meteo.com/v1/archive"
LAT_KEYS = ("lat", "latitude", "lattitude")  # AeroSonicDB locations.json spells it "lattitude"
LON_KEYS = ("lon", "lng", "long", "longitude")
ID_KEYS = ("location", "id", "code", "loc", "index", "location_id")


def _find(d: dict, keys) -> object:
    low = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        if k in low:
            return low[k]
    return None


def parse_locations(obj) -> dict[str, tuple[float, float]]:
    """Best-effort parse of locations.json into {code: (lat, lon)}.

    Handles {code: {lat, lon, ...}}, [{id, lat, lon}, ...] and nesting under a
    single top-level key. Returns {} if nothing recognisable is found.
    """
    out: dict[str, tuple[float, float]] = {}

    def visit(node, key=None):
        if isinstance(node, dict):
            lat, lon = _find(node, LAT_KEYS), _find(node, LON_KEYS)
            if lat is not None and lon is not None:
                ident = _find(node, ID_KEYS)
                ident = key if ident is None else ident
                if ident is not None:
                    out[str(ident)] = (float(lat), float(lon))
                return
            for k, v in node.items():
                visit(v, k)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                visit(v, str(i))  # an id key inside the item wins over the index

    visit(obj)
    return out


def parse_coords(s: str) -> dict[str, tuple[float, float]]:
    out = {}
    for part in s.split(";"):
        if part.strip():
            k, v = part.split("=")
            lat, lon = v.split(",")
            out[k.strip()] = (float(lat), float(lon))
    return out


def fetch(lat: float, lon: float, start: str, end: str, tz: str, model: str | None,
          session: requests.Session | None = None, retries: int = 4) -> pd.DataFrame:
    params = dict(latitude=lat, longitude=lon, start_date=start, end_date=end,
                  hourly=",".join(F.WEATHER_FIELDS), timezone=tz,
                  wind_speed_unit="ms")
    if model:
        params["models"] = model
    s = session or requests.Session()
    for attempt in range(retries):
        r = s.get(API, params=params, timeout=60)
        if r.status_code == 200:
            break
        time.sleep(2 ** attempt)
    r.raise_for_status()
    h = r.json()["hourly"]
    t = pd.to_datetime(pd.Series(h["time"]))
    df = pd.DataFrame({c: h[c] for c in F.WEATHER_FIELDS})
    df.insert(0, "hour", t.dt.hour.to_numpy())
    df.insert(0, "date", t.dt.strftime("%Y-%m-%d").to_numpy())
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--locations", help="locations.json from the dataset")
    ap.add_argument("--coords", help='override, e.g. "0=-34.79,138.63;1=-34.80,138.62"')
    ap.add_argument("--timezone", default="Australia/Adelaide",
                    help="timezone of sample_meta date/time (GUESS: local time at "
                         "Parafield, Adelaide; confirm in the dataset README)")
    ap.add_argument("--model", default="era5", help='Open-Meteo model; "" for the default best mix')
    ap.add_argument("--out", default="weather.csv")
    args = ap.parse_args(argv)

    df = F.load_meta(args.meta)
    coords: dict[str, tuple[float, float]] = {}
    if args.locations:
        with open(args.locations) as fh:
            coords = parse_locations(json.load(fh))
    if args.coords:
        coords.update(parse_coords(args.coords))

    codes = sorted(df["location"].astype(str).unique())
    missing = [c for c in codes if c not in coords]
    if missing:
        print(f"No coordinates for location codes {missing}. Parsed: {coords}. "
              f"Pass --coords.", file=sys.stderr)
        return 2

    frames = []
    sess = requests.Session()
    for code in codes:
        dates = df.loc[df["location"].astype(str) == code, "date"]
        start, end = dates.min(), dates.max()
        lat, lon = coords[code]
        print(f"location {code}: ({lat}, {lon}) {start}..{end}")
        w = fetch(lat, lon, start, end, args.timezone, args.model or None, sess)
        w = w[w["date"].isin(set(dates))]
        w.insert(0, "location", code)
        frames.append(w)

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(args.out, index=False)

    keys = df[["location", "date", "hour"]].astype(str).drop_duplicates()
    have = out[["location", "date", "hour"]].astype(str)
    matched = keys.merge(have, how="inner").shape[0]
    n_nan = int(out[F.WEATHER_FIELDS].isna().any(axis=1).sum())
    print(f"wrote {len(out)} hourly rows to {args.out}; clip hours covered {matched}/{len(keys)}; "
          f"rows with NaN values {n_nan}")
    return 0 if matched == len(keys) else 1


if __name__ == "__main__":
    sys.exit(main())
