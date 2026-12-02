#!/usr/bin/env python
"""Resample AeroSonicDB clips to 16 kHz mono float32 .npy files (CPU only).

Usage (Kaggle CPU notebook, then save /kaggle/working/wav16k as dataset
aerosonicdb-wav16k):

    python scripts/prepare_audio.py \
        --meta /kaggle/input/aerosonicdb-v112/sample_meta.csv \
        --audio_dir /kaggle/input/aerosonicdb-v112/audio \
        --out /kaggle/working/wav16k --workers 4

For each row of sample_meta.csv it reads {audio_dir}/{class}/{filename} (the
layout of audio.zip; falls back to a recursive search by filename), keeps the
labelled region [offset, offset + duration] exactly as the dataset authors'
loader does, mixes to mono, resamples to 16 kHz with a polyphase filter and
writes {out}/{filename stem}.npy. Nothing is padded or trimmed to a fixed
length: 5-s segmentation happens in the data loader.

A manifest (_manifest.csv) records samples, seconds and any problems. Clips
shorter than 5 s after cropping are flagged, since they would need padding.
"""
from __future__ import annotations

import argparse
import os
import sys
from math import gcd
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaast import fields as F  # noqa: E402

TARGET_SR = 16000
SEGMENT_S = 5.0


def resample(x: np.ndarray, sr_in: int, sr_out: int = TARGET_SR) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def load_region(path: str, offset: float | None, duration: float | None) -> tuple[np.ndarray, int]:
    info = sf.info(path)
    sr = info.samplerate
    start = int(round((offset or 0.0) * sr))
    frames = -1 if duration is None or np.isnan(duration) else int(round(duration * sr))
    x, sr = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def _index_audio(audio_dir: str) -> dict[str, str]:
    idx = {}
    for root, _, files in os.walk(audio_dir):
        for f in files:
            if f.lower().endswith((".wav", ".flac")):
                idx.setdefault(f, os.path.join(root, f))
    return idx


def _job(args):
    row, audio_dir, out_dir, index, force = args
    fn = row["filename"]
    stem = os.path.splitext(fn)[0]
    dst = os.path.join(out_dir, stem + ".npy")
    rec = dict(filename=fn, npy=stem + ".npy", status="ok", sr_in=None,
               n_samples=None, seconds=None)
    if os.path.exists(dst) and not force:
        x = np.load(dst, mmap_mode="r")
        rec.update(status="exists", n_samples=int(x.shape[0]), seconds=x.shape[0] / TARGET_SR)
        return rec
    path = os.path.join(audio_dir, str(row["class_dir"]), fn)
    if not os.path.exists(path):
        path = index.get(fn)
    if not path:
        rec["status"] = "missing"
        return rec
    try:
        x, sr = load_region(path, row.get("offset"), row.get("duration"))
        y = resample(x, sr)
    except Exception as e:  # keep going, report at the end
        rec["status"] = f"error: {e}"
        return rec
    np.save(dst, y)
    rec.update(sr_in=sr, n_samples=int(len(y)), seconds=len(y) / TARGET_SR)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--audio_dir", required=True, help="folder with 0/ and 1/ subfolders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no_crop", action="store_true",
                    help="keep the whole file instead of [offset, offset+duration]")
    ap.add_argument("--limit", type=int, help="only the first N rows (smoke test)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    df = F.normalise_columns(pd.read_csv(args.meta))
    if args.limit:
        df = df.head(args.limit)
    df = df.assign(class_dir=df[F.LABEL].astype(str).str.replace(r"\.0+$", "", regex=True))
    if args.no_crop or F.OFFSET not in df.columns:
        df = df.assign(offset=np.nan, duration=np.nan)
    os.makedirs(args.out, exist_ok=True)

    first = os.path.join(args.audio_dir, df["class_dir"].iloc[0], df["filename"].iloc[0])
    index = {} if os.path.exists(first) else _index_audio(args.audio_dir)

    rows = df[["filename", "class_dir", "offset", "duration"]].to_dict("records")
    jobs = [(r, args.audio_dir, args.out, index, args.force) for r in rows]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            recs = list(pool.imap(_job, jobs, chunksize=8))
    else:
        recs = [_job(j) for j in jobs]

    man = pd.DataFrame(recs)
    man["shorter_than_segment"] = man["seconds"].astype(float) < SEGMENT_S
    man.to_csv(os.path.join(args.out, "_manifest.csv"), index=False)

    bad = man[~man["status"].isin(["ok", "exists"])]
    short = man[man["shorter_than_segment"].fillna(False)]
    print(f"wrote {int((man.status == 'ok').sum())}, kept {int((man.status == 'exists').sum())}, "
          f"problems {len(bad)}, shorter than {SEGMENT_S:g} s: {len(short)}")
    print(f"seconds: min {man.seconds.min():.2f}, median {man.seconds.median():.2f}, max {man.seconds.max():.2f}")
    if len(bad):
        print(bad.head(10).to_string(index=False))
    return 1 if len(bad) or len(short) else 0


if __name__ == "__main__":
    sys.exit(main())
