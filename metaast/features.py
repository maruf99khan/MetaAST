"""MFCC features for the CNN-MFCC baseline.

Constants match the published AeroSonicDB baseline (Downward & Nordby, 2023),
code branch ``report-results-2023`` of github.com/aerosonicdb/AeroSonicDB-YPAD0523,
``aerosonicdb/features/extract_mfccs.py``:

    sr = 22050, 5-s segments, n_mfcc = 13, n_fft = 2048, hop = 512
    -> 216 frames x 13 coefficients per segment, no normalisation.

Two ways of cutting segments live here:

* ``published_segments`` reproduces the authors' cut exactly: non-overlapping
  5-s segments and the last, shorter stub zero-padded to 5 s. Use it only for
  the reproduction check, because padding leaks clip length (Class B).
* ``frame_windows`` cuts 216-frame windows out of the MFCC of the whole clip,
  never padding, for the MetaAST protocol (random crop for training, 5-s
  windows with a 2.5-s hop for evaluation). Window placement comes from
  ``metaast.segments``, applied on the MFCC frame axis.
"""
from __future__ import annotations

import math
import os

import numpy as np

SAMPLE_RATE = 22050
SEGMENT_SECONDS = 5
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
SAMPLES_PER_SEGMENT = SAMPLE_RATE * SEGMENT_SECONDS
FRAMES_PER_SEGMENT = math.ceil(SAMPLES_PER_SEGMENT / HOP_LENGTH)  # 216


def clip_path(data_dir: str, class_value, filename: str) -> str:
    """Audio layout of AeroSonicDB v1.1.2: audio/<class>/<filename>."""
    return os.path.join(data_dir, "audio", str(class_value), filename)


def load_audio(path: str, offset: float | None = None, duration: float | None = None) -> np.ndarray:
    """Load mono audio at 22.05 kHz, as ``librosa.load`` does in the reference code."""
    import librosa

    kw = {}
    if offset is not None and not (isinstance(offset, float) and math.isnan(offset)):
        kw["offset"] = float(offset)
    if duration is not None and not (isinstance(duration, float) and math.isnan(duration)):
        kw["duration"] = float(duration)
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True, **kw)
    assert sr == SAMPLE_RATE
    return y.astype(np.float32)


def mfcc(y: np.ndarray) -> np.ndarray:
    """MFCC of a waveform, returned as (frames, 13) like the reference code."""
    import librosa

    m = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return m.T.astype(np.float32)


def published_segments(y: np.ndarray) -> np.ndarray:
    """Exact reproduction of the authors' segmentation (pads the last stub).

    Returns an array (n_segments, 216, 13).
    """
    n = int(np.ceil(len(y) / SAMPLES_PER_SEGMENT))
    out = []
    for s in range(n):
        seg = y[s * SAMPLES_PER_SEGMENT:(s + 1) * SAMPLES_PER_SEGMENT]
        if len(seg) < SAMPLES_PER_SEGMENT:
            seg = np.pad(seg, (0, SAMPLES_PER_SEGMENT - len(seg)))
        m = mfcc(seg)
        if len(m) == FRAMES_PER_SEGMENT:
            out.append(m)
    return np.stack(out) if out else np.zeros((0, FRAMES_PER_SEGMENT, N_MFCC), np.float32)


def seconds_to_frame(t: float) -> int:
    return int(round(t * SAMPLE_RATE / HOP_LENGTH))


def frame_windows(clip_mfcc: np.ndarray, hop_seconds: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """5-s windows with a 2.5-s hop over a whole-clip MFCC (never padded).

    Returns (windows (n, 216, 13), window start times in seconds).
    """
    from metaast.segments import window_starts

    starts = window_starts(len(clip_mfcc), seg_len=FRAMES_PER_SEGMENT, hop=seconds_to_frame(hop_seconds))
    wins = np.stack([clip_mfcc[s:s + FRAMES_PER_SEGMENT] for s in starts])
    return wins, np.array([s * HOP_LENGTH / SAMPLE_RATE for s in starts], dtype=np.float32)


def random_frame_crop(clip_mfcc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from metaast.segments import random_crop_start

    s = random_crop_start(len(clip_mfcc), rng, seg_len=FRAMES_PER_SEGMENT)
    return clip_mfcc[s:s + FRAMES_PER_SEGMENT]
