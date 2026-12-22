"""Fixed 5-second segmentation. Segments are never padded (removes the clip-length shortcut)."""
from __future__ import annotations

import numpy as np

SR = 16_000
SEG_SEC = 5.0
HOP_SEC = 2.5
SEG_LEN = int(SR * SEG_SEC)
HOP_LEN = int(SR * HOP_SEC)


def _check(n_samples: int, seg_len: int) -> None:
    if n_samples < seg_len:
        raise ValueError(
            f"Clip has {n_samples} samples, shorter than one {seg_len}-sample segment. "
            "Padding is not allowed; check the clip (shortest clip should be 8 s)."
        )


def random_crop_start(n_samples: int, rng: np.random.Generator, seg_len: int = SEG_LEN) -> int:
    """Training: one random 5-s crop per clip per epoch."""
    _check(n_samples, seg_len)
    return int(rng.integers(0, n_samples - seg_len + 1))


def window_starts(n_samples: int, seg_len: int = SEG_LEN, hop: int = HOP_LEN) -> list[int]:
    """Evaluation: 5-s windows with a 2.5-s hop. A final window aligned to the clip end is
    added when the hop grid leaves a tail, so the whole clip is covered without padding."""
    _check(n_samples, seg_len)
    starts = list(range(0, n_samples - seg_len + 1, hop))
    last = n_samples - seg_len
    if starts[-1] != last:
        starts.append(last)
    return starts


def non_overlapping_starts(n_samples: int, seg_len: int = SEG_LEN) -> list[int]:
    """Strict complete non-overlapping blocks (no tail overlap, e.g. 12 s -> [0, 5 s]; <5 s -> [])."""
    if seg_len <= 0:
        raise ValueError(f"seg_len must be positive, got {seg_len!r}")
    if n_samples < seg_len:
        return []
    return list(range(0, n_samples - seg_len + 1, seg_len))
