import numpy as np
import pytest

from metaast.segments import SEG_LEN, HOP_LEN, SR, random_crop_start, window_starts


def test_windows_cover_clip_without_padding():
    n = int(8.3 * SR)
    starts = window_starts(n)
    assert starts[0] == 0 and starts[-1] == n - SEG_LEN
    assert all(s + SEG_LEN <= n for s in starts)
    assert all(b - a <= HOP_LEN for a, b in zip(starts, starts[1:]))


def test_exact_length_gives_one_window():
    assert window_starts(SEG_LEN) == [0]


def test_short_clip_is_rejected_not_padded():
    with pytest.raises(ValueError):
        window_starts(SEG_LEN - 1)
    with pytest.raises(ValueError):
        random_crop_start(SEG_LEN - 1, np.random.default_rng(0))


def test_random_crop_in_range():
    rng = np.random.default_rng(0)
    n = 10 * SR
    for _ in range(100):
        s = random_crop_start(n, rng)
        assert 0 <= s <= n - SEG_LEN
