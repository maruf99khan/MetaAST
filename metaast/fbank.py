"""AST log-mel front-end: 16 kHz, 128 mel bins, 25 ms window, 10 ms hop, 512 frames,
normalised with the AudioSet statistics of the MIT AST checkpoint.

Uses transformers' ASTFeatureExtractor, which calls torchaudio's Kaldi fbank when
torchaudio is installed (as on Kaggle) and a numpy implementation otherwise.
A 5-s segment gives 498 frames; the extractor fills the remaining 14 frames identically
for every segment, so this carries no label information.
"""
from __future__ import annotations

import numpy as np
import torch

from .segments import SR

N_MELS = 128
N_FRAMES = 512

_fe = None


def _extractor():
    global _fe
    if _fe is None:
        from transformers import ASTFeatureExtractor

        # Defaults match MIT/ast-finetuned-audioset-10-10-0.4593 (mean -4.2677393, std 4.5689974).
        _fe = ASTFeatureExtractor(sampling_rate=SR, num_mel_bins=N_MELS, max_length=N_FRAMES)
    return _fe


def logmel(wave: np.ndarray) -> torch.Tensor:
    """(n_samples,) float32 at 16 kHz -> (512, 128) float tensor."""
    out = _extractor()(wave.astype(np.float32), sampling_rate=SR, return_tensors="np")
    return torch.from_numpy(np.asarray(out["input_values"][0], dtype=np.float32))


def spec_augment(x: torch.Tensor, max_f: int = 24, max_t: int = 48, n_masks: int = 1) -> torch.Tensor:
    """SpecAugment on a batch (B, T, F): one frequency and one time mask per example."""
    x = x.clone()
    b, t, f = x.shape
    for i in range(b):
        for _ in range(n_masks):
            fw = int(torch.randint(0, max_f + 1, ()))
            f0 = int(torch.randint(0, max(1, f - fw + 1), ()))
            x[i, :, f0:f0 + fw] = 0.0
            tw = int(torch.randint(0, max_t + 1, ()))
            t0 = int(torch.randint(0, max(1, t - tw + 1), ()))
            x[i, t0:t0 + tw, :] = 0.0
    return x
