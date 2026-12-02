"""PyTorch port of the published AeroSonicDB CNN-MFCC baseline.

Reference: aerosonicdb/models/mfcc/cnn.py (branch report-results-2023), Keras:

    Conv2D(32, 3x3, relu, valid) -> MaxPool(3x3, stride 2, same) -> Dropout(0.4)
    Conv2D(32, 3x3, relu, valid) -> MaxPool(3x3, stride 2, same) -> Dropout(0.4)
    Conv2D(32, 2x2, relu, valid) -> MaxPool(2x2, stride 2, same) -> Dropout(0.4)
    Flatten -> Dense(32, relu) -> Dropout(0.4) -> Dense(1, sigmoid)
    Adam(lr=1e-3), binary cross-entropy, batch 216, 50 epochs,
    class_weight='balanced', no validation split, no early stopping.

Input is (batch, 216 frames, 13 MFCC). Keras' "same" max-pooling pads
asymmetrically (extra padding at the end) with -inf; ``_TFSamePool`` copies that,
so the flatten size is 32 x 26 x 1 = 832, as in Keras. Weights use Glorot-uniform
with zero biases, the Keras defaults. The model returns logits; apply a sigmoid
for probabilities.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from metaast.features import FRAMES_PER_SEGMENT, N_MFCC


class _TFSamePool(nn.Module):
    def __init__(self, k: int, s: int):
        super().__init__()
        self.k, self.s = k, s

    def forward(self, x):
        pads = []
        for size in (x.shape[-1], x.shape[-2]):  # F.pad order: last dim first
            total = max((math.ceil(size / self.s) - 1) * self.s + self.k - size, 0)
            pads += [total // 2, total - total // 2]
        x = F.pad(x, pads, value=float("-inf"))
        return F.max_pool2d(x, self.k, self.s)


class CNNMFCC(nn.Module):
    def __init__(self, n_frames: int = FRAMES_PER_SEGMENT, n_mfcc: int = N_MFCC, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), _TFSamePool(3, 2), nn.Dropout(dropout),
            nn.Conv2d(32, 32, 3), nn.ReLU(), _TFSamePool(3, 2), nn.Dropout(dropout),
            nn.Conv2d(32, 32, 2), nn.ReLU(), _TFSamePool(2, 2), nn.Dropout(dropout),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.features(torch.zeros(1, 1, n_frames, n_mfcc)).shape[1]
        self.head = nn.Sequential(nn.Linear(flat, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))
        self.flat_dim = flat
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, frames, n_mfcc) or (B, 1, frames, n_mfcc). Returns logits (B,)."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.head(self.features(x)).squeeze(-1)


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    # Keras Adam defaults: beta1 0.9, beta2 0.999, epsilon 1e-7.
    return torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-7)
