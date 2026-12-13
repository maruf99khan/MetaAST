"""zeroshot.AudioSetScorer (EfficientAT / PaSST path) with a fake network: no weights needed."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import zeroshot  # noqa: E402


def test_scorer_resamples_and_scores_aircraft_classes():
    seen = {}

    def net(x):
        seen["shape"] = tuple(x.shape)
        logits = torch.full((len(x), 527), -10.0)
        logits[:, 338] = 5.0  # "Propeller, airscrew"
        return logits, torch.ones(len(x), 7)

    sc = zeroshot.AudioSetScorer(net, torch.device("cpu"))
    waves = [np.zeros(80000, np.float32) for _ in range(3)]
    scores, emb = sc(waves)
    assert seen["shape"] == (3, 160000)  # 5 s at 16 kHz -> 32 kHz
    assert emb.shape == (3, 7) and scores["zs_max"].shape == (3,)
    assert np.allclose(scores["zs_max"], 1 / (1 + np.exp(-5)), atol=1e-5)
    assert scores["zs_aircraft"].max() < 1e-3  # the single "Aircraft" class (335) stays low
