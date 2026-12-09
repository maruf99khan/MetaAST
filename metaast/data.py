"""Metadata loading, the fold protocol, M1 auxiliary targets and torch datasets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import fields as F
from .context import ContextSpec, join_weather
from .fbank import logmel
from .segments import SEG_LEN, random_crop_start, window_starts

N_FOLDS = 5


# ---------------------------------------------------------------- metadata

def load_meta(meta_csv: str, weather_csv: str | None = None) -> pd.DataFrame:
    df = F.load_meta(meta_csv)  # normalised columns, hour/month, ISO date
    df["y"] = F.label_of(df)
    df = join_weather(df, weather_csv)
    return df.reset_index(drop=True)


def is_heldout(df: pd.DataFrame) -> np.ndarray:
    """Rows of the held-out test split (train_test == 'test')."""
    return df[F.SPLIT].astype(str).str.strip().str.lower().eq("test").to_numpy()


def subsample_train(df: pd.DataFrame, frac: float, seed: int = 0, label_col: str = "y",
                    key_col: str = F.FILENAME) -> pd.DataFrame:
    """Keep a fraction of the training clips, stratified by label (data-efficiency curve).

    The draw depends only on ``seed`` and ``frac``, so AST and CNN runs with the same seed see the same clips
    when given the same training rows (rows are ordered by ``key_col`` before sampling). ``frac`` >= 1 returns ``df`` unchanged.
    """
    if not 0 < frac:
        raise ValueError(f"train_frac must be > 0, got {frac}")
    if frac >= 1:
        return df
    parts = []
    for i, (_, g) in enumerate(df.sort_values(key_col).groupby(label_col, sort=True)):
        n = max(1, int(round(frac * len(g))))
        parts.append(g.sample(n=n, random_state=seed + 1000 * i))
    return pd.concat(parts).loc[lambda d: d.index.sort_values()]


def hex_grouped_folds(df: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = 0) -> pd.DataFrame:
    """Airframe-grouped folds (robustness check for the engine-type head, playbook week 3).

    The official folds are grouped by recording session, so the same aircraft (hex_id) can sit in training and test.
    Here every aircraft clip of the cross-validation part is re-assigned to a fold by its hex_id (largest groups first,
    always into the lightest fold), so no airframe appears in two folds. Background clips keep their official folds.
    The held-out test split is untouched. Sessions may now overlap for aircraft clips, so ``fold_split`` must be called
    with ``check_sessions=False``.
    """
    if F.HEX_ID not in df.columns:
        raise ValueError("hex_grouped_folds needs a hex_id column (not present in the synthetic --tiny data)")
    out = df.copy()
    ac = (~is_heldout(out)) & (out["y"].to_numpy() == 1)
    hx = out.loc[ac, F.HEX_ID].astype(str)
    counts = hx.value_counts().sample(frac=1, random_state=seed).sort_values(ascending=False, kind="stable")
    load = np.zeros(n_folds)
    assign: dict[str, int] = {}
    for h, c in counts.items():
        k = int(np.argmin(load))
        assign[h] = k + 1
        load[k] += c
    out[F.FOLD] = out[F.FOLD].astype(object)  # keep non-numeric entries ("test") untouched
    out.loc[ac, F.FOLD] = hx.map(assign).astype(int).to_numpy()
    return out


def fold_split(df: pd.DataFrame, test_fold: int, check_sessions: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Protocol 6.1: fold k is the test fold, fold k+1 (1 after 5) validates, the other three train.
    The held-out test split is excluded here and scored only with --score_heldout."""
    if not 1 <= test_fold <= N_FOLDS:
        raise ValueError("fold must be 1..5")
    cv = df[~is_heldout(df)].copy()
    fold = F.fold_of(cv)
    val_fold = test_fold % N_FOLDS + 1
    test = cv[fold == test_fold]
    val = cv[fold == val_fold]
    train = cv[(fold != test_fold) & (fold != val_fold) & fold.notna()]
    if check_sessions and F.SESSION in cv.columns:
        s_tr, s_va, s_te = (set(x[F.SESSION]) for x in (train, val, test))
        if s_tr & s_va or s_tr & s_te or s_va & s_te:
            raise RuntimeError("Recording sessions overlap between train/val/test folds (sanity check 6.6)")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------- M1 targets

ENGTYPE_CLASSES = ["jet", "turboprop", "piston"]  # others (turboshaft/helicopter, ...) ignored
# Real values in sample_meta.csv (aircraft clips): turbofan 470, turboprop 114, piston 37, turboshaft 4.
# "turbofan" and "turbojet" are jets; matching on the substring "jet" alone silently dropped all 470 turbofan clips.
ENGTYPE_ALIASES = {"jet": ("jet", "turbofan"), "turboprop": ("turboprop",), "piston": ("piston",)}
N_ALT_BANDS = 4


class AuxTargets:
    """Class A fields as auxiliary targets for aircraft clips only (-1 / NaN = ignore).

    Verified on the real data (2026-12-09): engtype is turbofan / turboprop / piston / turboshaft (turboshaft ignored); engnum is 1, 2 or 4 (two vs other);
    altitude bands are quartiles of the training aircraft clips (the proposal says four bins
    without edges; fix the edges before the λ sweep).
    """

    def __init__(self, train_df: pd.DataFrame):
        ac = train_df[train_df["y"] == 1]
        alt = pd.to_numeric(ac.get("altitude"), errors="coerce") if "altitude" in ac else pd.Series(dtype=float)
        self.alt_edges = (
            np.nanquantile(alt, [0.25, 0.5, 0.75]) if alt.notna().any() else np.array([0.0, 0.0, 0.0])
        )
        mt = np.log(pd.to_numeric(ac.get("mtow"), errors="coerce")) if "mtow" in ac else pd.Series(dtype=float)
        self.mtow_mean = float(np.nanmean(mt)) if mt.notna().any() else 0.0
        sd = float(np.nanstd(mt)) if mt.notna().any() else 1.0
        self.mtow_std = sd if sd > 0 else 1.0

    def encode(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        n = len(df)
        y = df["y"].to_numpy()
        eng = np.full(n, -1, dtype=np.int64)
        if "engtype" in df:
            s = df["engtype"].astype(str).str.lower()
            for k, name in enumerate(ENGTYPE_CLASSES):
                hit = np.zeros(n, dtype=bool)
                for alias in ENGTYPE_ALIASES[name]:
                    hit |= s.str.contains(alias, regex=False).to_numpy()
                eng[hit] = k
        num = np.full(n, -1, dtype=np.int64)
        if "engnum" in df:
            v = pd.to_numeric(df["engnum"], errors="coerce").to_numpy()
            ok = ~np.isnan(v)
            num[ok] = (v[ok] == 2).astype(np.int64)
        mtow = np.full(n, np.nan, dtype=np.float32)
        if "mtow" in df:
            v = np.log(pd.to_numeric(df["mtow"], errors="coerce").to_numpy(dtype=np.float64))
            mtow = ((v - self.mtow_mean) / self.mtow_std).astype(np.float32)
        alt = np.full(n, -1, dtype=np.int64)
        if "altitude" in df:
            v = pd.to_numeric(df["altitude"], errors="coerce").to_numpy()
            ok = ~np.isnan(v)
            alt[ok] = np.searchsorted(self.alt_edges, v[ok], side="right")
        bg = y == 0  # never supervise background clips
        eng[bg], num[bg], alt[bg] = -1, -1, -1
        mtow[bg] = np.nan
        return {"engtype": eng, "engnum": num, "mtow": mtow, "altband": alt}


# ---------------------------------------------------------------- audio

class AudioStore:
    """Reads {wav_dir}/{stem}.npy (float32 mono 16 kHz, written by scripts/prepare_audio.py)."""

    def __init__(self, wav_dir: str):
        self.dir = Path(wav_dir)
        self._cache: dict[str, np.ndarray] = {}

    def path(self, filename: str) -> Path:
        return self.dir / (Path(str(filename)).stem + ".npy")

    def load(self, filename: str) -> np.ndarray:
        if filename not in self._cache:
            self._cache[filename] = np.load(self.path(filename), mmap_mode="r")
        return self._cache[filename]

    def n_samples(self, filename: str) -> int:
        return int(self.load(filename).shape[0])


class _Base(Dataset):
    def __init__(self, df, audio: AudioStore, ctx: ContextSpec | None, aux: AuxTargets | None):
        self.df = df.reset_index(drop=True)
        self.audio = audio
        self.files = self.df[F.FILENAME].astype(str).tolist()
        self.y = self.df["y"].to_numpy(dtype=np.float32)
        if ctx is not None and ctx.names:
            self.ctx_val, self.ctx_miss = ctx.encode(self.df)
        else:
            self.ctx_val = np.zeros((len(self.df), 0), np.float32)
            self.ctx_miss = np.zeros((len(self.df), 0), bool)
        self.aux = aux.encode(self.df) if aux is not None else None

    def _item(self, i: int, start: int) -> dict:
        wave = np.asarray(self.audio.load(self.files[i])[start:start + SEG_LEN], dtype=np.float32)
        assert wave.shape[0] == SEG_LEN, "segment shorter than 5 s: padding is not allowed"
        item = {
            "x": logmel(wave),
            "y": torch.tensor(self.y[i]),
            "ctx_val": torch.from_numpy(self.ctx_val[i]),
            "ctx_miss": torch.from_numpy(self.ctx_miss[i]),
            "clip": i,
            "start": start,
        }
        if self.aux is not None:
            for k, v in self.aux.items():
                item["aux_" + k] = torch.tensor(v[i])
        return item


class TrainCrops(_Base):
    """One random 5-s crop per clip per epoch."""

    def __init__(self, *a, seed: int = 0, **kw):
        super().__init__(*a, **kw)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        start = random_crop_start(self.audio.n_samples(self.files[i]), rng)
        return self._item(i, start)


class EvalWindows(_Base):
    """All 5-s windows with a 2.5-s hop; clip score = mean window probability."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.index = [(i, s) for i, f in enumerate(self.files) for s in window_starts(self.audio.n_samples(f))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, s = self.index[k]
        return self._item(i, s)
