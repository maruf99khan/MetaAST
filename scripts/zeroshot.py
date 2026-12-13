#!/usr/bin/env python
"""Pretraining-only baselines for AST: no fine-tuning of the network.

Answers "how much of AST's result comes from AudioSet pretraining alone?" (review 2026-12-09, flaws 2 and 5).

1. zero-shot: the original AudioSet head of MIT/ast-finetuned-audioset-10-10-0.4593 scores each 5-s window.
   Primary score (fixed before looking at results) = max sigmoid over the six AudioSet aircraft classes;
   the single "Aircraft" class is reported as a secondary score.
2. linear probe: frozen pooled AST embedding -> logistic regression, trained per fold on the same train
   folds as train.py (test fold k, validation fold k+1 picks C), scored on the test fold, held-out split
   and environmental set.

Input follows the checkpoint's own front-end (1024 frames, the 5-s window padded by the feature extractor),
so the network sees exactly the input format it was trained on. Clip score = mean window score, as in train.py.

--backbone efficientat | passt (2026-12-13, optional second and third pretrained models, playbook week 2): the same two
baselines for EfficientAT mn10_as (github.com/fschmid56/EfficientAT, needs a clone: --efficientat_repo) and PaSST
(pip package hear21passt). Both take 32 kHz audio (our 16 kHz windows are resampled), use their own AudioSet head for the
zero-shot score (same 527 AudioSet indices, aircraft classes 335-340) and their pooled embedding for the probe.

Kaggle:
  python scripts/zeroshot.py --meta .../sample_meta.csv --wav_dir /kaggle/working/data/wav16k \
      --data_dir /kaggle/working/data --out /kaggle/working/runs_zeroshot
CPU smoke test (synthetic data, tiny random AST):
  python scripts/zeroshot.py --tiny
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaast import envset, metrics  # noqa: E402
from metaast import fields as F  # noqa: E402
from metaast.data import N_FOLDS, AudioStore, fold_split, is_heldout, load_meta  # noqa: E402
from metaast.io import git_commit  # noqa: E402
from metaast.models import DEFAULT_CKPT  # noqa: E402
from metaast.segments import SR, window_starts  # noqa: E402

AIRCRAFT_LABELS = ("Aircraft", "Aircraft engine", "Jet engine", "Propeller, airscrew", "Helicopter",
                   "Fixed-wing aircraft, airplane")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
AUDIOSET_AIRCRAFT_IDX = [335, 336, 337, 338, 339, 340]  # same order as AIRCRAFT_LABELS in the 527-class AudioSet ontology
NATIVE_SR = 32000  # EfficientAT and PaSST front-ends


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta")
    p.add_argument("--wav_dir")
    p.add_argument("--data_dir", default="/kaggle/working/data", help="holds env_audio/ and the env label csv")
    p.add_argument("--out", default="runs_zeroshot")
    p.add_argument("--pretrained", default=DEFAULT_CKPT)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--frames", type=int, default=1024, choices=[1024, 512],
                   help="1024 = the checkpoint's own input (5-s window padded); 512 = the fine-tuned models' input "
                        "(position embeddings sliced as in train.py), so the probe matches fine-tuned AST exactly")
    p.add_argument("--backbone", choices=["ast", "efficientat", "passt"], default="ast")
    p.add_argument("--efficientat_repo", default="/kaggle/working/EfficientAT", help="clone of fschmid56/EfficientAT")
    p.add_argument("--no_env", action="store_true")
    p.add_argument("--tiny", action="store_true", help="synthetic data + tiny random AST (CPU smoke test)")
    return p.parse_args(argv)


class Scorer:
    """Batch of 16 kHz windows -> (zero-shot scores dict, pooled embeddings)."""

    def __init__(self, pretrained: str | None, dev, tiny: bool = False, frames: int = 1024):
        from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification

        if tiny:
            cfg = ASTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                            max_length=frames, num_labels=len(AIRCRAFT_LABELS) + 1,
                            id2label={i: n for i, n in enumerate(AIRCRAFT_LABELS + ("Speech",))})
            self.model = ASTForAudioClassification(cfg)
            self.fe = ASTFeatureExtractor(sampling_rate=SR, max_length=frames)
        else:
            self.model = ASTForAudioClassification.from_pretrained(pretrained)
            self.fe = ASTFeatureExtractor.from_pretrained(pretrained)
            if frames != self.model.config.max_length:
                from metaast.models import build_ast

                # same encoder weights, position embeddings sliced to 512 frames exactly as for fine-tuning
                self.model.audio_spectrogram_transformer = build_ast(pretrained, max_length=frames)
                self.fe = ASTFeatureExtractor.from_pretrained(pretrained, max_length=frames)
        self.model.to(dev).eval()
        self.dev = dev
        names = self.model.config.id2label
        idx = {v: int(k) for k, v in names.items()}
        missing = [n for n in AIRCRAFT_LABELS if n not in idx]
        if missing:
            raise ValueError(f"checkpoint lacks AudioSet labels {missing}")
        self.air_idx = [idx[n] for n in AIRCRAFT_LABELS]
        self.single_idx = idx["Aircraft"]

    @torch.no_grad()
    def __call__(self, waves: list[np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        x = self.fe([w.astype(np.float32) for w in waves], sampling_rate=SR, return_tensors="pt")["input_values"]
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.dev.type == "cuda"):
            pooled = self.model.audio_spectrogram_transformer(x.to(self.dev)).pooler_output
            logits = self.model.classifier(pooled)
        prob = torch.sigmoid(logits.float())
        scores = {"zs_max": prob[:, self.air_idx].max(1).values.cpu().numpy(),
                  "zs_aircraft": prob[:, self.single_idx].cpu().numpy()}
        return scores, pooled.float().cpu().numpy()


class AudioSetScorer:
    """Scorer for backbones with their own front-end (EfficientAT, PaSST): ``net(waves32k) -> (logits, embedding)``.
    Same interface as Scorer: 16 kHz windows in, (zero-shot scores, embeddings) out."""

    def __init__(self, net, dev):
        self.net, self.dev = net, dev

    @torch.no_grad()
    def __call__(self, waves: list[np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        import torchaudio.functional as taf

        x = torch.stack([torch.as_tensor(w, dtype=torch.float32) for w in waves]).to(self.dev)
        x = taf.resample(x, SR, NATIVE_SR)
        logits, emb = self.net(x)
        prob = torch.sigmoid(logits.float())
        scores = {"zs_max": prob[:, AUDIOSET_AIRCRAFT_IDX].max(1).values.cpu().numpy(),
                  "zs_aircraft": prob[:, AUDIOSET_AIRCRAFT_IDX[0]].cpu().numpy()}
        return scores, emb.float().cpu().numpy()


def build_efficientat(repo: str, dev) -> AudioSetScorer:
    """EfficientAT mn10_as: 128-mel front-end at 32 kHz (win 800, hop 320), pooled 960-d embedding."""
    sys.path.insert(0, repo)
    cwd = os.getcwd()
    os.chdir(repo)  # helpers/utils.py of EfficientAT reads metadata/class_labels_indices.csv at import time
    try:
        from models.mn.model import get_model
        from models.preprocess import AugmentMelSTFT
    finally:
        os.chdir(cwd)

    model = get_model(pretrained_name="mn10_as").to(dev).eval()
    mel = AugmentMelSTFT(n_mels=128, sr=NATIVE_SR, win_length=800, hopsize=320).to(dev).eval()

    def net(w):
        logits, emb = model(mel(w).unsqueeze(1))
        return logits, emb
    return AudioSetScorer(net, dev)


def build_passt(dev) -> AudioSetScorer:
    """PaSST (hear21passt, passt_s_swa_p16_128_ap476): 'all' mode = 527 logits followed by the 768-d embedding."""
    from hear21passt.base import get_basic_model

    model = get_basic_model(mode="all").to(dev).eval()

    def net(w):
        out = model(w)
        return out[:, :527], out[:, 527:]
    return AudioSetScorer(net, dev)


def score_clips(df: pd.DataFrame, audio: AudioStore, scorer: Scorer, bs: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Every 5-s window (2.5-s hop) of every clip -> window table + embedding matrix (row-aligned)."""
    rows, embs, buf = [], [], []

    def flush():
        if not buf:
            return
        sc, em = scorer([b[3] for b in buf])
        for i, (f, s, y, _) in enumerate(buf):
            rows.append((f, s / SR, y, float(sc["zs_max"][i]), float(sc["zs_aircraft"][i])))
        embs.append(em)
        buf.clear()

    for f, y in zip(df[F.FILENAME].astype(str), df["y"].astype(int)):
        w = audio.load(f)
        for s in window_starts(len(w)):
            buf.append((f, s, y, np.asarray(w[s:s + int(5 * SR)])))
            if len(buf) == bs:
                flush()
    flush()
    win = pd.DataFrame(rows, columns=["filename", "window_start", "label", "zs_max", "zs_aircraft"])
    return win, np.concatenate(embs) if embs else np.zeros((0, 1), np.float32)


def clip_ap(win: pd.DataFrame, col: str, files) -> tuple[float, float]:
    g = win[win["filename"].isin(set(files))].groupby("filename")
    c = pd.DataFrame({"label": g["label"].first(), "score": g[col].mean()})
    return metrics.average_precision(c["label"], c["score"]), metrics.roc_auc(c["label"], c["score"])


def fit_probe(xtr, ytr, xva, yva, files_va: pd.Series):
    """Logistic regression on standardised embeddings; C chosen by validation clip AP."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    best = (-1.0, None, None)
    for c in C_GRID:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))
        clf.fit(xtr, ytr)
        p = clf.predict_proba(xva)[:, 1]
        g = pd.DataFrame({"f": files_va.to_numpy(), "y": yva, "p": p}).groupby("f")
        ap = metrics.average_precision(g["y"].first(), g["p"].mean())
        if ap > best[0]:
            best = (ap, c, clf)
    return best


def summarise(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "per_fold": a.tolist()}


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.tiny:
        from metaast.tiny import make_tiny_dataset

        tmp = tempfile.mkdtemp(prefix="metaast_zs_")
        a.meta, _, a.wav_dir = make_tiny_dataset(tmp, seed=0)
        if a.out == "runs_zeroshot":
            a.out = str(Path(tmp) / "runs_zeroshot")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_meta(a.meta)
    if a.backbone == "efficientat":
        scorer = build_efficientat(a.efficientat_repo, dev)
    elif a.backbone == "passt":
        scorer = build_passt(dev)
    else:
        scorer = Scorer(None if a.tiny else a.pretrained, dev, tiny=a.tiny, frames=a.frames)
    print(f"[zeroshot] scoring {len(df)} clips on {dev}", flush=True)
    win, emb = score_clips(df, AudioStore(a.wav_dir), scorer, a.bs)
    print(f"[zeroshot] {len(win)} windows scored", flush=True)

    summary = {"name": "zeroshot" if a.backbone == "ast" else f"zeroshot_{a.backbone}", "backbone": a.backbone, "frames": a.frames, "commit": git_commit(), "args": vars(a), "aircraft_labels": list(AIRCRAFT_LABELS),
               "primary_score": "zs_max", "n_windows": len(win)}
    ho_files = df.loc[is_heldout(df), F.FILENAME].astype(str)
    folds = {k: fold_split(df, k, check_sessions=not a.tiny) for k in range(1, N_FOLDS + 1)}

    for col in ("zs_max", "zs_aircraft"):
        aps, aucs = zip(*(clip_ap(win, col, te[F.FILENAME].astype(str)) for _, _, te in folds.values()))
        ho_ap, ho_auc = clip_ap(win, col, ho_files)
        summary[col] = {"test_fold_clip_ap": summarise(aps), "test_fold_clip_auc": summarise(aucs),
                        "heldout_clip_ap": ho_ap, "heldout_clip_auc": ho_auc}

    env_win = env_emb = None
    if not a.no_env:
        env_scores, env_embs = [], []

        def env_fn(waves):
            sc, em = scorer(list(waves))
            env_scores.append(sc["zs_aircraft"])
            env_embs.append(em)
            return sc["zs_max"]

        env_win = envset.score_env(env_fn, a.data_dir, sr=SR, batch_size=a.bs).rename(columns={"score": "zs_max"})
        env_win["zs_aircraft"] = np.concatenate(env_scores)
        env_emb = np.concatenate(env_embs)
        for col in ("zs_max", "zs_aircraft"):
            m = envset.env_metrics(env_win.rename(columns={col: "score"}))
            m["per_recording_ap"] = {f: metrics.average_precision(g["label"], g[col])
                                     for f, g in env_win.groupby("filename") if g["label"].nunique() == 2}
            summary[col]["env"] = m

    # linear probe, one per official fold
    probe = {"val_clip_ap": [], "C": [], "test_fold_clip_ap": [], "heldout_clip_ap": [], "env_ap": [], "env_auc": []}
    probe_env_cols = {}
    for k, (tr, va, te) in folds.items():
        sel = lambda d: win["filename"].isin(set(d[F.FILENAME].astype(str))).to_numpy()  # noqa: E731
        mtr, mva = sel(tr), sel(va)
        val_ap, c, clf = fit_probe(emb[mtr], win["label"].to_numpy()[mtr], emb[mva], win["label"].to_numpy()[mva],
                                   win["filename"][mva])
        win[f"probe_f{k}"] = clf.predict_proba(emb)[:, 1]
        probe["val_clip_ap"].append(val_ap)
        probe["C"].append(c)
        probe["test_fold_clip_ap"].append(clip_ap(win, f"probe_f{k}", te[F.FILENAME].astype(str))[0])
        probe["heldout_clip_ap"].append(clip_ap(win, f"probe_f{k}", ho_files)[0])
        if env_win is not None:
            p = clf.predict_proba(env_emb)[:, 1]
            probe_env_cols[f"probe_f{k}"] = p
            probe["env_ap"].append(metrics.average_precision(env_win["label"], p))
            probe["env_auc"].append(metrics.roc_auc(env_win["label"], p))
        print(f"[zeroshot] probe fold {k}: C={c} val AP {val_ap:.4f} test-fold clip AP "
              f"{probe['test_fold_clip_ap'][-1]:.4f}" + (f" env AP {probe['env_ap'][-1]:.4f}" if probe["env_ap"] else ""),
              flush=True)
    summary["probe"] = {key: (summarise(v) if key != "C" else v) for key, v in probe.items() if v}

    (out / "zeroshot.json").write_text(json.dumps(summary, indent=2, default=float))
    win.to_csv(out / "zeroshot_pred.csv", index=False)
    if env_win is not None:
        env_win.assign(**probe_env_cols).to_csv(out / "zeroshot_env_pred.csv", index=False)

    s = summary["zs_max"]
    line = (f"[zeroshot] ZERO-SHOT (max of 6 aircraft classes): test-fold clip AP "
            f"{100 * s['test_fold_clip_ap']['mean']:.2f} ± {100 * s['test_fold_clip_ap']['std']:.2f}, held-out clip AP "
            f"{100 * s['heldout_clip_ap']:.2f}")
    if "env" in s:
        line += f", env AP {100 * s['env']['ap']:.2f} (ROC-AUC {100 * s['env']['roc_auc']:.2f})"
    print(line)
    pr = summary["probe"]
    line = f"[zeroshot] LINEAR PROBE (frozen {a.backbone}): test-fold clip AP {100 * pr['test_fold_clip_ap']['mean']:.2f} ± " \
           f"{100 * pr['test_fold_clip_ap']['std']:.2f}"
    if "env_ap" in pr:
        line += f", env AP {100 * pr['env_ap']['mean']:.2f} ± {100 * pr['env_ap']['std']:.2f}"
    print(line)
    return summary


if __name__ == "__main__":
    main()
