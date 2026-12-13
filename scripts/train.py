#!/usr/bin/env python
"""Train and evaluate one variant on one fold with one seed.

Real run (Kaggle):
  python scripts/train.py --variant ast --fold 1 --seed 0 --meta .../sample_meta.csv \
      --wav_dir .../aerosonicdb-wav16k --weather .../weather.csv --out runs/ast
CPU smoke test (synthetic data, tiny random AST, 2 epochs):
  python scripts/train.py --variant m2 --tiny
Sanity checks (proposal 6.6): --overfit_one_batch, --shuffle_labels
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Deterministic cuBLAS (needed by torch.use_deterministic_algorithms); must be set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402
import torch.nn.functional as Fn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaast import envset, metrics  # noqa: E402
from metaast.context import POS_CONTROL, ContextSpec, add_pos_control, resolve_fields  # noqa: E402
from metaast.data import (ENGTYPE_CLASSES, AudioStore, AuxTargets, EvalWindows, TrainCrops, fold_split,  # noqa: E402
                          hex_grouped_folds, is_heldout, load_meta, subsample_train)
from metaast.fbank import logmel, spec_augment  # noqa: E402
from metaast.io import git_commit, run_name, write_run  # noqa: E402
from metaast.models import DEFAULT_CKPT, VARIANTS, MetaAST, build_ast  # noqa: E402
from metaast.segments import SR  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--meta")
    p.add_argument("--wav_dir")
    p.add_argument("--weather", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--pretrained", default=DEFAULT_CKPT)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr_backbone", type=float, default=1e-5)
    p.add_argument("--lr_new", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--lam", type=float, default=0.3, help="M1 auxiliary loss weight (sweep 0.1/0.3/1.0)")
    p.add_argument("--layers", default="8,9,10,11", help="0-indexed encoder layers to condition, or 'all'")
    p.add_argument("--fields", default="all", help="context fields/groups: all | sensor,time,weather | names")
    p.add_argument("--audit_gate", default="results/audit_gate.json",
                   help="written by scripts/leakage_audit.py; context variants need passed=true")
    p.add_argument("--ignore_audit_gate", action="store_true",
                   help="debug only: run a context variant without a passed audit (recorded in the JSON)")
    p.add_argument("--pos_control", type=float, default=0.0,
                   help="positive control: add a synthetic field that matches the label on this share of clips (0 = off)")
    p.add_argument("--field_drop", type=float, default=0.2)
    p.add_argument("--no_gate", action="store_true")
    p.add_argument("--all_tokens", action="store_true")
    p.add_argument("--freeze_layers", type=int, default=0, help="freeze the first N encoder layers")
    p.add_argument("--no_specaug", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--score_heldout", action="store_true",
                   help="also score the held-out test split (final configurations only)")
    p.add_argument("--score_env", action="store_true",
                   help="also score the environmental test set (final configurations only; needs --data_dir)")
    p.add_argument("--data_dir", default="/kaggle/working/data",
                   help="folder holding env_audio/ and environment_class_mappings.csv (used by --score_env)")
    p.add_argument("--fold_scheme", choices=["official", "hex"], default="official",
                   help="official = session-grouped folds; hex = aircraft clips regrouped by hex_id (no airframe in two folds)")
    p.add_argument("--save_ckpt", action="store_true",
                   help="save the best-epoch weights (fp16, ~170 MB for AST) next to the run JSON; final seed-0 runs only")
    p.add_argument("--selftrain", action="store_true",
                   help="after training, label-free self-training on each environmental recording (needs --score_env): "
                        "adapt on one time-half of every recording with HMM pseudo-labels, score the other half, swap")
    p.add_argument("--st_rounds", type=int, default=2, help="pseudo-label / fine-tune rounds per half")
    p.add_argument("--st_epochs", type=int, default=2, help="passes over the pseudo-labelled windows per round")
    p.add_argument("--st_conf", type=float, default=0.9, help="keep windows with HMM posterior > conf or < 1-conf")
    p.add_argument("--st_lr", type=float, default=5e-6, help="backbone learning rate during self-training (head x10)")
    p.add_argument("--st_prior", type=float, default=None,
                   help="training prior used to turn scores into likelihood ratios for the HMM pseudo-labels; "
                        "default = metaast.adapt.SOURCE_PRIOR (0.5, the class-balanced prior). Runs before 2026-12-13 used 0.33.")
    p.add_argument("--st_event", type=float, default=6.0, help="assumed mean aircraft event length in 5-s windows")
    p.add_argument("--tiny", action="store_true", help="CPU smoke test on synthetic data")
    p.add_argument("--overfit_one_batch", action="store_true")
    p.add_argument("--shuffle_labels", action="store_true")
    p.add_argument("--train_frac", type=float, default=1.0,
                   help="keep this fraction of training clips, stratified by label (data-efficiency curve)")
    a = p.parse_args(argv)
    if a.tiny:
        a.epochs, a.warmup, a.patience, a.bs, a.workers = 2, 1, 2, 4, 0
        a.layers = "0,1"
    elif not (a.meta and a.wav_dir):
        p.error("--meta and --wav_dir are required unless --tiny")
    return a


def seed_all(seed: int) -> None:
    """Seeds plus deterministic kernels (from 2026-12-09: M2 gave different results on identical reruns).
    warn_only: an op without a deterministic kernel warns instead of failing the run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def apply_audit_gate(names: list[str], gate_path: str, ignore: bool) -> list[str]:
    """Rule 6.4: context variants run only after the context-only audit model passes, and only on
    the fields the audit approved."""
    p = Path(gate_path)
    if not p.exists():
        if ignore:
            print(f"WARNING: no audit gate at {p}; running context variant anyway (--ignore_audit_gate)")
            return names
        raise SystemExit(f"No audit gate at {p}. Run scripts/leakage_audit.py first (or pass --audit_gate).")
    gate = json.loads(p.read_text())
    if not gate.get("passed", False) and not ignore:
        raise SystemExit(f"Audit gate {p} did not pass; context variants are blocked (proposal 6.4).")
    approved = set(gate.get("approved_context_fields", []))
    kept = [n for n in names if n in approved] if approved else names
    dropped = sorted(set(names) - set(kept))
    if dropped:
        print(f"Audit gate: dropping fields not approved by the audit: {dropped}")
    if not kept:
        raise SystemExit("Audit gate approved none of the requested context fields.")
    return kept


def to_dev(batch: dict, dev) -> dict:
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, dev, split: str, ds: EvalWindows, force_missing: float = 0.0) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        b = to_dev(batch, dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(b["x"], b["ctx_val"], b["ctx_miss"], force_missing)
        prob = torch.sigmoid(out["logit"].float()).cpu().numpy()
        eng = torch.softmax(out["aux"]["engtype"].float(), -1).cpu().numpy() if "aux" in out else None
        for i, (c, s, yv, pv) in enumerate(zip(batch["clip"].tolist(), batch["start"].tolist(), batch["y"].tolist(), prob)):
            row = (split, ds.files[c], s / SR, int(yv), float(pv))
            rows.append(row + tuple(float(v) for v in eng[i]) if eng is not None else row)
    cols = ["split", "filename", "window_start", "label", "score"]
    if rows and len(rows[0]) > len(cols):
        cols += [f"eng_{k}" for k in range(len(rows[0]) - len(cols))]
    return pd.DataFrame(rows, columns=cols)


def engtype_eval(seg: pd.DataFrame, clips: pd.DataFrame, aux: AuxTargets) -> dict:
    """Engine-type head on aircraft clips (mean softmax over windows): macro-F1 over the classes present, accuracy."""
    from sklearn.metrics import accuracy_score, f1_score

    cols = [c for c in seg.columns if c.startswith("eng_")]
    if not cols:
        return {}
    target = dict(zip(clips["filename"], aux.encode(clips)["engtype"]))
    g = seg[seg["label"] == 1].groupby("filename")[cols].mean()
    y = np.array([target[f] for f in g.index])
    keep = y >= 0
    if not keep.any():
        return {}
    y, pred = y[keep], g.to_numpy()[keep].argmax(1)
    present = sorted(set(y.tolist()))
    return {"macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)), "n_clips": int(len(y)),
            "classes": {ENGTYPE_CLASSES[k]: int((y == k).sum()) for k in present}}


def make_env_predict_fn(model, dev, n_ctx: int):
    """Batch of 5-s waveforms at 16 kHz -> aircraft probabilities.

    The environmental recordings carry no aligned metadata, so context variants see every field as missing.
    """
    @torch.no_grad()
    def fn(waves):
        model.eval()
        x = torch.stack([logmel(w) for w in waves]).to(dev)
        cv = torch.zeros(len(waves), n_ctx, device=dev)
        cm = torch.ones(len(waves), n_ctx, dtype=torch.bool, device=dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            logit = model(x, cv, cm)["logit"]
        return torch.sigmoid(logit.float()).cpu().numpy()
    return fn


def env_logmels(data_dir: str) -> dict:
    """(filename, window_start) -> log-mel tensor (fp16) for every scored environmental window."""
    out = {}
    for f, s_idx, _, w in envset.iter_env_segments(data_dir, sr=SR):
        out[(f, float(s_idx * envset.SEGMENT_SECONDS))] = logmel(w).half()
    return out


def selftrain_env(model, src_state, env_df, a, tr_loader, dev, pos_weight, n_ctx: int, name: str):
    """Label-free self-training at each environmental site (paper contribution 3).

    Every recording is split in time at its median window: half A (first) and half B (second). Direction A->B starts from
    the source model, pseudo-labels the A halves of all six recordings with the per-site HMM posterior (metaast.adapt;
    unlabeled scores only), fine-tunes on confident windows mixed 1:1 with labelled source batches, re-labels with the
    adapted model (st_rounds times), and finally scores the B halves, which the adapted model has never seen. B->A is the
    mirror. Labels of the environmental set are used only to report the result and pseudo-label accuracy."""
    from metaast import adapt

    mels = env_logmels(a.data_dir)
    env = env_df.sort_values(["filename", "window_start"]).reset_index(drop=True)
    mid = env.groupby("filename")["window_start"].transform("median")
    env["half"] = np.where(env["window_start"] < mid, "A", "B")

    def score(keys):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(keys), a.bs * 2):
                x = torch.stack([mels[k].float() for k in keys[i:i + a.bs * 2]]).to(dev)
                cv = torch.zeros(len(x), n_ctx, device=dev)
                cm = torch.ones(len(x), n_ctx, dtype=torch.bool, device=dev)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    out.append(torch.sigmoid(model(x, cv, cm)["logit"].float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    src_iter = iter(tr_loader)

    def src_batch():
        nonlocal src_iter
        try:
            return next(src_iter)
        except StopIteration:
            src_iter = iter(tr_loader)
            return next(src_iter)

    report, parts = {}, []
    for adapt_half, eval_half in (("A", "B"), ("B", "A")):
        model.load_state_dict(src_state)
        opt = torch.optim.AdamW([
            {"params": [p for p in model.backbone_parameters() if p.requires_grad], "lr": a.st_lr},
            {"params": model.new_parameters(), "lr": a.st_lr * 10},
        ], weight_decay=a.wd)
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
        ad = env[env["half"] == adapt_half]
        keys = list(zip(ad["filename"], ad["window_start"].astype(float)))
        p_now = ad["score"].to_numpy()
        rounds = []
        for rnd in range(a.st_rounds):
            q = np.zeros(len(ad))
            keep = np.zeros(len(ad), dtype=bool)
            for f in ad["filename"].unique():
                m = (ad["filename"] == f).to_numpy()
                q[m], keep[m] = adapt.pseudo_labels(p_now[m], conf=a.st_conf, event_windows=a.st_event,
                                                  prior_src=adapt.SOURCE_PRIOR if a.st_prior is None else a.st_prior)
            y_true = ad["label"].to_numpy()
            kept = np.flatnonzero(keep)
            n_pos = int((q[kept] > 0.5).sum())
            rounds.append({"round": rnd, "n_pseudo": int(len(kept)), "n_pseudo_pos": n_pos,
                           "pseudo_acc": float(((q[kept] > 0.5) == (y_true[kept] == 1)).mean()) if len(kept) else float("nan")})
            if len(kept) == 0:
                break
            pw = torch.tensor((len(kept) - n_pos) / max(1, n_pos), device=dev)
            rng = np.random.default_rng((a.seed, rnd, ord(adapt_half)))
            model.train()
            for _ in range(a.st_epochs):
                order = rng.permutation(kept)
                for i in range(0, len(order), a.bs):
                    idx = order[i:i + a.bs]
                    x_t = torch.stack([mels[keys[j]].float() for j in idx]).to(dev)
                    q_t = torch.tensor(q[idx], dtype=torch.float32, device=dev)
                    b = to_dev(src_batch(), dev)
                    x_t = x_t if a.no_specaug else spec_augment(x_t)
                    x_s = b["x"] if a.no_specaug else spec_augment(b["x"])
                    cv = torch.zeros(len(x_t), n_ctx, device=dev)
                    cm = torch.ones(len(x_t), n_ctx, dtype=torch.bool, device=dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                        lt = model(x_t, cv, cm)["logit"].float()
                        ls = model(x_s, b["ctx_val"], b["ctx_miss"])["logit"].float()
                        loss = (Fn.binary_cross_entropy_with_logits(lt, q_t, pos_weight=pw)
                                + Fn.binary_cross_entropy_with_logits(ls, b["y"], pos_weight=pos_weight))
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
            p_now = score(keys)
        ev = env[env["half"] == eval_half]
        p_ev = score(list(zip(ev["filename"], ev["window_start"].astype(float))))
        parts.append(ev.assign(score_src=ev["score"].to_numpy(), score=p_ev, split=f"env_st_{adapt_half}to{eval_half}"))
        y_ev = ev["label"].to_numpy()
        report[f"{adapt_half}to{eval_half}"] = {
            "rounds": rounds,
            "eval_ap_source": metrics.average_precision(y_ev, ev["score"].to_numpy()),
            "eval_ap_adapted": metrics.average_precision(y_ev, p_ev)}
        print(f"[{name}] self-train {adapt_half}->{eval_half}: AP {report[f'{adapt_half}to{eval_half}']['eval_ap_source']:.4f}"
              f" -> {report[f'{adapt_half}to{eval_half}']['eval_ap_adapted']:.4f}  pseudo {rounds}", flush=True)
    st = pd.concat(parts, ignore_index=True)
    report["env_ap_source"] = metrics.average_precision(st["label"], st["score_src"])
    report["env_ap_adapted"] = metrics.average_precision(st["label"], st["score"])
    report["settings"] = {k: getattr(a, k) for k in ("st_rounds", "st_epochs", "st_conf", "st_lr", "st_event")}
    print(f"[{name}] self-train env AP (each half scored by a model adapted on the other half): "
          f"{report['env_ap_source']:.4f} -> {report['env_ap_adapted']:.4f}", flush=True)
    model.load_state_dict(src_state)
    return report, st


def val_curve_stats(seg: pd.DataFrame, clips: pd.DataFrame, pos_weight: float) -> dict:
    """Validation loss and accuracy for the learning curves.

    val_loss is the same positive-weighted BCE as the training loss (main head only), averaged over validation
    windows. val_acc is clip-level accuracy at threshold 0.5 on the mean window probability.
    """
    p = np.clip(seg["score"].to_numpy(dtype=float), 1e-7, 1 - 1e-7)
    y = seg["label"].to_numpy(dtype=float)
    loss = -(pos_weight * y * np.log(p) + (1 - y) * np.log(1 - p))
    acc = float(((clips["score"].to_numpy() >= 0.5).astype(int) == clips["label"].to_numpy()).mean())
    return {"val_loss": float(loss.mean()) if len(loss) else float("nan"), "val_acc": acc}


def clip_scores(seg: pd.DataFrame) -> pd.DataFrame:
    g = seg.groupby("filename", sort=False)
    return pd.DataFrame({"label": g["label"].first(), "score": g["score"].mean(), "score_max": g["score"].max()})


def main(argv=None):
    a = parse_args(argv)
    seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec_v = VARIANTS[a.variant]
    name = run_name(a.variant, a.fold, a.seed)

    if a.tiny:
        tmp = tempfile.mkdtemp(prefix="metaast_tiny_")
        from metaast.tiny import make_tiny_dataset

        a.meta, a.weather, a.wav_dir = make_tiny_dataset(tmp, seed=a.seed)
        if a.out == "runs":
            a.out = str(Path(tmp) / "runs" / a.variant)

    df = load_meta(a.meta, a.weather)
    if a.pos_control:
        if spec_v["cond"] == "none":
            raise SystemExit("--pos_control needs a context variant (m2, film, late, m1m2)")
        df = add_pos_control(df, a.pos_control)
    if a.fold_scheme == "hex":
        df = hex_grouped_folds(df)
    train_df, val_df, test_df = fold_split(df, a.fold, check_sessions=a.fold_scheme == "official")
    train_df = subsample_train(train_df, a.train_frac, seed=a.seed)
    if a.shuffle_labels:
        train_df = train_df.assign(y=np.random.default_rng(a.seed).permutation(train_df["y"].to_numpy()))
    print(f"[{name}] clips train/val/test = {len(train_df)}/{len(val_df)}/{len(test_df)}  device={dev}")

    ctx = None
    if spec_v["cond"] != "none":
        names = resolve_fields(a.fields)
        if not a.tiny:
            names = apply_audit_gate(names, a.audit_gate, a.ignore_audit_gate)
        if a.pos_control:
            names = names + [POS_CONTROL]  # synthetic control field, added after the audit gate on purpose
        ctx = ContextSpec.fit(train_df, names)
        print(f"[{name}] context fields: {ctx.names}")
    aux = AuxTargets(train_df) if spec_v["aux"] else None

    audio = AudioStore(a.wav_dir)
    ds_tr = TrainCrops(train_df, audio, ctx, aux, seed=a.seed)
    ds_va = EvalWindows(val_df, audio, ctx, None)
    ds_te = EvalWindows(test_df, audio, ctx, None)
    dl = dict(num_workers=a.workers, pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    g = torch.Generator().manual_seed(a.seed)
    tr_loader = DataLoader(ds_tr, batch_size=a.bs, shuffle=True, drop_last=len(ds_tr) > a.bs, generator=g, **dl)
    va_loader = DataLoader(ds_va, batch_size=a.bs * 2, **dl)
    te_loader = DataLoader(ds_te, batch_size=a.bs * 2, **dl)

    ast = build_ast(None if a.tiny else a.pretrained, tiny=a.tiny)
    n_layers = ast.config.num_hidden_layers
    layers = list(range(n_layers)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    model = MetaAST(
        ast, aux=spec_v["aux"], cond=spec_v["cond"],
        ctx_kinds=ctx.kinds if ctx else None,
        ctx_levels=[ctx.n_levels(n) for n in ctx.names] if ctx else None,
        layers=layers, gate=not a.no_gate, all_tokens=a.all_tokens, field_drop=a.field_drop,
    ).to(dev)
    for l in range(a.freeze_layers):
        for p in model.backbone.layers[l].parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW([
        {"params": [p for p in model.backbone_parameters() if p.requires_grad], "lr": a.lr_backbone},
        {"params": model.new_parameters(), "lr": a.lr_new},
    ], weight_decay=a.wd)
    steps_per_epoch = max(1, len(tr_loader))
    total, warm = a.epochs * steps_per_epoch, a.warmup * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    n_pos = int(train_df["y"].sum())
    pos_weight = torch.tensor((len(train_df) - n_pos) / max(1, n_pos), device=dev)

    def step(batch):
        b = to_dev(batch, dev)
        x = b["x"] if a.no_specaug or a.overfit_one_batch else spec_augment(b["x"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(x, b["ctx_val"], b["ctx_miss"])
            loss = Fn.binary_cross_entropy_with_logits(out["logit"].float(), b["y"], pos_weight=pos_weight)
            if model.aux is not None:
                loss = loss + a.lam * model.aux.loss({k: v.float() for k, v in out["aux"].items()}, b)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        # Training accuracy on the augmented crops at threshold 0.5 (logit 0), for the learning curves.
        correct = int(((out["logit"].detach().float() > 0).float() == b["y"]).sum())
        return float(loss.detach()), correct, int(b["y"].numel())

    if a.overfit_one_batch:
        batch = next(iter(tr_loader))
        model.train()
        for i in range(200 if not a.tiny else 30):
            loss = step(batch)[0]
            if i % 10 == 0:
                print(f"[overfit] step {i} loss {loss:.4f}")
        print(f"[overfit] final loss {loss:.4f} (should approach 0)")
        return

    history, best_ap, best_epoch, best_state, bad = [], -1.0, -1, None, 0
    for epoch in range(a.epochs):
        ds_tr.set_epoch(epoch)
        model.train()
        t0, losses, n_right, n_seen = time.time(), [], 0, 0
        for batch in tr_loader:
            l, c, n = step(batch)
            losses.append(l)
            n_right, n_seen = n_right + c, n_seen + n
            sched.step()
        train_time = time.time() - t0
        seg = predict(model, va_loader, dev, "val", ds_va)
        clips = clip_scores(seg)
        val_ap = metrics.average_precision(clips["label"], clips["score"])
        rec = {"epoch": epoch, "loss": float(np.mean(losses)), "val_ap": val_ap,
               "epoch_sec": train_time, "gates": model.gate_values(),
               "train_acc": n_right / max(1, n_seen), **val_curve_stats(seg, clips, float(pos_weight))}
        history.append(rec)
        print(f"[{name}] epoch {epoch:2d} loss {rec['loss']:.4f} val_loss {rec['val_loss']:.4f} "
              f"train_acc {rec['train_acc']:.4f} val_acc {rec['val_acc']:.4f} val_AP {val_ap:.4f} "
              f"time {train_time:.0f}s gates {rec['gates']}", flush=True)
        if val_ap > best_ap:
            best_ap, best_epoch, bad = val_ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print(f"[{name}] early stop at epoch {epoch}")
                break

    # Epoch sensitivity (review 2026-12-09, flaw 4): the validation fold is saturated, so also score the last-epoch
    # model. Reported only, never used for a choice.
    last_epoch = {"epoch": history[-1]["epoch"] if history else -1}
    if history and history[-1]["epoch"] != best_epoch:
        cl_last = clip_scores(predict(model, te_loader, dev, "test", ds_te))
        last_epoch["test_fold_clip_ap"] = metrics.average_precision(cl_last["label"], cl_last["score"])
        if a.score_env:
            env_last = envset.score_env(make_env_predict_fn(model, dev, ds_va.ctx_val.shape[1]), a.data_dir,
                                        sr=SR, batch_size=a.bs * 2)
            last_epoch["env_ap"] = envset.env_metrics(env_last)["ap"]
    model.load_state_dict(best_state)
    seg_va = predict(model, va_loader, dev, "val", ds_va)
    seg_te = predict(model, te_loader, dev, "test", ds_te)
    cl_va, cl_te = clip_scores(seg_va), clip_scores(seg_te)
    thr_clip = metrics.best_f1_threshold(cl_va["label"], cl_va["score"])
    thr_seg = metrics.best_f1_threshold(seg_va["label"], seg_va["score"])

    summary = {
        "name": name, "variant": a.variant, "fold": a.fold, "val_fold": a.fold % 5 + 1, "seed": a.seed,
        "commit": git_commit(), "args": vars(a), "tiny": a.tiny,
        "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
        "context_fields": ctx.names if ctx else [],
        "best_epoch": best_epoch, "epoch_sec_mean": float(np.mean([h["epoch_sec"] for h in history])),
        "history": history,
        "threshold": {"clip": thr_clip, "segment": thr_seg},
        "val": {"clip": metrics.summary(cl_va["label"], cl_va["score"], thr_clip)},
        "test_fold": {
            "clip": metrics.summary(cl_te["label"], cl_te["score"], thr_clip),
            "clip_max": metrics.summary(cl_te["label"], cl_te["score_max"], thr_clip),
            "segment": metrics.summary(seg_te["label"], seg_te["score"], thr_seg),
        },
        "gates": model.gate_values(),
        "fold_scheme": a.fold_scheme,
        "train_frac": a.train_frac,
        "last_epoch": last_epoch,
        "deterministic": True,
    }
    if aux is not None:
        summary["engtype_test_fold"] = engtype_eval(seg_te, test_df, aux)
    preds = [seg_va, seg_te]

    if spec_v["cond"] != "none":  # missing-context robustness (0 / 50 / 100 % of fields missing)
        rob = {}
        for frac in (0.0, 0.5, 1.0):
            torch.manual_seed(a.seed)
            c = clip_scores(predict(model, te_loader, dev, "test", ds_te, force_missing=frac))
            rob[str(frac)] = metrics.average_precision(c["label"], c["score"])
        summary["missing_robustness_clip_ap"] = rob

    if a.score_heldout:
        ho_df = df[is_heldout(df)].reset_index(drop=True)
        ds_ho = EvalWindows(ho_df, audio, ctx, None)
        seg_ho = predict(model, DataLoader(ds_ho, batch_size=a.bs * 2, **dl), dev, "heldout", ds_ho)
        cl_ho = clip_scores(seg_ho)
        summary["heldout"] = {"n": len(ho_df), "clip": metrics.summary(cl_ho["label"], cl_ho["score"], thr_clip)}
        if aux is not None:
            summary["engtype_heldout"] = engtype_eval(seg_ho, ho_df, aux)
        preds.append(seg_ho)

    env_df = None
    if a.score_env:
        env_df = envset.score_env(make_env_predict_fn(model, dev, ds_va.ctx_val.shape[1]), a.data_dir,
                                  sr=SR, batch_size=a.bs * 2)
        summary["env"] = envset.env_metrics(env_df, threshold=thr_seg)
        print(f"[{name}] env set: AP {summary['env']['ap']:.4f}  ROC-AUC {summary['env']['roc_auc']:.4f}  "
              f"n={summary['env']['n_segments']}", flush=True)

    st_df = None
    if a.selftrain:
        if env_df is None:
            raise SystemExit("--selftrain needs --score_env")
        summary["selftrain"], st_df = selftrain_env(model, best_state, env_df, a, tr_loader, dev, pos_weight,
                                                    ds_va.ctx_val.shape[1], name)

    jp, pp = write_run(a.out, name, summary, pd.concat(preds, ignore_index=True))
    if env_df is not None:
        env_df.to_csv(Path(a.out) / f"{name}_env_pred.csv", index=False)
    if st_df is not None:
        st_df.to_csv(Path(a.out) / f"{name}_env_selftrain_pred.csv", index=False)
    if a.save_ckpt:
        torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items()},
                   Path(a.out) / f"{name}.pt")
    t = summary["test_fold"]["clip"]
    print(f"[{name}] best epoch {best_epoch}  val AP {best_ap:.4f}  test-fold clip AP {t['ap']:.4f}  "
          f"ROC-AUC {t['roc_auc']:.4f}  -> {jp}")
    return summary


if __name__ == "__main__":
    main()
