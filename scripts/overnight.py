#!/usr/bin/env python
"""Run a queue of recorded jobs, one after another, on one GPU (for unattended Kaggle runs).

Two queues are defined (A and B) so a notebook on 2 GPUs can run them in parallel, one process each:

    python scripts/overnight.py --queue A --gpu 0 --repo /kaggle/working/MetaAST_A
    python scripts/overnight.py --queue B --gpu 1 --repo /kaggle/working/MetaAST_B

Queues C (GPU 0) and D (GPU 1) are the GPU week of 2026-12-12 (self-training seeds 1-2 and CNN control, M2 positive
control, M1+M2, lambda sweep, M2 ablations); about 9.5 h each on a T4 x2 commit, so run them with --max_hours 10.5.

Every job is wrapped in ``scripts/record.py run`` and records are pushed after each job (with retries), so a stopped
notebook loses at most the job in progress. A job whose recorded run already finished (exit code 0) is skipped, so the
script can be restarted safely. No new job starts once --max_hours have passed. ``--list`` prints the queue and exits.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PREP = "/kaggle/input/datasets/maruf99khan/aerosonicdb-prepared"
DATA = "/kaggle/working/data"
COMMON = f"--meta {DATA}/sample_meta.csv --wav_dir {PREP}/wav16k --weather {PREP}/weather.csv"
FINAL = "--score_env --score_heldout --data_dir " + DATA  # final configurations: test split and env set scored once
NOHOUR = "mic,location,month,temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation"
FOLDS = [1, 2, 3, 4, 5]


def train_job(name: str, base: str, extra: str) -> dict:
    """One output folder per job, so each record holds only its own files."""
    return {"name": name, "out": f"{base}/{name}", "cmd": f"python scripts/train.py {extra} {COMMON} --out {{out}}"}


def variant_jobs(variant: str, seeds, tag: str | None = None, extra: str = "", ckpt: bool = False) -> list[dict]:
    """ckpt: keep the seed-0 best-epoch weights (proposal deliverable: checkpoints of the final models). They stay in
    /kaggle/working (listed in each record's manifest); save them as a Kaggle dataset after the session."""
    tag = tag or variant
    return [train_job(f"{tag}_env_s{s}_f{k}", f"/kaggle/working/runs_{tag}",
                      f"--variant {variant} --fold {k} --seed {s} {FINAL} {extra}"
                      f"{' --save_ckpt' if ckpt and s == 0 else ''}".strip())
            for s in seeds for k in FOLDS]


def cnn_job(seed: int, fold: int, frac: float = 1.0) -> dict:
    tag = "cnn_metaast" if frac >= 1 else f"cnn_frac{int(round(100 * frac))}"
    name = f"{tag}_s{seed}_f{fold}"
    variant = "" if frac >= 1 else f" --variant cnn_mfcc_frac{int(round(100 * frac))} --train_frac {frac}"
    return {"name": name, "out": f"/kaggle/working/runs_{tag}/{name}",
            "cmd": f"python scripts/cnn_baseline.py --protocol metaast --data_dir {DATA} --fold {fold} --seed {seed} "
                   f"--score_final{variant} --out {{out}}"}


def queue_a() -> list[dict]:
    """Review 2026-12-09 order: what the main claims need first.

    CNN seeds 1, 2 (paired corrected t-test for RQ1), 10 more label-shuffle seeds (open sanity check),
    M1 with the engine-type fix on 3 seeds (RQ3), then M1 on airframe-grouped folds (engine-type result).
    """
    shuffle = [train_job(f"ast_shuffle_labels_s{s}", "/kaggle/working/runs_shuf",
                         f"--variant ast --fold 1 --seed {s} --epochs 1 --shuffle_labels") for s in range(3, 13)]
    cnn = [cnn_job(s, k) for s in (1, 2) for k in FOLDS]
    # M1 jobs get the tag "m1fixed" so they never collide with the void pre-fix M1 runs (records/void_runs.txt)
    probe512 = [{"name": "zeroshot_probe_512", "out": "/kaggle/working/runs_zeroshot512/zeroshot_probe_512",
                 "cmd": f"python scripts/zeroshot.py --frames 512 --meta {DATA}/sample_meta.csv --wav_dir {PREP}/wav16k "
                        f"--data_dir {DATA} --out {{out}}"}]
    return (cnn + shuffle + variant_jobs("m1", [0, 1, 2], tag="m1fixed", ckpt=True)
            + variant_jobs("m1", [0], tag="m1hex", extra="--fold_scheme hex") + probe512
            # moved from queue B on 2026-12-09 so both GPUs stay busy in the second session
            + variant_jobs("film", [0, 1, 2], ckpt=True))


def queue_b() -> list[dict]:
    """Data-efficiency curve (AST vs CNN on 10/25/50 % of training clips, seed 0), then the context models.

    M2 is judged on the folds and held-out split with context present vs forced missing (train.py records
    missing_robustness_clip_ap); on the env set it always sees all fields missing (review flaw 1).
    """
    eff = []
    for frac in (0.1, 0.25, 0.5):
        pct = int(round(100 * frac))
        eff += variant_jobs("ast", [0], tag=f"ast_frac{pct}", extra=f"--train_frac {frac}")
        eff += [cnn_job(0, k, frac) for k in FOLDS]
    return (eff + variant_jobs("m2", [0, 1, 2], ckpt=True) + variant_jobs("m2", [0], tag="m2nohour", extra=f"--fields {NOHOUR}")
            + variant_jobs("late", [0, 1, 2], ckpt=True))


def ckpt_jobs(variants) -> list[dict]:
    """Seed-0 final models re-trained only to keep their weights (draft sessions lost the first copies, 2026-12-10).
    Own tags (*_ckpt) so the recorded results are not skipped; with deterministic kernels their scores should match the
    recorded seed-0 runs, which doubles as a reproducibility check. Run in a committed version (Save & Run All)."""
    tags = {"m1": "m1fixed_ckpt", "m2": "m2_ckpt", "film": "film_ckpt", "late": "late_ckpt"}
    return [j for v in variants for j in variant_jobs(v, [0], tag=tags[v], ckpt=True)]


def st_jobs(folds, seed: int = 0) -> list[dict]:
    """Label-free self-training on the environmental recordings (paper contribution 3), AST.
    Each job trains AST on fold k as usual, then adapts on one time-half of every recording and scores the other half."""
    return [train_job(f"ast_st_env_s{seed}_f{k}", "/kaggle/working/runs_ast_st",
                      f"--variant ast --fold {k} --seed {seed} {FINAL} --selftrain") for k in folds]


def st05_jobs(seeds, folds=FOLDS) -> list[dict]:
    """Stage-3 rerun with the corrected pseudo-label prior 0.5 (the first 15 runs used 0.33; DECISIONS 23/24).
    Own names and output folders, and --st_prior in the args, so analyse.py / selftrain_table.py keep the two apart."""
    return [train_job(f"ast_st05_env_s{s}_f{k}", "/kaggle/working/runs_ast_st05",
                      f"--variant ast --fold {k} --seed {s} {FINAL} --selftrain --st_prior 0.5")
            for s in seeds for k in folds]


def cnn_st_jobs(seeds) -> list[dict]:
    """CNN control for stage 3: the same self-training protocol on the CNN-MFCC baseline (does self-training on
    miscalibrated pseudo-labels hurt?). Own variant name, so analyse.py keeps it apart from the CNN baseline rows.
    One shared MFCC cache (only queue D runs CNN jobs, so nothing writes it concurrently)."""
    out = []
    for s in seeds:
        for k in FOLDS:
            name = f"cnn_st_s{s}_f{k}"
            out.append({"name": name, "out": f"/kaggle/working/runs_cnn_st/{name}",
                        "cmd": f"python scripts/cnn_baseline.py --protocol metaast --data_dir {DATA} --fold {k} --seed {s} "
                               f"--score_final --variant cnn_mfcc_st --selftrain --cache /kaggle/working/cnn_cache "
                               f"--out {{out}}"})
    return out


def cv_jobs(variant: str, tag: str, extra: str, seed: int = 0) -> list[dict]:
    """Development runs (sweeps, ablations, controls): validation and test-fold scores only. The held-out split and env
    set are kept for final configurations (proposal 6.1), so these jobs do not pass --score_env/--score_heldout."""
    return [train_job(f"{tag}_s{seed}_f{k}", f"/kaggle/working/runs_{tag}",
                      f"--variant {variant} --fold {k} --seed {seed} {extra}".strip()) for k in FOLDS]


def queue_c() -> list[dict]:
    """GPU week of 2026-12-12, GPU 0, most important first: AST self-training seed 1 (stage 3 needs 3 seeds), M2 positive
    control (DECISIONS 17), M1 lambda 0.1 (playbook week 3 sweep), then M2 ablations (playbook week 6)."""
    return (st_jobs(FOLDS, seed=1)
            + cv_jobs("m2", "m2posctrl90", "--pos_control 0.9")
            + cv_jobs("m1", "m1lam01", "--lam 0.1")
            + cv_jobs("m2", "m2abl_layersall", "--layers all")
            + cv_jobs("m2", "m2abl_sensor", "--fields sensor")
            + cv_jobs("m2", "m2abl_time", "--fields time")
            + cv_jobs("m2", "m2abl_layers0-3", "--layers 0,1,2,3"))


def queue_d() -> list[dict]:
    """GPU week of 2026-12-12, GPU 1: AST self-training seed 2, CNN self-training control seeds 0-2, M1+M2 combined
    (playbook week 4-5, final configuration, 1 seed), M1 lambda 1.0, then the remaining M2 ablations."""
    return (st_jobs(FOLDS, seed=2)
            + cnn_st_jobs([0, 1, 2])
            + variant_jobs("m1m2", [0])
            + cv_jobs("m1", "m1lam10", "--lam 1.0")
            + cv_jobs("m2", "m2abl_alltokens", "--all_tokens")
            + cv_jobs("m2", "m2abl_weather", "--fields weather")
            + cv_jobs("m2", "m2abl_layers4-7", "--layers 4,5,6,7"))


def queue_p1() -> list[dict]:
    """Single-GPU fallback (P100) for the 2026-12-12 batch when T4 x2 stays queued: the same jobs as C + D, split by
    priority into two commits. P1 (~9 h): self-training seeds 1-2, CNN control, M2 positive control, M1+M2."""
    return (st_jobs(FOLDS, seed=1) + st_jobs(FOLDS, seed=2) + cnn_st_jobs([0, 1, 2])
            + cv_jobs("m2", "m2posctrl90", "--pos_control 0.9") + variant_jobs("m1m2", [0]))


def queue_p2() -> list[dict]:
    """Single-GPU fallback, second commit (~10 h): M1 lambda sweep, then the M2 ablations."""
    return (cv_jobs("m1", "m1lam01", "--lam 0.1") + cv_jobs("m1", "m1lam10", "--lam 1.0")
            + cv_jobs("m2", "m2abl_layersall", "--layers all") + cv_jobs("m2", "m2abl_alltokens", "--all_tokens")
            + cv_jobs("m2", "m2abl_sensor", "--fields sensor") + cv_jobs("m2", "m2abl_time", "--fields time")
            + cv_jobs("m2", "m2abl_weather", "--fields weather") + cv_jobs("m2", "m2abl_layers0-3", "--layers 0,1,2,3")
            + cv_jobs("m2", "m2abl_layers4-7", "--layers 4,5,6,7"))


def backbone_jobs(backbones=("efficientat", "passt")) -> list[dict]:
    """Frozen-embedding baselines for two more AudioSet-pretrained models (playbook week 2, optional; DECISIONS 21):
    zero-shot head + per-fold linear probe on the test folds, held-out split and env set, same protocol as the AST probe.
    Needs `pip install hear21passt` and a clone of github.com/fschmid56/EfficientAT at /kaggle/working/EfficientAT."""
    return [{"name": f"zeroshot_probe_{b}", "out": f"/kaggle/working/runs_zeroshot_{b}/zeroshot_probe_{b}",
             "cmd": f"python scripts/zeroshot.py --backbone {b} --efficientat_repo /kaggle/working/EfficientAT "
                    f"--meta {DATA}/sample_meta.csv --wav_dir {PREP}/wav16k --data_dir {DATA} --out {{out}}"}
            for b in backbones]


def curve_jobs() -> list[dict]:
    """Learning curves for the paper (DECISIONS 22): AST, seed 0, 5 folds, a fixed 15 epochs with early
    stopping off, logging training/validation loss and accuracy per epoch. ~45 min on one T4 or P100. Labelled
    ast_curves by analyse.py, so they never enter the main tables."""
    return cv_jobs("ast", "ast_curves", "--epochs 15 --patience 100")


QUEUES = {"A": queue_a, "B": queue_b, "C": queue_c, "D": queue_d, "P1": queue_p1, "P2": queue_p2, "E": backbone_jobs, "F": curve_jobs, "G": lambda: st05_jobs([0, 1, 2]),
          "ST1": lambda: st_jobs([1, 2, 3]), "ST2": lambda: st_jobs([4, 5]),
          "CK1": lambda: ckpt_jobs(["m1", "m2"]), "CK2": lambda: ckpt_jobs(["film", "late"])}


def already_done(repo: Path, name: str) -> bool:
    for meta in (repo / "records" / "runs").glob(f"*_{name}/meta.json"):
        try:
            if json.loads(meta.read_text()).get("exit_code") == 0:
                return True
        except (OSError, ValueError):
            pass
    return False


def push(repo: Path, message: str, env: dict) -> bool:
    for attempt in range(4):
        r = subprocess.run([sys.executable, "scripts/record.py", "push", "--message", message],
                           cwd=repo, env=env, capture_output=True, text=True)
        if r.returncode == 0 and "pushed" in r.stdout:
            return True
        time.sleep(15 * (attempt + 1))
    print(f"[overnight] push failed after retries: {message}\n{r.stdout[-400:]}{r.stderr[-400:]}", flush=True)
    return False


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queue", choices=sorted(QUEUES), required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--repo", default=".")
    p.add_argument("--max_hours", type=float, default=7.0)
    p.add_argument("--list", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="run jobs even if already recorded (new run folder); used to regenerate lost checkpoints")
    a = p.parse_args(argv)
    jobs = QUEUES[a.queue]()
    if a.list:
        for j in jobs:
            print(j["name"], "|", j["cmd"].format(out=j["out"]))
        print(f"{len(jobs)} jobs")
        return 0
    repo = Path(a.repo).resolve()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
    t0 = time.time()
    for i, j in enumerate(jobs, 1):
        if (time.time() - t0) / 3600 > a.max_hours:
            print(f"[overnight] {a.max_hours} h used, not starting {j['name']} or later jobs", flush=True)
            break
        if not a.force and already_done(repo, j["name"]):
            print(f"[overnight] skip {j['name']} (already recorded)", flush=True)
            continue
        print(f"[overnight {a.queue}] {i}/{len(jobs)} {j['name']} (t+{(time.time() - t0) / 60:.0f} min)", flush=True)
        cmd = [sys.executable, "scripts/record.py", "run", "--name", j["name"], "--collect", j["out"], "--",
               *j["cmd"].format(out=j["out"]).replace("python ", f"{sys.executable} ", 1).split()]
        r = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
        tail = [ln for ln in r.stdout.splitlines() if "best epoch" in ln or "env set" in ln or "self-train" in ln or "Traceback" in ln or "Error" in ln]
        print("\n".join(tail[-4:]) or f"(no result lines; exit {r.returncode})", flush=True)
        push(repo, f"records: {j['name']}", env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
