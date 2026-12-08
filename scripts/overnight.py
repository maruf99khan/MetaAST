#!/usr/bin/env python
"""Run a queue of recorded jobs, one after another, on one GPU (for unattended Kaggle runs).

Two queues are defined (A and B) so a notebook on 2 GPUs can run them in parallel, one process each:

    python scripts/overnight.py --queue A --gpu 0 --repo /kaggle/working/MetaAST_A
    python scripts/overnight.py --queue B --gpu 1 --repo /kaggle/working/MetaAST_B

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


def variant_jobs(variant: str, seeds, tag: str | None = None, extra: str = "") -> list[dict]:
    tag = tag or variant
    return [train_job(f"{tag}_env_s{s}_f{k}", f"/kaggle/working/runs_{tag}",
                      f"--variant {variant} --fold {k} --seed {s} {FINAL} {extra}".strip())
            for s in seeds for k in FOLDS]


def queue_a() -> list[dict]:
    """M1 (engine-type fixed) and M2 on 3 seeds, then the two robustness checks."""
    # M1 jobs get the tag "m1fixed" so they never collide with the void pre-fix M1 runs (records/void_runs.txt)
    return (variant_jobs("m1", [0, 1, 2], tag="m1fixed") + variant_jobs("m2", [0, 1, 2])
            + variant_jobs("m1", [0], tag="m1hex", extra="--fold_scheme hex")
            + variant_jobs("m2", [0], tag="m2nohour", extra=f"--fields {NOHOUR}"))


def queue_b() -> list[dict]:
    """Label-shuffle repeat, CNN seeds, then the FiLM and late-fusion comparisons."""
    shuffle = [train_job(f"ast_shuffle_labels_s{s}", "/kaggle/working/runs_shuf",
                         f"--variant ast --fold 1 --seed {s} --epochs 1 --shuffle_labels") for s in range(3, 13)]
    cnn = [{"name": f"cnn_metaast_s{s}_f{k}", "out": f"/kaggle/working/runs_cnn_ma/cnn_metaast_s{s}_f{k}",
            "cmd": f"python scripts/cnn_baseline.py --protocol metaast --data_dir {DATA} --fold {k} --seed {s} "
                   "--score_final --out {out}"} for s in (1, 2) for k in FOLDS]
    return shuffle + cnn + variant_jobs("film", [0, 1, 2]) + variant_jobs("late", [0, 1, 2])


QUEUES = {"A": queue_a, "B": queue_b}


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
        if already_done(repo, j["name"]):
            print(f"[overnight] skip {j['name']} (already recorded)", flush=True)
            continue
        print(f"[overnight {a.queue}] {i}/{len(jobs)} {j['name']} (t+{(time.time() - t0) / 60:.0f} min)", flush=True)
        cmd = [sys.executable, "scripts/record.py", "run", "--name", j["name"], "--collect", j["out"], "--",
               *j["cmd"].format(out=j["out"]).replace("python ", f"{sys.executable} ", 1).split()]
        r = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
        tail = [ln for ln in r.stdout.splitlines() if "best epoch" in ln or "env set" in ln or "Traceback" in ln or "Error" in ln]
        print("\n".join(tail[-4:]) or f"(no result lines; exit {r.returncode})", flush=True)
        push(repo, f"records: {j['name']}", env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
