"""Record every run for the paper: log, environment, results, and (optionally) push them to GitHub.

Each recorded run becomes one folder ``records/runs/{YYYY-MM-DD_HHMM}_{name}/`` holding

    meta.json     what ran: command, git commit, start/end, exit code, Python/torch/GPU, input datasets
    log.txt       everything the command printed (stdout + stderr)
    files/        small result files copied from --collect paths (json/csv/md/txt, <= --max_mb each)
    manifest.csv  every file found under --collect: path, size, sha256, copied or "kaggle-output only"

and one row in ``records/runs.csv`` (the index the paper tables are built from).

Usage (Kaggle cells; run from the repo root):

    # wrap a command: output streams live and is logged at the same time
    python scripts/record.py run --name cnn_published --collect /kaggle/working/runs/cnn_pub \\
        -- python scripts/cnn_baseline.py --protocol published --data_dir /kaggle/working/data ...

    # record something that already ran (paste or save its output to a file first)
    python scripts/record.py collect --name leakage_audit --collect results --log audit_log.txt

    # commit records/ and push to GitHub (needs a GITHUB_TOKEN Kaggle secret or env var)
    python scripts/record.py push

Large files (checkpoints, feature caches, 16 kHz audio) stay in /kaggle/working and survive through
"Save Version" of the notebook; the manifest records their size and checksum so the paper can cite them.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / "records"
INDEX = RECORDS / "runs.csv"
INDEX_COLS = ["run_id", "name", "started_utc", "minutes", "exit_code", "commit", "device", "command", "note"]
SMALL_EXT = {".json", ".csv", ".md", ".txt", ".tsv", ".yaml", ".yml", ".log"}
REPO = "maruf99khan/MetaAST"


# ----------------------------------------------------------------------------- environment
def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def dirty_files() -> list[str]:
    """Changed files outside records/ ("git status --porcelain" lines are 'XY path'; do not strip the leading space)."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return []
    return [l[3:] for l in out.splitlines() if len(l) > 3 and not l[3:].startswith("records/")]


def _is_within_root(path: Path, root: Path) -> bool:
    """True iff resolved ``path`` is inside resolved ``root`` (safe against sibling-prefix collisions)."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def input_fingerprints(command: list[str], max_mb: float = 50.0) -> dict:
    """sha256 of every existing absolute input file outside ROOT named in command, and file count of folders."""
    out = {}
    for arg in command:
        parts = [arg]
        if "=" in arg:
            parts.append(arg.split("=", 1)[1])
        for part in parts:
            if not part:
                continue
            q = Path(part)
            if not q.is_absolute() or not q.exists() or _is_within_root(q, ROOT):
                continue
            key = str(q)
            if q.is_file() and q.stat().st_size <= max_mb * 1e6:
                out[key] = {"sha256": sha256(q), "bytes": q.stat().st_size}
            elif q.is_dir() and key not in out:
                try:
                    out[key] = {"n_files": sum(1 for f in q.rglob("*") if f.is_file())}
                except OSError:
                    pass
    return out


def _normalise_rel_posix(raw: str) -> str:
    """Normalise legacy mixed separators to POSIX relative path and reject absolute or escaping paths."""
    clean = raw.replace("\\", "/").lstrip("./") if raw.startswith("./") else raw.replace("\\", "/")
    parts = [p for p in clean.split("/") if p not in ("", ".")]
    if clean.startswith("/") or (len(parts) > 0 and ":" in parts[0]) or ".." in parts:
        raise ValueError(f"Unsafe stored_as path in manifest: {raw!r}")
    return "/".join(parts)


def known_files() -> dict[str, str]:
    """sha256 -> 'run_id/stored_as' (POSIX) for every result file already kept in records/ (first copy wins)."""
    seen: dict[str, str] = {}
    runs_dir = RECORDS / "runs"
    if not runs_dir.exists():
        return seen
    for m in sorted(runs_dir.glob("*/manifest.csv")):
        try:
            with open(m, newline="") as f:
                for r in csv.DictReader(f):
                    if r.get("where") == "github" and r.get("sha256") and r["sha256"] not in seen:
                        stored = _normalise_rel_posix(r["stored_as"])
                        seen[r["sha256"]] = f"{m.parent.name}/{stored}"
        except (OSError, ValueError):
            pass
    return seen


def environment() -> dict:
    env = {
        "commit": _git("rev-parse", "--short", "HEAD") or "unknown",
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_files": dirty_files(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")),
    }
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.is_available()
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        env["torch"], env["cuda"], env["gpus"] = None, False, []
    for pkg in ("numpy", "pandas", "scikit-learn", "librosa", "torchaudio", "transformers", "scipy", "hear21passt"):
        try:
            from importlib.metadata import version
            env.setdefault("packages", {})[pkg] = version(pkg)
        except Exception:
            pass
    inp = Path("/kaggle/input")
    if inp.exists():
        env["kaggle_inputs"] = sorted(str(p.relative_to(inp)) for p in inp.glob("*/*/*") if p.is_dir())[:50] \
            or sorted(p.name for p in inp.iterdir())
    return env


def device_label(env: dict) -> str:
    return env["gpus"][0] if env.get("gpus") else "cpu"


# ----------------------------------------------------------------------------- files
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(paths: list[str], dest: Path, max_mb: float) -> list[dict]:
    """Copy small result files into dest. A file identical to one already kept by an earlier run (a shared output
    folder collected again) is not copied a second time: its manifest row points to the first copy."""
    rows = []
    seen = known_files()
    for p in paths:
        src = Path(p)
        files = [src] if src.is_file() else sorted(q for q in src.rglob("*") if q.is_file()) if src.exists() else []
        if not files:
            print(f"[record] note: nothing found at {p}")
        base = src.parent if src.is_file() else src
        for f in files:
            rel = Path(src.name) / f.relative_to(base) if src.is_dir() else Path(f.name)
            rel_posix = _normalise_rel_posix(rel.as_posix())
            size = f.stat().st_size
            small = f.suffix.lower() in SMALL_EXT and size <= max_mb * 1e6
            digest = sha256(f) if size <= 2e9 else ""
            if small and digest in seen:
                rows.append({"source": str(f), "stored_as": "", "bytes": size, "sha256": digest,
                             "where": f"same as {seen[digest]}"})
                continue
            if small:
                target = dest / Path(*rel_posix.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
                seen[digest] = f"{dest.parent.name}/files/{rel_posix}"
            rows.append({"source": str(f), "stored_as": f"files/{rel_posix}" if small else "",
                         "bytes": size, "sha256": digest,
                         "where": "github" if small else "kaggle-output only"})
    return rows


def new_run_dir(name: str) -> tuple[str, Path]:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d_%H%M")
    run_id = f"{stamp}_{name}"
    d = RECORDS / "runs" / run_id
    i = 2
    while d.exists():
        run_id = f"{stamp}_{name}_{i}"
        d = RECORDS / "runs" / run_id
        i += 1
    d.mkdir(parents=True)
    return run_id, d


def finish(run_id: str, d: Path, meta: dict, collect_paths: list[str], max_mb: float) -> None:
    rows = collect(collect_paths, d / "files", max_mb)
    if rows:
        with open(d / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    meta["collected"] = {"github": sum(r["where"] == "github" for r in rows),
                         "already_kept": sum(r["where"].startswith("same as") for r in rows),
                         "kaggle_output_only": sum(r["where"] == "kaggle-output only" for r in rows)}
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    new = not INDEX.exists()
    with open(INDEX, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLS)
        if new:
            w.writeheader()
        w.writerow({"run_id": run_id, "name": meta["name"], "started_utc": meta["started_utc"],
                    "minutes": meta.get("minutes", ""), "exit_code": meta.get("exit_code", ""),
                    "commit": meta["env"]["commit"], "device": device_label(meta["env"]),
                    "command": meta.get("command", ""), "note": meta.get("note", "")})
    print(f"\n[record] saved {d.relative_to(ROOT)}  ({meta['collected']['github']} small files kept for GitHub, "
          f"{meta['collected']['kaggle_output_only']} large files listed in manifest.csv)")
    print("[record] next: python scripts/record.py push   (or paste this output in the thread)")


# ----------------------------------------------------------------------------- commands
def cmd_run(a) -> int:
    if not a.command:
        sys.exit("give the command after --, e.g. record.py run --name x -- python scripts/train.py ...")
    run_id, d = new_run_dir(a.name)
    meta = {"name": a.name, "run_id": run_id, "note": a.note or "", "command": " ".join(a.command),
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "env": environment(),
            "inputs": input_fingerprints(a.command)}
    print(f"[record] {run_id}  commit {meta['env']['commit']}  device {device_label(meta['env'])}", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")  # so progress prints live instead of at the end
    t0 = time.time()
    with open(d / "log.txt", "w") as log:
        proc = subprocess.Popen(a.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1, env=env, cwd=ROOT)
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            code = proc.wait()
            log.write("\n[record] interrupted by user\n")
    meta.update(exit_code=code, minutes=round((time.time() - t0) / 60, 2),
                ended_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    finish(run_id, d, meta, a.collect, a.max_mb)
    if a.push:
        push_rc = cmd_push(a)
        if code == 0 and push_rc != 0:
            return push_rc
    return code


def cmd_collect(a) -> int:
    run_id, d = new_run_dir(a.name)
    meta = {"name": a.name, "run_id": run_id, "note": a.note or "", "command": a.command_text or "",
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "env": environment()}
    if a.log:
        shutil.copy2(a.log, d / "log.txt")
    finish(run_id, d, meta, a.collect, a.max_mb)
    if a.push:
        return cmd_push(a)
    return 0


def cmd_dedupe(a) -> int:
    """One-off clean-up: remove later copies of identical result files (from shared output folders collected by
    several runs), keeping the first copy, which belongs to the run that produced the file."""
    seen: dict[str, str] = {}
    removed = freed = 0
    for d in sorted((RECORDS / "runs").iterdir()):
        m = d / "manifest.csv"
        if not m.exists():
            continue
        with open(m, newline="") as f:
            rows = list(csv.DictReader(f))
        changed = False
        for r in rows:
            if r.get("where") != "github" or not r.get("sha256"):
                continue
            if r["sha256"] in seen:
                p = d / r["stored_as"]
                if p.exists():
                    freed += p.stat().st_size
                    if not a.dry_run:
                        p.unlink()
                removed += 1
                r["where"], r["stored_as"] = f"same as {seen[r['sha256']]}", ""
                changed = True
            else:
                seen[r["sha256"]] = f"{d.name}/{r['stored_as']}"
        if changed and not a.dry_run:
            with open(m, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            for sub in sorted((d / "files").rglob("*"), reverse=True):
                if sub.is_dir() and not any(sub.iterdir()):
                    sub.rmdir()
    print(f"[record] {'would remove' if a.dry_run else 'removed'} {removed} duplicate files ({freed / 1e6:.1f} MB)")
    return 0


def _token() -> str:
    tok = os.environ.get("GITHUB_TOKEN", "")
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient  # only on Kaggle
            tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
        except Exception:
            tok = ""
    return tok


def cmd_push(a) -> int:
    tok = _token()
    if not tok:
        print("[record] no GITHUB_TOKEN secret found: results are saved in records/ but not pushed.\n"
              "[record] paste the output above in the thread instead, or add the secret (see records/README.md).")
        return 1
    msg = getattr(a, "message", None) or f"records: {getattr(a, 'name', 'update')}"
    who = ["-c", "user.name=MetaAST Kaggle", "-c", "user.email=metaast-kaggle@users.noreply.github.com"]
    url = f"https://x-access-token:{tok}@github.com/{REPO}.git"
    branch = _git("rev-parse", "--abbrev-ref", "HEAD") or "main"
    subprocess.run(["git", "add", "records"], cwd=ROOT, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0:
        subprocess.run(["git", *who, "commit", "-q", "-m", msg, "--", "records"], cwd=ROOT, check=True)
    # runs.csv only ever gets rows appended: let git keep both sides' rows when combining.
    attrs = ROOT / ".git" / "info" / "attributes"
    attrs.parent.mkdir(parents=True, exist_ok=True)
    if "records/runs.csv merge=union" not in (attrs.read_text() if attrs.exists() else ""):
        with open(attrs, "a") as fh:
            fh.write("records/runs.csv merge=union\n")
    for attempt in range(4):
        pull = subprocess.run(["git", *who, "pull", "-q", "--rebase", url, branch], cwd=ROOT,
                              capture_output=True, text=True)
        if pull.returncode != 0:
            # Never push from a half-finished rebase: that would push nothing and report success.
            subprocess.run(["git", "rebase", "--abort"], cwd=ROOT, capture_output=True)
            print("[record] could not combine with GitHub's latest records (conflict):\n"
                  + pull.stderr.replace(tok, "***")
                  + "\n[record] your commit is kept locally; paste this output in the thread.")
            return 1
        push = subprocess.run(["git", "push", "-q", url, f"HEAD:{branch}"], cwd=ROOT, capture_output=True, text=True)
        if push.returncode == 0:
            print(f"[record] pushed to github.com/{REPO}/tree/{branch}/records  (commit {_git('rev-parse', '--short', 'HEAD')})")
            return 0
        time.sleep(2 ** attempt)
    err = (pull.stderr + push.stderr).replace(tok, "***")
    print(f"[record] push failed:\n{err}")
    return 1


def main() -> int:
    argv = sys.argv[1:]
    command = []
    if "--" in argv:
        i = argv.index("--")
        argv, command = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "collect"):
        s = sub.add_parser(name)
        s.add_argument("--name", required=True, help="short run name, e.g. cnn_published or ast_f1_s0")
        s.add_argument("--collect", nargs="*", default=[], help="files or folders whose results to keep")
        s.add_argument("--note", help="one line on why this run was made")
        s.add_argument("--max_mb", type=float, default=5.0, help="largest small file copied into the repo")
        s.add_argument("--push", action="store_true", help="push records/ to GitHub when done")
        if name == "collect":
            s.add_argument("--log", help="a saved text file with the run's printed output")
            s.add_argument("--command_text", help="the command that produced these results")
    s = sub.add_parser("push")
    s.add_argument("--message")
    s = sub.add_parser("dedupe")
    s.add_argument("--dry_run", action="store_true")
    a = p.parse_args(argv)
    a.command = command
    return {"run": cmd_run, "collect": cmd_collect, "push": cmd_push, "dedupe": cmd_dedupe}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
