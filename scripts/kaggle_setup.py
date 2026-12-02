"""Kaggle: find AeroSonicDB under /kaggle/input and build /kaggle/working/data with the layout the scripts expect.

The Kaggle copy (gray8ed/audio-dataset-of-low-flying-aircraft-aerosonicdb) nests its folders one level deeper
(audio/audio/{0,1}, env_audio/env_audio/*.wav). This links them, copying nothing:

    /kaggle/working/data/audio/{0,1}/*.wav
    /kaggle/working/data/env_audio/{1..6}_AUDIO.wav
    /kaggle/working/data/sample_meta.csv, environment_class_mappings.csv, environment_mappings_raw.csv

Usage:  python scripts/kaggle_setup.py [--input /kaggle/input] [--out /kaggle/working/data]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def find_inner(root: Path, name: str) -> Path | None:
    """Deepest folder called ``name`` under root that holds files or class subfolders."""
    cands = sorted((p for p in root.rglob(name) if p.is_dir()), key=lambda p: -len(p.parts))
    return cands[0] if cands else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/data")
    a = ap.parse_args()
    metas = sorted(Path(a.input).rglob("sample_meta.csv"))
    if not metas:
        sys.exit(f"sample_meta.csv not found under {a.input}: is the AeroSonicDB dataset added to the notebook?")
    D = metas[0].parent
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    links = {"audio": find_inner(D, "audio"), "env_audio": find_inner(D, "env_audio")}
    for f in ("sample_meta.csv", "environment_class_mappings.csv", "environment_mappings_raw.csv"):
        links[f] = D / f if (D / f).exists() else None
    for name, src in links.items():
        dst = out / name
        if src is None:
            print(f"  missing: {name}")
            continue
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
        print(f"  {name:32s} -> {src}")
    n_air = len(list((out / "audio" / "1").glob("*.wav"))) if (out / "audio" / "1").exists() else 0
    n_bg = len(list((out / "audio" / "0").glob("*.wav"))) if (out / "audio" / "0").exists() else 0
    n_env = len(list((out / "env_audio").glob("*_AUDIO.wav"))) if (out / "env_audio").exists() else 0
    print(f"dataset {D}\ndata dir {out}: {n_air} aircraft wavs, {n_bg} background wavs, {n_env} env files")
    return 0 if n_air and n_bg else 1


if __name__ == "__main__":
    sys.exit(main())
