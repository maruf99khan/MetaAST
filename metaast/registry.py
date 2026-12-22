"""Explicit run eligibility registry, quarantine enforcement, and pinned artifact resolver.

Prevents scripts, tables, and figures from accidentally selecting quarantined runs, stale PDFs,
ambiguous latest-match globs, corrupted hashes, or unsupported fields (such as binary-prior EM
computed on zero-shot AudioSet heads).
"""
from __future__ import annotations

import csv
import fnmatch
import hashlib
from pathlib import Path

# Run-scoped field quarantines (raw metrics remain eligible; listed field globs are rejected)
INELIGIBLE_FIELDS: dict[str, tuple[str, ...]] = {
    "2026-12-22_0820_q1_3a_external_v2": (
        "*_zeroshot.*.em_*",
        "*_zeroshot.*.op_em",
        "*_zeroshot.*.op_em.*",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_void_runs(records_dir: Path) -> set[str]:
    """Return quarantined run IDs from ``records/void_runs.txt``."""
    vf = Path(records_dir) / "void_runs.txt"
    if not vf.exists():
        return set()
    return {
        ln.split("#", 1)[0].strip()
        for ln in vf.read_text(encoding="utf-8").splitlines()
        if ln.split("#", 1)[0].strip()
    }


def is_void_run(run_id: str, records_dir: Path) -> bool:
    return str(run_id) in load_void_runs(records_dir)


def check_field_eligible(run_id: str, field_path: str) -> None:
    """Raise ValueError if ``field_path`` is quarantined for ``run_id``."""
    patterns = INELIGIBLE_FIELDS.get(str(run_id), ())
    for pat in patterns:
        if fnmatch.fnmatch(field_path, pat):
            raise ValueError(f"Field {field_path!r} is quarantined for run {run_id!r} (matched {pat!r})")


def _safe_rel_posix(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if norm.startswith("/") or (parts and ":" in parts[0]) or ".." in parts:
        raise ValueError(f"Unsafe relative artifact path: {rel_path!r}")
    return "/".join(parts)


def resolve_pinned_artifact(
    records_dir: Path | str,
    run_id: str,
    rel_path: str,
    expected_sha256: str | None = None,
    verify_manifest: bool = True,
) -> Path:
    """Resolve an exact, non-quarantined run artifact and verify integrity against manifest and optional pin.

    Args:
        records_dir: Path to ``records/``.
        run_id: Exact run folder name under ``records/runs/``.
        rel_path: Path relative to ``records/runs/<run_id>/files/`` (forward slashes).
        expected_sha256: Optional raw SHA-256 hex digest pin.
        verify_manifest: When True and ``manifest.csv`` exists, check the file's SHA-256 against the manifest
            (normalising legacy backslash separators on read).
    """
    rec = Path(records_dir)
    if is_void_run(run_id, rec):
        raise ValueError(f"Run {run_id!r} is quarantined in void_runs.txt and ineligible for results/figures.")

    run_dir = rec / "runs" / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Pinned run directory not found: {run_dir}")

    rel_norm = _safe_rel_posix(rel_path)
    target = run_dir / "files" / Path(*rel_norm.split("/"))
    if not target.is_file():
        raise FileNotFoundError(f"Pinned artifact not found: {target}")

    actual_hash = sha256_file(target)
    if expected_sha256 is not None and actual_hash.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {run_id}/{rel_norm}: expected {expected_sha256}, got {actual_hash}"
        )

    if verify_manifest:
        mpath = run_dir / "manifest.csv"
        if mpath.is_file():
            wanted_stored = f"files/{rel_norm}"
            manifest_hash = None
            with open(mpath, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    stored = (row.get("stored_as") or "").replace("\\", "/")
                    if stored == wanted_stored:
                        manifest_hash = (row.get("sha256") or "").strip()
                        break
            if manifest_hash:
                # Allow LF/CRLF normalization only if raw bytes differ strictly by line endings?
                # No: verify raw hash strictly unless text CRLF-normalized checkout matches LF hash!
                if actual_hash.lower() != manifest_hash.lower():
                    lf_hash = hashlib.sha256(target.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                    if lf_hash.lower() != manifest_hash.lower():
                        raise ValueError(
                            f"Manifest SHA-256 mismatch for {run_id}/{rel_norm}: "
                            f"manifest={manifest_hash}, disk={actual_hash}"
                        )
    return target
