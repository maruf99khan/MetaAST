"""record.py keeps one copy of each result file and fingerprints its inputs."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import record  # noqa: E402


def _rows(d: Path):
    with open(d / "manifest.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_shared_output_folder_is_kept_once(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "ROOT", tmp_path)
    monkeypatch.setattr(record, "RECORDS", tmp_path / "records")
    monkeypatch.setattr(record, "INDEX", tmp_path / "records" / "runs.csv")
    out = tmp_path / "kaggle" / "runs"
    out.mkdir(parents=True)
    (out / "ast_f1_s0.json").write_text('{"a": 1}')
    meta = {"name": "x", "started_utc": "t", "env": {"commit": "c", "gpus": []}}
    run1, d1 = record.new_run_dir("ast_f1")
    record.finish(run1, d1, dict(meta), [str(out)], 5.0)
    (out / "ast_f2_s0.json").write_text('{"a": 2}')  # second job writes into the same folder
    run2, d2 = record.new_run_dir("ast_f2")
    record.finish(run2, d2, dict(meta), [str(out)], 5.0)
    r2 = {Path(r["source"]).name: r for r in _rows(d2)}
    assert r2["ast_f1_s0.json"]["where"] == f"same as {run1}/files/runs/ast_f1_s0.json"
    assert not (d2 / "files" / "runs" / "ast_f1_s0.json").exists()
    assert r2["ast_f2_s0.json"]["where"] == "github" and (d2 / "files" / "runs" / "ast_f2_s0.json").exists()


def test_dedupe_removes_later_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "ROOT", tmp_path)
    monkeypatch.setattr(record, "RECORDS", tmp_path / "records")
    monkeypatch.setattr(record, "INDEX", tmp_path / "records" / "runs.csv")
    monkeypatch.setattr(record, "known_files", lambda: {})  # simulate the old behaviour: copy everything
    out = tmp_path / "o"
    out.mkdir()
    (out / "r.json").write_text("{}")
    meta = {"name": "x", "started_utc": "t", "env": {"commit": "c", "gpus": []}}
    ids = []
    for n in ("a", "b"):
        rid, d = record.new_run_dir(n)
        record.finish(rid, d, dict(meta), [str(out)], 5.0)
        ids.append((rid, d))
    record.cmd_dedupe(type("A", (), {"dry_run": False})())
    assert (ids[0][1] / "files" / "o" / "r.json").exists() and not (ids[1][1] / "files" / "o" / "r.json").exists()
    assert _rows(ids[1][1])[0]["where"].startswith(f"same as {ids[0][0]}")


def test_input_fingerprints(tmp_path):
    f = tmp_path / "meta.csv"
    f.write_text("a,b\n1,2\n")
    (tmp_path / "wavs").mkdir()
    (tmp_path / "wavs" / "x.npy").write_bytes(b"0")
    fp = record.input_fingerprints(["python", "train.py", "--meta", str(f), f"--wav_dir={tmp_path / 'wavs'}"])
    assert fp[str(f)]["sha256"] == record.sha256(f) and fp[str(tmp_path / "wavs")]["n_files"] == 1


def test_windows_spaces_nested_duplicates_and_sibling_prefix_collision(tmp_path, monkeypatch):
    root = tmp_path / "MetaAST"
    sibling = tmp_path / "MetaAST_inputs"  # shares string prefix with ROOT!
    root.mkdir()
    (sibling / "dir with spaces" / "sub").mkdir(parents=True)
    ext_file = sibling / "dir with spaces" / "sub" / "sample meta.csv"
    ext_file.write_text("a,b\n1,2\n")
    in_root = root / "inside.csv"
    in_root.write_text("x\n")

    monkeypatch.setattr(record, "ROOT", root)
    monkeypatch.setattr(record, "RECORDS", root / "records")
    monkeypatch.setattr(record, "INDEX", root / "records" / "runs.csv")

    fp = record.input_fingerprints(["python", "train.py", "--meta", str(ext_file), "--local", str(in_root)])
    # Sibling-prefix external file MUST be fingerprinted; file inside ROOT MUST be excluded
    assert str(ext_file) in fp and fp[str(ext_file)]["sha256"] == record.sha256(ext_file)
    assert str(in_root) not in fp

    # Nested duplicate basenames serialize POSIX forward slashes and deduplicate cleanly
    out = sibling / "nested_out"
    (out / "a").mkdir(parents=True)
    (out / "b").mkdir(parents=True)
    (out / "a" / "res.json").write_text('{"k": 1}')
    (out / "b" / "res.json").write_text('{"k": 2}')
    meta = {"name": "n", "started_utc": "t", "env": {"commit": "c", "gpus": []}}
    r1, d1 = record.new_run_dir("nested")
    record.finish(r1, d1, dict(meta), [str(out)], 5.0)
    rows1 = _rows(d1)
    assert all("\\" not in r["stored_as"] for r in rows1)
    assert {r["stored_as"] for r in rows1} == {"files/nested_out/a/res.json", "files/nested_out/b/res.json"}

    # Unsafe stored_as traversal is rejected
    import pytest
    with pytest.raises(ValueError):
        record._normalise_rel_posix("../escape.json")
    with pytest.raises(ValueError):
        record._normalise_rel_posix("/abs/path.json")
