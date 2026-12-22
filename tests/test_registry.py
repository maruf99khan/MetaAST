"""Tests for metaast.registry quarantine enforcement, pinned artifact resolution, and offline guards."""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from metaast import registry  # noqa: E402
import eval_q1_3a as q3a  # noqa: E402
import paper_figs_q1 as pfq  # noqa: E402


def test_live_void_runs_and_pinned_artifacts():
    rec = Path(__file__).resolve().parents[1] / "records"
    voids = registry.load_void_runs(rec)
    for bad in (
        "2026-12-21_2214_eval3k_cnn_s0",
        "2026-12-22_0712_q1_3a_psd",
        "2026-12-22_0733_q1_3a_external",
        "2026-12-22_0900_q1_3b_ft_efficientat",
        "2026-12-22_0913_q1_3a_snr_stream",
        "2026-12-22_0914_q1_3b_ft_efficientat_mictilt",
        "2026-12-22_0933_q1_3b_ft_ast_mictilt",
    ):
        assert bad in voids
        with pytest.raises(ValueError, match="quarantined"):
            registry.resolve_pinned_artifact(rec, bad, "any.json")

    # Usable 2235 CNN export and 1136 PSD v2 must resolve cleanly and pass manifest SHA-256 verification
    p_cnn = registry.resolve_pinned_artifact(rec, "2026-12-21_2235_eval3k_cnn_s0", "eval3k_cnn/cnn_ckpt_3k_summary.json")
    assert p_cnn.is_file()
    p_psd = registry.resolve_pinned_artifact(rec, "2026-12-22_1136_q1_psd_v2", "q1_psd_v2/psd_summary.json")
    assert p_psd.is_file()

    # Exact 10*log10 band-share contrast from PSD v2 matches independent calculation
    import json
    s = json.loads(p_psd.read_text(encoding="utf-8"))
    c_bg = pfq.band_share_contrast_db(s, "bg")
    assert abs(c_bg["band_60_500hz"] - 0.15045) < 0.005
    assert abs(c_bg["band_500_2000hz"] - (-2.896)) < 0.01
    assert abs(c_bg["band_2000_7500hz"] - 1.542) < 0.01


def test_registry_rejects_bad_hash_escape_and_quarantined_zeroshot_fields(tmp_path):
    rec = tmp_path / "records"
    rdir = rec / "runs" / "2026-12-22_9999_ok"
    fdir = rdir / "files" / "sub"
    fdir.mkdir(parents=True)
    art = fdir / "a.json"
    art.write_text('{"ok": 1}', encoding="utf-8")
    good_h = registry.sha256_file(art)

    # Legacy backslash manifest entry still verifies
    with open(rdir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["source", "stored_as", "bytes", "sha256", "where"])
        w.writeheader()
        w.writerow({"source": "a.json", "stored_as": r"files\sub\a.json", "bytes": 9, "sha256": good_h, "where": "github"})

    assert registry.resolve_pinned_artifact(rec, "2026-12-22_9999_ok", "sub/a.json", expected_sha256=good_h) == art

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        registry.resolve_pinned_artifact(rec, "2026-12-22_9999_ok", "sub/a.json", expected_sha256="0" * 64)

    with pytest.raises(ValueError, match="Unsafe"):
        registry.resolve_pinned_artifact(rec, "2026-12-22_9999_ok", "../escape.json")

    with pytest.raises(FileNotFoundError):
        registry.resolve_pinned_artifact(rec, "2026-12-22_9999_ok", "sub/missing.json")

    # Quarantined zero-shot EM fields in 0820 external_v2 must be rejected while raw fields pass
    with pytest.raises(ValueError, match="quarantined"):
        registry.check_field_eligible("2026-12-22_0820_q1_3a_external_v2", "probe_ast_zeroshot.airplane_2pct.em_ece")
    with pytest.raises(ValueError, match="quarantined"):
        registry.check_field_eligible("2026-12-22_0820_q1_3a_external_v2", "probe_passt_zeroshot.airplane_2pct.op_em")
    registry.check_field_eligible("2026-12-22_0820_q1_3a_external_v2", "probe_ast_zeroshot.airplane_2pct.raw_ece")


def test_esc50_offline_fail_fast_no_implicit_download(tmp_path, monkeypatch):
    def _forbid(*a, **kw):
        raise AssertionError("Implicit network download must never run!")

    monkeypatch.setattr(q3a.urllib.request, "urlretrieve", _forbid)
    with pytest.raises(FileNotFoundError, match="Implicit downloads are disabled"):
        q3a.ensure_esc50(tmp_path / "missing_esc50")
