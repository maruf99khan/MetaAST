import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metaast import audit as A  # noqa: E402
from metaast import fields as F  # noqa: E402
from synth import make_meta  # noqa: E402


def _prep(df):
    return F.add_artefact_fields(F.add_time_fields(F.normalise_columns(df)))


def test_fields_interface():
    df = _prep(make_meta(n_sessions=10))
    assert F.SPLIT in df.columns and "train-test" not in df.columns
    y = F.label_of(df)
    assert y.dtype == np.int64 and set(np.unique(y)) <= {0, 1}
    assert df["hour"].between(0, 23).all() and df["month"].between(1, 12).all()
    assert df["date"].str.match(r"^\d{4}-\d{2}-\d{2}$").all()


@pytest.mark.parametrize("raw,exp", [([0, 1], [0, 1]), (["aircraft", "background"], [1, 0]),
                                     ([1.0, 0.0], [1, 0]), (["1", "0"], [1, 0])])
def test_label_encodings(raw, exp):
    assert F.label_of(pd.DataFrame({"class": raw})).tolist() == exp


def test_label_rejects_unknown():
    with pytest.raises(ValueError):
        F.label_of(pd.DataFrame({"class": [0, 2]}))


def test_time_formats():
    df = pd.DataFrame({"date": ["2022-12-08"] * 3, "time": ["09-05-46", "17:30:00", "230000"]})
    assert F.add_time_fields(df)["hour"].tolist() == [9, 17, 23]


def test_fold_plan():
    plan = A.fold_plan([1, 2, 3, 4, 5])
    assert plan[0] == (1, 2, [3, 4, 5]) and plan[-1] == (5, 1, [2, 3, 4])


def test_audit_clean_context_passes():
    res = A.run_audit(_prep(make_meta()), seeds=[0])
    s = res.summary.set_index("group")
    assert s.loc["duration_only", "test_roc_auc"] > 0.95
    assert s.loc["aircraft_fields_A", "test_roc_auc"] > 0.95
    assert s.loc["context_C", "val_roc_auc"] < 0.70
    assert res.gate["passed"] and res.gate["wiring_ok"] and not res.gate["rule_6_4_applied"]
    assert set(res.gate["approved_context_fields"]) == {"mic", "location", "hour", "month"}


def test_audit_hour_shortcut_triggers_rule_64():
    res = A.run_audit(_prep(make_meta(hour_leak=True)), seeds=[0])
    assert res.gate["rule_6_4_applied"]
    assert res.gate["history"][1]["dropped"] == "hour"
    assert "hour" not in res.gate["approved_context_fields"]
    assert res.gate["passed"]


def test_split_checks_and_hex_overlap():
    df = _prep(make_meta())
    c = A.split_checks(df)
    assert c["sessions_in_multiple_buckets"] == 0 and c["duplicate_filenames"] == 0
    assert c["hex_ids_in_multiple_buckets"] > 0  # synthetic hexes reused across folds
    assert c["test_after_train"] is True and c["hard_failures"] == []
    bad = df.copy()
    bad.loc[bad.index[0], "session"] = bad.loc[bad.index[-1], "session"]
    assert "sessions span several folds/splits" in A.split_checks(bad)["hard_failures"]


def test_cli_end_to_end(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import leakage_audit
    meta = tmp_path / "sample_meta.csv"
    make_meta().to_csv(meta, index=False)
    w = []
    for loc in (0, 1):
        for d in pd.date_range("2022-12-01", periods=60).strftime("%Y-%m-%d"):
            for h in range(24):
                w.append(dict(location=loc, date=d, hour=h, temperature_2m=20.0 + h % 5,
                              relative_humidity_2m=50.0, wind_speed_10m=3.0,
                              wind_direction_10m=180.0, precipitation=0.0))
    pd.DataFrame(w).to_csv(tmp_path / "weather.csv", index=False)
    rc = leakage_audit.main(["--meta", str(meta), "--weather", str(tmp_path / "weather.csv"),
                             "--out", str(tmp_path / "res"), "--seeds", "0"])
    assert rc == 0
    summ = pd.read_csv(tmp_path / "res" / "leakage_audit.csv")
    assert {"weather_C", "field_temperature_2m", "context_C"} <= set(summ["group"])
    gate = json.loads((tmp_path / "res" / "audit_gate.json").read_text())
    assert gate["passed"] and "temperature_2m" in gate["approved_context_fields"]
