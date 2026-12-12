import numpy as np

from metaast import fields as F
from metaast.context import ContextSpec, resolve_fields
from metaast.data import AuxTargets, fold_split, load_meta
from metaast.tiny import make_tiny_dataset


def test_fold_protocol_and_context(tmp_path):
    meta, weather, _ = make_tiny_dataset(str(tmp_path))
    df = load_meta(meta, weather)
    tr, va, te = fold_split(df, 5)
    assert set(te[F.FOLD].astype(int)) == {5} and set(va[F.FOLD].astype(int)) == {1}
    assert set(tr[F.FOLD].astype(int)) == {2, 3, 4}
    assert not (df[F.SPLIT] == "test").loc[tr.index].any()
    spec = ContextSpec.fit(tr, resolve_fields("all"))
    vals, miss = spec.encode(te)
    assert vals.shape == (len(te), 9) and not miss.any()


def test_class_a_b_fields_cannot_be_inputs():
    import pytest
    for bad in ("engtype", "duration"):
        with pytest.raises(ValueError):
            resolve_fields(bad)


def test_aux_targets_ignore_background(tmp_path):
    meta, weather, _ = make_tiny_dataset(str(tmp_path))
    df = load_meta(meta, weather)
    tr, _, _ = fold_split(df, 1)
    t = AuxTargets(tr).encode(tr)
    bg = tr["y"].to_numpy() == 0
    assert (t["engtype"][bg] == -1).all() and np.isnan(t["mtow"][bg]).all()
    assert (t["engtype"][~bg] >= 0).all()


def test_engtype_targets_cover_real_values():
    import numpy as np
    import pandas as pd

    from metaast.data import AuxTargets

    df = pd.DataFrame({
        "y": [1, 1, 1, 1, 1, 0],
        "engtype": ["turbofan", "turboprop", "piston", "turboshaft", "Turbofan", "turbofan"],
        "engnum": [2, 2, 1, 2, 4, 2], "altitude": [3000, 3200, 2900, 3400, 3500, 3000],
        "mtow": [70000, 20000, 1000, 5000, 400000, 70000],
    })
    enc = AuxTargets(df).encode(df)
    assert enc["engtype"].tolist() == [0, 1, 2, -1, 0, -1]  # turboshaft ignored, background never supervised
    assert enc["engnum"].tolist() == [1, 1, 0, 1, 0, -1]


def test_hex_grouped_folds_separate_airframes(tmp_path):
    import pandas as pd

    from metaast.data import hex_grouped_folds, is_heldout
    from tests.synth import make_meta

    p = tmp_path / "m.csv"
    make_meta(n_sessions=60, per_session=12).to_csv(p, index=False)
    df = load_meta(str(p))
    hx = hex_grouped_folds(df)
    cv = hx[~is_heldout(hx)]
    ac = cv[cv["y"] == 1]
    per_hex = ac.groupby(F.HEX_ID)[F.FOLD].nunique()
    assert (per_hex == 1).all(), "an airframe appears in two folds"
    # the official scheme does mix airframes (this is the leak being checked)
    off = df[~is_heldout(df)]
    assert (off[off["y"] == 1].groupby(F.HEX_ID)[F.FOLD].nunique() > 1).any()
    # background rows and the held-out split keep their folds
    pd.testing.assert_series_equal(F.fold_of(hx)[df["y"] == 0].reset_index(drop=True),
                                   F.fold_of(df)[df["y"] == 0].reset_index(drop=True))
    assert (hx[is_heldout(hx)][F.FOLD].astype(str) == df[is_heldout(df)][F.FOLD].astype(str)).all()
    counts = ac[F.FOLD].value_counts()
    assert counts.min() > 0.5 * counts.max()  # reasonably balanced
    for k in range(1, 6):
        tr, va, te = fold_split(hx, k, check_sessions=False)
        assert not set(tr[F.HEX_ID].dropna()) & set(te[F.HEX_ID].dropna())


def test_engtype_eval_macro_f1():
    import pandas as pd

    from metaast.data import AuxTargets
    import sys
    sys.path.insert(0, "scripts")
    import train

    clips = pd.DataFrame({"filename": ["a", "b", "c", "d"], "y": [1, 1, 1, 0],
                          "engtype": ["turbofan", "turboprop", "piston", "turbofan"],
                          "engnum": [2, 2, 1, 2], "altitude": [3000, 3100, 3200, 3000], "mtow": [7e4, 2e4, 1e3, 7e4]})
    seg = pd.DataFrame({"filename": ["a", "a", "b", "c", "d"], "label": [1, 1, 1, 1, 0],
                        "eng_0": [0.9, 0.7, 0.2, 0.1, 0.5], "eng_1": [0.05, 0.2, 0.7, 0.8, 0.3], "eng_2": [0.05, 0.1, 0.1, 0.1, 0.2]})
    r = train.engtype_eval(seg, clips, AuxTargets(clips))
    assert r["n_clips"] == 3 and r["classes"] == {"jet": 1, "turboprop": 1, "piston": 1}
    assert abs(r["accuracy"] - 2 / 3) < 1e-9  # clip c (piston) predicted turboprop


def test_subsample_train_is_stratified_and_deterministic():
    import pandas as pd
    from metaast.data import subsample_train

    df = pd.DataFrame({"filename": [f"c{i:03d}.wav" for i in range(200)], "y": [1] * 50 + [0] * 150})
    s1 = subsample_train(df, 0.1, seed=0)
    assert (s1["y"] == 1).sum() == 5 and (s1["y"] == 0).sum() == 15
    # same rows in another order and with string labels (as in cnn_baseline) give the same clips
    other = df.sample(frac=1, random_state=3).assign(y=lambda d: d["y"].astype(str))
    assert set(subsample_train(other, 0.1, seed=0)["filename"]) == set(s1["filename"])
    assert set(subsample_train(df, 0.1, seed=1)["filename"]) != set(s1["filename"])
    assert subsample_train(df, 1.0) is df


def test_pos_control_field_matches_label_share_and_is_not_in_all():
    import numpy as np
    import pandas as pd
    import pytest
    from metaast.context import POS_CONTROL, add_pos_control, resolve_fields

    df = pd.DataFrame({"filename": [f"f{i:04d}.wav" for i in range(2000)], "y": np.arange(2000) % 2})
    out = add_pos_control(df, 0.9)
    agree = (out[POS_CONTROL].astype(int) == out["y"]).mean()
    assert 0.87 < agree < 0.93
    shuffled = add_pos_control(df.sample(frac=1, random_state=3), 0.9).sort_index()
    assert (shuffled[POS_CONTROL] == out[POS_CONTROL]).all()  # same field whatever the row order
    assert POS_CONTROL not in resolve_fields("all")
    with pytest.raises(ValueError):
        add_pos_control(df, 0.4)
