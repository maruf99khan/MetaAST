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
