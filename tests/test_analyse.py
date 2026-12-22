"""scripts/analyse.py: run collection, de-duplication, exclusions and the paired test, on synthetic run JSONs."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyse  # noqa: E402


def _write(root: Path, run: str, name: str, body: dict) -> None:
    d = root / "runs" / run / "files" / "x"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(body))


def _train_json(variant, fold, seed, env, cv, **extra):
    j = {"variant": variant, "fold": fold, "seed": seed, "n_train": 978, "n_test": 280, "args": {"epochs": 25},
         "test_fold": {"clip": {"ap": cv}}, "env": {"ap": env}}
    j.update(extra)
    return j


def test_collect_and_paired(tmp_path):
    rng = np.random.default_rng(0)
    for seed in (0, 1, 2):
        for fold in range(1, 6):
            _write(tmp_path, f"2026-12-08_10{seed}{fold}_a", f"a_{seed}{fold}", _train_json("ast", fold, seed, 0.96 + rng.normal(0, 0.005), 0.99))
            _write(tmp_path, f"2026-12-08_11{seed}{fold}_b", f"b_{seed}{fold}", _train_json("cnn", fold, seed, 0.88 + rng.normal(0, 0.005), 0.97))
    # excluded: shuffle check, timing run (2 epochs), tiny
    _write(tmp_path, "2026-12-09_0000_s", "s", _train_json("ast", 1, 9, 0.5, 0.5, args={"epochs": 1, "shuffle_labels": True}))
    _write(tmp_path, "2026-12-09_0001_t", "t", _train_json("ast", 1, 8, 0.5, 0.5, args={"epochs": 2}))
    # duplicate of ast fold 1 seed 0 without env, older and newer: the one with env wins
    _write(tmp_path, "2026-12-09_0002_d", "d", _train_json("ast", 1, 0, np.nan, 0.5))
    df = analyse.collect(tmp_path)
    assert len(df) == 30 and set(df["seed"]) == {0, 1, 2}
    r = analyse.paired(df, "ast", "cnn", "env_ap")
    assert r["n_pairs"] == 15 and r["wins"] == 15 and r["mean_diff"] > 0.07 and r["p"] < 1e-6
    assert analyse.paired(df[df["fold"] < 5], "ast", "cnn", "env_ap") is None  # incomplete folds are not tested
    text = analyse.comparison_table(df, "cnn", "env_ap")
    assert "| ast | +7.8" in text or "| ast | +8" in text


def test_void_runs_and_variant_labels(tmp_path):
    for seed in (0, 1, 2):
        for fold in range(1, 6):
            _write(tmp_path, f"2026-12-08_20{seed}{fold}_m", f"m{seed}{fold}",
                   _train_json("m2", fold, seed, 0.97, 0.99, args={"epochs": 25, "fields": "mic,location,month"}))
    _write(tmp_path, "2026-12-08_1111_bad", "bad", _train_json("m1", 1, 0, 0.5, 0.5))
    _write(tmp_path, "2026-12-08_1112_hex", "hex", _train_json("m1", 1, 0, 0.9, 0.9, args={"epochs": 25, "fold_scheme": "hex"}))
    (tmp_path / "void_runs.txt").write_text("2026-12-08_1111_bad  # test\n")
    df = analyse.collect(tmp_path)
    assert set(df["variant"]) == {"m2_nohour", "m1_hexfolds"}


def test_shuffle_section(tmp_path):
    for seed, auc in ((0, 0.77), (1, 0.45), (2, 0.55)):
        _write(tmp_path, f"2026-12-08_30{seed}_s", f"s{seed}", _train_json("ast", 1, seed, 0.5, 0.5, args={"epochs": 1, "shuffle_labels": True},
                                                                     test_fold={"clip": {"ap": 0.5, "roc_auc": auc}}))
    text = analyse.shuffle_section(tmp_path)
    assert "2 of 3 seeds above 0.5" in text and "| 1 | 0.450 |" in text


def test_labels_for_todays_controls_and_ablations():
    lab = analyse._label
    assert lab({"variant": "m2", "args": {"pos_control": 0.9}}) == "m2_posctrl90"
    assert lab({"variant": "m1", "args": {"lam": 1.0}}) == "m1_lam1"
    assert lab({"variant": "m1", "args": {"lam": 0.3}}) == "m1"
    assert lab({"variant": "m2", "args": {"fields": "sensor"}}) == "m2_fields-sensor"
    assert lab({"variant": "m2", "args": {"layers": "0,1,2,3"}}) == "m2_layers0-1-2-3"
    assert lab({"variant": "m2", "args": {"all_tokens": True}}) == "m2_alltokens"
    assert lab({"variant": "ast", "args": {"selftrain": True}}) == "ast_st"
    assert lab({"variant": "ast", "args": {"selftrain": True, "st_prior": 0.5}}) == "ast_st50"


def test_planb_reruns_never_overwrite_baselines(tmp_path):
    # Original baseline runs
    _write(tmp_path, "2026-12-08_1848_cnn_metaast_s0_f1", "cnn_mfcc_f1_s0",
           {"protocol": "metaast", "variant": "cnn_mfcc", "fold": 1, "seed": 0, "n_train": 978, "n_test": 279,
            "cv": {"clip_mean": {"ap": 0.99}}, "env": {"ap": 0.85}})
    _write(tmp_path, "2026-12-08_1900_ast_s0_f1", "ast_f1_s0", _train_json("ast", 1, 0, 0.96, 0.99))
    # Plan B reruns: CNN prior-0.5 self-train + AST weight-keeping checkpoint
    _write(tmp_path, "2026-12-21_2222_cnn_st05_env_s0_f1", "cnn_mfcc_f1_s0",
           {"protocol": "metaast", "variant": "cnn_mfcc", "fold": 1, "seed": 0, "n_train": 978, "n_test": 279,
            "cv": {"clip_mean": {"ap": 0.98}}, "env": {"ap": 0.82},
            "selftrain": {"settings": {"st_prior": 0.5}}})
    _write(tmp_path, "2026-12-21_2300_ast_planb_ckpt_s0_f1", "ast_f1_s0", _train_json("ast", 1, 0, 0.91, 0.99))

    df = analyse.collect(tmp_path)
    by_var = dict(zip(df["variant"], df["env_ap"]))
    assert set(by_var) == {"cnn_mfcc", "cnn_mfcc_st50", "ast"}
    assert abs(by_var["cnn_mfcc"] - 0.85) < 1e-9
    assert abs(by_var["cnn_mfcc_st50"] - 0.82) < 1e-9
    assert abs(by_var["ast"] - 0.96) < 1e-9
