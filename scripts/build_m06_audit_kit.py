#!/usr/bin/env python
"""Milestone M06: 100-clip single-author blinded listening audit kit builder & analytical sensitivity analyzer.

Stratified sampling design (locked in Decision 30 / Plan v4):
  * 35 Mic-1 background clips (stratified across AST 5-fold mean score bands: high >=0.5, mid [0.1,0.5), low <0.1)
  * 35 Mic-2 background clips (stratified across AST 5-fold mean score bands: high >=0.5, mid [0.1,0.5), low <0.1)
  * 15 Mic-1 aircraft clips   (stratified across AST 5-fold mean score bands: low <0.5, mid [0.5,0.9), high >=0.9)
  * 15 Mic-2 aircraft clips   (stratified across AST 5-fold mean score bands: low <0.5, mid [0.5,0.9), high >=0.9)

Guarantees:
  * Opaque shuffled IDs ``clip_001.wav .. clip_100.wav`` inside ``audit_100_blinded.zip``.
  * ZERO class, microphone, date, site, or score metadata inside the listening ZIP or blank CSV.
  * Exact Horvitz-Thompson inclusion weights ``w_h = N_h / n_h`` summing to the exact population N (7,573).
  * Separate sealed linkage key ``audit_key_SEALED.csv`` with per-clip WAV SHA-256 digests.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_asdb3k as e3k  # noqa: E402
from metaast import registry  # noqa: E402

GROUP_QUOTAS: dict[tuple[str, int], int] = {
    ("1", 0): 35,
    ("2", 0): 35,
    ("1", 1): 15,
    ("2", 1): 15,
}


def _assign_band(label: int, score: float) -> str:
    if int(label) == 0:
        if score >= 0.5:
            return "bg_high_ge05"
        if score >= 0.1:
            return "bg_mid_01_05"
        return "bg_low_lt01"
    if score < 0.5:
        return "ac_low_lt05"
    if score < 0.9:
        return "ac_mid_05_09"
    return "ac_high_ge09"


def _allocate_subquotas(band_counts: dict[str, int], total_n: int, priority_order: list[str]) -> dict[str, int]:
    """Allocate ``total_n`` across non-empty bands, prioritizing high-information tail bands while keeping >=1 per non-empty band."""
    non_empty = [b for b in priority_order if band_counts.get(b, 0) > 0]
    total_avail = sum(band_counts[b] for b in non_empty)
    if total_avail < total_n:
        raise ValueError(f"Requested {total_n} clips but only {total_avail} available in {band_counts}")

    # Target weights: over-sample high-score background & low-score aircraft while covering full population!
    # 50% / 30% / 20% split across priority order, capped by available stratum size.
    raw_fracs = [0.50, 0.30, 0.20][: len(non_empty)]
    frac_sum = sum(raw_fracs)
    alloc = {b: 0 for b in non_empty}
    for b, fr in zip(non_empty, raw_fracs):
        want = max(1, int(round(total_n * (fr / frac_sum))))
        alloc[b] = min(band_counts[b], want)

    # Adjust exact sum to total_n deterministically
    while sum(alloc.values()) < total_n:
        for b in non_empty:
            if alloc[b] < band_counts[b] and sum(alloc.values()) < total_n:
                alloc[b] += 1
    while sum(alloc.values()) > total_n:
        for b in reversed(non_empty):
            if alloc[b] > 1 and sum(alloc.values()) > total_n:
                alloc[b] -= 1
    assert sum(alloc.values()) == total_n
    return alloc


def sample_stratified_audit(meta3k: pd.DataFrame, ast_clip_preds: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Select 100 stratified clips with exact Horvitz-Thompson inclusion weights."""
    ast_mean = (
        ast_clip_preds.groupby("filename", as_index=False)
        .agg(ast_mean_score=("score", "mean"), ast_sd_score=("score", "std"))
    )
    ast_mean["ast_sd_score"] = ast_mean["ast_sd_score"].fillna(0.0)
    df = meta3k.merge(ast_mean, on="filename", how="inner")
    if len(df) != len(meta3k):
        raise ValueError(f"Prediction merge mismatch: meta3k={len(meta3k)} vs merged={len(df)}")

    df["band"] = [
        _assign_band(int(lb), float(sc))
        for lb, sc in zip(df["label"].to_numpy(), df["ast_mean_score"].to_numpy())
    ]
    df["stratum"] = "mic" + df["mic"].astype(str) + "_y" + df["label"].astype(str) + "_" + df["band"]

    rng = np.random.default_rng(seed)
    chosen_parts = []
    stratum_summary = {}

    for (mic_val, lab_val), quota in GROUP_QUOTAS.items():
        sub = df[(df["mic"].astype(str) == mic_val) & (df["label"].astype(int) == lab_val)].copy()
        prio = ["bg_high_ge05", "bg_mid_01_05", "bg_low_lt01"] if lab_val == 0 else ["ac_low_lt05", "ac_mid_05_09", "ac_high_ge09"]
        bcounts = {b: int((sub["band"] == b).sum()) for b in prio}
        sub_alloc = _allocate_subquotas(bcounts, quota, prio)
        for b, n_take in sub_alloc.items():
            bsub = sub[sub["band"] == b].sort_values(["date", "filename"], kind="mergesort").reset_index(drop=True)
            N_h = len(bsub)
            idx = np.sort(rng.choice(N_h, size=n_take, replace=False))
            pick = bsub.iloc[idx].copy()
            pick["stratum_N"] = int(N_h)
            pick["stratum_n"] = int(n_take)
            pick["inclusion_weight"] = float(N_h) / float(n_take)
            chosen_parts.append(pick)
            st_name = f"mic{mic_val}_y{lab_val}_{b}"
            stratum_summary[st_name] = {
                "mic": mic_val,
                "label": lab_val,
                "band": b,
                "N_h": int(N_h),
                "n_h": int(n_take),
                "inclusion_weight": float(N_h) / float(n_take),
            }

    key_df = pd.concat(chosen_parts, ignore_index=True)
    # Randomly permute order for blind opaque IDs
    perm = rng.permutation(len(key_df))
    key_df = key_df.iloc[perm].reset_index(drop=True)
    key_df.insert(0, "audit_id", [f"clip_{i + 1:03d}" for i in range(len(key_df))])

    weight_sum = float(key_df["inclusion_weight"].sum())
    if abs(weight_sum - float(len(df))) > 1e-6:
        raise RuntimeError(f"Horvitz-Thompson weight sum mismatch: {weight_sum} vs population {len(df)}")

    design = {
        "seed": int(seed),
        "population_N": int(len(df)),
        "sample_n": int(len(key_df)),
        "weight_sum": weight_sum,
        "group_counts": {
            f"mic{m}_y{y}": int(((key_df["mic"].astype(str) == m) & (key_df["label"].astype(int) == y)).sum())
            for (m, y) in GROUP_QUOTAS
        },
        "distinct_dates_sampled": int(key_df["date"].astype(str).nunique()) if "date" in key_df.columns else 0,
        "strata": stratum_summary,
    }
    return key_df, design


def _encode_pcm16_wav(arr_16k: np.ndarray, sr: int = 16000) -> bytes:
    pcm = np.clip(np.round(np.asarray(arr_16k, dtype=np.float64) * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def build_kit(meta3k_path: Path, tar_dir: Path, ast_preds_path: Path, out_dir: Path, seed: int = 42) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta3k = e3k.load_postv1_meta(meta3k_path)
    ast_preds = pd.read_csv(ast_preds_path, dtype={"filename": str})
    key_df, design = sample_stratified_audit(meta3k, ast_preds, seed=seed)

    wanted = set(key_df["filename"].astype(str))
    sub_meta = meta3k[meta3k["filename"].astype(str).isin(wanted)].reset_index(drop=True)
    wav_bytes_map: dict[str, bytes] = {}
    for _, row, arr in e3k.iter_tar_wavs(tar_dir, sub_meta):
        wav_bytes_map[str(row["filename"])] = _encode_pcm16_wav(arr, sr=16000)

    missing = wanted - set(wav_bytes_map.keys())
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} sampled WAV(s): {sorted(missing)[:5]}")

    sha_list = []
    zip_path = out_dir / "audit_100_blinded.zip"
    blank_rows = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for _, row in key_df.iterrows():
            aid = str(row["audit_id"])
            wb = wav_bytes_map[str(row["filename"])]
            sha_list.append(hashlib.sha256(wb).hexdigest())
            zf.writestr(f"audio/{aid}.wav", wb)
            blank_rows.append({"audit_id": aid, "verdict": "", "confidence": "", "notes": ""})

        blank_df = pd.DataFrame(blank_rows)
        zf.writestr("audit_sheet_blank.csv", blank_df.to_csv(index=False))
        zf.writestr(
            "README_LISTENER.txt",
            "MetaAST Single-Author Blinded Listening Audit (100 clips)\n"
            "=========================================================\n"
            "1. Listen to audio/clip_001.wav .. audio/clip_100.wav in order using headphones.\n"
            "2. Fill audit_sheet_blank.csv (save as audit_sheet_completed.csv):\n"
            "   - verdict    : audible | absent | uncertain\n"
            "   - confidence : high | medium | low\n"
            "   - notes      : optional short note (e.g., distant jet, wind, car, bird)\n"
            "3. Do NOT inspect audit_key_SEALED.csv until all 100 clips are scored.\n",
        )

    key_df["sha256_wav"] = sha_list
    keep_cols = [
        c for c in (
            "audit_id", "filename", "label", "mic", "location", "date",
            "stratum", "stratum_N", "stratum_n", "inclusion_weight",
            "ast_mean_score", "ast_sd_score", "sha256_wav",
        )
        if c in key_df.columns
    ]
    key_df[keep_cols].to_csv(out_dir / "audit_key_SEALED.csv", index=False, float_format="%.17g")
    (out_dir / "audit_design_summary.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    return design


def analyze_audit_sheet(scored_csv: Path, key_csv: Path) -> dict:
    """Compute Horvitz-Thompson inclusion-weighted label-error estimates and analytical sensitivity bounds."""
    sc = pd.read_csv(scored_csv, dtype={"audit_id": str})
    ky = pd.read_csv(key_csv, dtype={"audit_id": str, "filename": str, "mic": str})
    m = ky.merge(sc[["audit_id", "verdict", "confidence"]], on="audit_id", how="inner")
    if len(m) != len(ky):
        raise ValueError(f"Audit sheet row count mismatch: expected {len(ky)}, got {len(m)}")
    verdicts = m["verdict"].astype(str).str.strip().str.lower()
    bad = set(verdicts.unique()) - {"audible", "absent", "uncertain"}
    if bad:
        raise ValueError(f"Invalid verdict values {bad}; expected audible / absent / uncertain")
    m["verdict_norm"] = verdicts

    out: dict = {"n_audited": int(len(m)), "by_group": {}}
    for (mic_val, lab_val) in GROUP_QUOTAS:
        g = m[(m["mic"].astype(str) == mic_val) & (m["label"].astype(int) == lab_val)]
        w = g["inclusion_weight"].to_numpy(dtype=np.float64)
        N_tot = float(w.sum())
        # Discrepancy = audible aircraft in labeled background (y=0), or absent aircraft in labeled aircraft (y=1)
        disc_strict = ((g["verdict_norm"] == "audible") if lab_val == 0 else (g["verdict_norm"] == "absent")).to_numpy(dtype=np.float64)
        unc = (g["verdict_norm"] == "uncertain").to_numpy(dtype=np.float64)
        disc_upper = np.clip(disc_strict + unc, 0.0, 1.0)

        p_hat_strict = float(np.sum(w * disc_strict) / N_tot)
        p_hat_upper = float(np.sum(w * disc_upper) / N_tot)
        # Stratified Horvitz-Thompson variance across strata h: sum_h N_h^2 * (1 - n_h/N_h) * s_h^2 / n_h
        var_num = 0.0
        for _, sh in g.groupby("stratum"):
            N_h = float(sh["stratum_N"].iloc[0])
            n_h = float(sh["stratum_n"].iloc[0])
            d_h = ((sh["verdict_norm"] == "audible") if lab_val == 0 else (sh["verdict_norm"] == "absent")).to_numpy(dtype=np.float64)
            s2 = float(np.var(d_h, ddof=1)) if n_h > 1 else 0.0
            fpc = max(0.0, 1.0 - n_h / max(1.0, N_h))
            var_num += (N_h ** 2) * fpc * (s2 / max(1.0, n_h))
        se_strict = float(np.sqrt(var_num) / N_tot)
        out["by_group"][f"mic{mic_val}_y{lab_val}"] = {
            "N_group": int(round(N_tot)),
            "n_sample": int(len(g)),
            "raw_discrepancy_count": int(disc_strict.sum()),
            "raw_uncertain_count": int(unc.sum()),
            "weighted_error_rate_strict": p_hat_strict,
            "weighted_error_se_strict": se_strict,
            "weighted_error_ci95_strict": [max(0.0, p_hat_strict - 1.96 * se_strict), min(1.0, p_hat_strict + 1.96 * se_strict)],
            "weighted_error_rate_upper_incl_uncertain": p_hat_upper,
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build the 100-clip blinded listening ZIP and sealed key")
    b.add_argument("--meta3k", required=True)
    b.add_argument("--tar_dir", required=True)
    b.add_argument("--ast_preds", default="")
    b.add_argument("--records_dir", default=str(ROOT / "records"))
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=42)

    a = sub.add_parser("analyze", help="Analyze completed blinded audit sheet against sealed key")
    a.add_argument("--scored_csv", required=True)
    a.add_argument("--key_csv", required=True)
    a.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "build":
        ast_p = Path(args.ast_preds) if args.ast_preds else registry.resolve_pinned_artifact(
            Path(args.records_dir),
            "2026-12-21_2355_eval3k_ast_s0",
            "eval3k_ast/ast_ckpt_3k_clip_preds.csv",
        )
        design = build_kit(Path(args.meta3k), Path(args.tar_dir), ast_p, Path(args.out), seed=args.seed)
        print(json.dumps(design, indent=2), flush=True)
        return 0

    res = analyze_audit_sheet(Path(args.scored_csv), Path(args.key_csv))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
