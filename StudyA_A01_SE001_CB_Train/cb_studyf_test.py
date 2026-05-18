"""Cross-cohort generalisation test: Study A (healthy) → Study F (ALS).

What this script does
---------------------
Trains the c0_minimal SWLDA / xDAWN-LDA pipeline on every EDF in the
Study A training pool, restricted to the 16 EEG channels common to
both Study A and the Study F (ALS cohort) recordings, then performs a
single forward pass per Study F test session in ``EDF_Test_ALS/``. One
row per test session is written to ``cb_studyf_test_results.csv`` and
a single aggregate row to ``cb_studyf_test_summary.csv``. Wolpaw ITR
is computed at N = 36 to reflect Study F's 6 × 6 character grid.

Why it exists
-------------
Within-cohort cross-validation answers "does this pipeline generalise
across sessions of the same subjects." This script answers the
follow-up clinical question: does a model trained entirely on healthy
volunteers still produce useful character predictions when applied to
ALS subjects on the same paradigm? Either a positive or a negative
finding is informative — the positive case is evidence of cohort-
agnostic transfer; the negative case constrains the deployment claim.

How it fits in the pipeline
---------------------------
Standalone evaluator. The required artefact at
``cb_live_base_model_studyf.pkl`` (produced by
``cb_refit_for_studyf.py``) is a sanity check that the channel-set is
consistent across the train/test path; this script itself uses
``cb_decode_core``'s offline path which refits internally on each
fold. Imports common helpers (session loading, accuracy alignment,
Wolpaw ITR) from ``cb_evaluate_offline``.

Outputs (next to this script)
-----------------------------
``cb_studyf_test_results.csv``  one row per Study F test session
``cb_studyf_test_summary.csv``  single aggregate row

Usage
-----
Click Run on this file in PyCharm. Wall time depends on per-fold cost
on the machine; expect single-digit hours on the fast grid and longer
on the full model-spec grid.
"""
from __future__ import annotations

import csv
import dataclasses
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TRAIN_DIR = THIS_DIR / "EDF"
TEST_DIR = THIS_DIR / "EDF_Test_ALS"
OUT_RESULTS_CSV = THIS_DIR / "cb_studyf_test_results.csv"
OUT_SUMMARY_CSV = THIS_DIR / "cb_studyf_test_summary.csv"

# ---------------------------------------------------------------------------
# RUN CONFIG
# ---------------------------------------------------------------------------
TARGET_CONFIG: str = "c0_minimal"
TRAIN_GLOB: str = "A_*_SE001_CB_Train*.edf"
TEST_GLOB: str = "F_*_SE*_Static_Test*.edf"
# Study F has a 6×6 = 36-char alphabet (vs Study A's 32-char alphabet).
# ITR is computed at the appropriate N for each cohort.
N_CLASSES: int = 36
SEC_PER_CHAR: float = 4.0
SEED: int = 42

# 16-channel intersection of Study A's montage and Study F's recording set.
# Must match cb_refit_for_studyf.py exactly so train/test channel sets align.
STUDYF_CHANNELS: Tuple[str, ...] = (
    "EEG_F3", "EEG_Fz", "EEG_F4",
    "EEG_T7", "EEG_C3", "EEG_Cz", "EEG_C4", "EEG_T8",
    "EEG_CP3", "EEG_CP4",
    "EEG_P3", "EEG_Pz", "EEG_P4",
    "EEG_PO7", "EEG_PO8",
    "EEG_Oz",
)

os.environ["CB_USE_DICT_WORD_FILTER"] = "1"
os.environ["CB_USE_TOPK_COMBO_RESCUE"] = "1"

sys.path.insert(0, str(THIS_DIR))
import cb_config  # noqa: E402
import cb_decode_core as pp  # noqa: E402
import cb_evaluate_offline as ev  # noqa: E402


def _build_target_cfg(base_cfg) -> object:
    """Materialise c0_minimal CBConfig with the 16-channel restriction."""
    matrix = ev._ablation_config_matrix()
    found = next((row for row in matrix if row[0] == TARGET_CONFIG), None)
    if found is None:
        raise SystemExit(f"TARGET_CONFIG={TARGET_CONFIG!r} not in ablation matrix.")
    _, _env_overrides, upg_overrides = found
    upg = dataclasses.replace(base_cfg.upgrades, **upg_overrides)
    sig = dataclasses.replace(base_cfg.signal, eeg_channels=STUDYF_CHANNELS)
    return dataclasses.replace(base_cfg, upgrades=upg, signal=sig)


def _discover(folder: Path, pattern: str) -> List[Path]:
    if not folder.is_dir():
        raise SystemExit(f"Required directory not found: {folder}")
    paths = sorted(folder.glob(pattern))
    if not paths:
        raise SystemExit(
            f"No EDFs matching {pattern!r} in {folder}. "
            "Check the glob pattern at the top of this script."
        )
    return paths


def _load_sessions(files: List[Path], cfg, *, latency_align: bool,
                   artifact_reject: bool, tag: str) -> Dict[str, "pp.SessionData"]:
    return ev._load_session_map(
        files, cfg,
        latency_align=latency_align,
        artifact_reject=artifact_reject,
        tag=tag,
    )


def _itr_for_acc(p: float) -> float:
    return ev._wolpaw_itr_bits_per_min(p, N_CLASSES, SEC_PER_CHAR)


def _subject_id_studyf(name: str) -> str:
    """Extract subject ID from a Study F filename like F_03_SE001_Static_Test01.edf."""
    parts = name.split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return name


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print(f"  cb_studyf_test.py — cross-cohort generalisation: c0 (healthy) → ALS")
    print("=" * 72)
    print(f"  TARGET_CONFIG = {TARGET_CONFIG}")
    print(f"  Channel set   = {len(STUDYF_CHANNELS)} channels (Study A ∩ Study F)")
    print(f"  Train pool    = {TRAIN_DIR}")
    print(f"  Test pool     = {TEST_DIR}")
    print(f"  N (alphabet)  = {N_CLASSES} (Study F's 6×6 grid)")
    print("=" * 72)

    train_files = _discover(TRAIN_DIR, TRAIN_GLOB)
    test_files = _discover(TEST_DIR, TEST_GLOB)
    print(f"[studyf] train EDFs = {len(train_files)} (Study A healthy)")
    print(f"[studyf] test  EDFs = {len(test_files)} (Study F ALS)")

    base_cfg = cb_config.CONFIG
    target_cfg = _build_target_cfg(base_cfg)
    use_latency_align = bool(target_cfg.upgrades.latency_alignment)
    use_artifact_reject = bool(target_cfg.upgrades.artifact_rejection)
    use_advanced_calibration = bool(target_cfg.upgrades.advanced_calibration)
    use_experimental_decode = bool(target_cfg.upgrades.experimental_decode)
    enable_ensemble = bool(getattr(target_cfg.upgrades, "ensemble", False)) \
        and use_experimental_decode

    # Load both pools with the same preprocessing the target config asks for.
    train_map = _load_sessions(
        train_files, target_cfg,
        latency_align=use_latency_align,
        artifact_reject=use_artifact_reject,
        tag="study_a_train",
    )
    test_map = _load_sessions(
        test_files, target_cfg,
        latency_align=use_latency_align,
        artifact_reject=use_artifact_reject,
        tag="study_f_als_test",
    )

    train_sessions = [train_map[fp.name] for fp in train_files if fp.name in train_map]
    test_session_names = [fp.name for fp in test_files if fp.name in test_map]
    print(f"[studyf] loaded train = {len(train_sessions)} / {len(train_files)}")
    print(f"[studyf] loaded test  = {len(test_session_names)} / {len(test_files)}")

    if len(train_sessions) < 2:
        raise SystemExit("Need >=2 train sessions to fit a model.")
    if not test_session_names:
        raise SystemExit("No test sessions loaded.")

    # Fast grid keeps wall time reasonable. This matches §6's RUN_ABLATION_FAST=True.
    model_specs = pp.build_model_grid(fast=bool(target_cfg.cv.fast))
    max_models = int(getattr(target_cfg.cv, "max_models", 0))
    if max_models > 0:
        model_specs = model_specs[:max_models]
    decode_cfgs = pp.build_decode_configs(
        include_advanced=bool(getattr(target_cfg.decoder, "include_advanced_decode", True)),
        include_ranker=bool(getattr(target_cfg.decoder, "include_ranker_decode", False)),
        include_experimental=use_experimental_decode,
    )
    top_k = int(getattr(target_cfg.decoder, "top_k", 5))
    print(f"[studyf] {len(model_specs)} model specs × "
          f"{len(decode_cfgs)} decoder configs (top_k={top_k})")

    # Per-test-session evaluation: train on all 65 healthy, test on session_i.
    # Resume-safe: write CSV header now and append a row after each fold.
    fieldnames = [
        "session_name", "subject_id",
        "studyf_char_accuracy", "studyf_itr_bits_per_min",
        "true_text", "pred_text",
    ]
    OUT_RESULTS_CSV.unlink(missing_ok=True)
    with OUT_RESULTS_CSV.open("w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=fieldnames).writeheader()

    rows: List[Dict[str, object]] = []
    n_total = len(test_session_names)
    for i, test_name in enumerate(test_session_names, start=1):
        t_fold = time.time()
        sessions = list(train_sessions) + [test_map[test_name]]
        hold = len(train_sessions)
        try:
            row = pp.run_outer_fold(
                sessions=sessions,
                hold=hold,
                model_specs=model_specs,
                decode_cfgs=decode_cfgs,
                top_k=top_k,
                seed=SEED,
                single_char_only=True,
                enable_ensemble=enable_ensemble,
                use_adv_calibration=use_advanced_calibration,
                mode_name=TARGET_CONFIG,
            )
        except Exception as exc:
            print(f"[studyf] [{i}/{n_total}] FAIL {test_name}: {exc}")
            continue
        row = ev._stabilize_row_from_backend(row, top_k=top_k)
        row["session_name"] = test_name
        row["subject_id"] = _subject_id_studyf(test_name)
        pred = str(row.get("pred_text", row.get("pred_text_pre_llm", "")))
        truth = str(row.get("true_text", ""))
        acc = ev._char_accuracy_aligned(pred, truth)
        itr = _itr_for_acc(acc)
        row["studyf_char_accuracy"] = acc
        row["studyf_itr_bits_per_min"] = itr
        rows.append(row)
        # Append intermediate row to CSV for resume safety.
        with OUT_RESULTS_CSV.open("a", newline="") as fh:
            wtr = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            wtr.writerow({k: row.get(k, "") for k in fieldnames})
        wall = time.time() - t_fold
        print(f"[studyf] [{i}/{n_total}] {test_name}: "
              f"acc={acc:.4f} itr={itr:.2f} wall={wall:.1f}s")

    if not rows:
        raise SystemExit("All cross-cohort folds failed.")

    print(f"[studyf] wrote {OUT_RESULTS_CSV.name} ({len(rows)} rows)")

    # Aggregate summary.
    accs = np.asarray([float(r["studyf_char_accuracy"]) for r in rows], dtype=float)
    itrs = np.asarray([float(r["studyf_itr_bits_per_min"]) for r in rows], dtype=float)
    mean_acc = float(np.mean(accs))
    std_acc = float(np.std(accs, ddof=1)) if accs.size > 1 else 0.0
    mean_itr_grand = _itr_for_acc(mean_acc)
    mean_itr_per_session = float(np.mean(itrs))
    by_subj: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        by_subj[str(r["subject_id"])].append(float(r["studyf_char_accuracy"]))
    n_subjects = len(by_subj)

    summary_row = {
        "config": TARGET_CONFIG,
        "n_train_sessions": len(train_sessions),
        "n_test_sessions": len(rows),
        "n_subjects": n_subjects,
        "mean_char_accuracy": mean_acc,
        "std_char_accuracy_across_sessions": std_acc,
        "itr_bits_per_min_grand_mean": mean_itr_grand,
        "itr_bits_per_min_per_session_avg": mean_itr_per_session,
        "sec_per_char": SEC_PER_CHAR,
        "n_classes": N_CLASSES,
        "wall_s": time.time() - t0,
    }
    with OUT_SUMMARY_CSV.open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(summary_row.keys()))
        wtr.writeheader()
        wtr.writerow(summary_row)
    print(f"[studyf] wrote {OUT_SUMMARY_CSV.name}")
    print()
    print("=" * 72)
    print(f"  CROSS-COHORT RESULT — {TARGET_CONFIG} (healthy → ALS)")
    print("=" * 72)
    print(f"  Trained on:      {len(train_sessions)} Study A sessions (healthy)")
    print(f"  Tested on:       {len(rows)} Study F sessions (ALS)")
    print(f"  Subjects:        {n_subjects} ({', '.join(sorted(by_subj.keys()))})")
    print(f"  Mean accuracy:   {mean_acc:.4f}  (±{std_acc:.4f} across sessions)")
    print(f"  ITR (grand-mean): {mean_itr_grand:.2f} bits/min  (N={N_CLASSES}, T={SEC_PER_CHAR}s)")
    print(f"  ITR (per-sess):  {mean_itr_per_session:.2f} bits/min  (averaged across sessions)")
    print(f"  Wall time:       {time.time() - t0:.1f} s")
    print("=" * 72)


if __name__ == "__main__":
    main()
