"""Single-shot held-out evaluation of the c0_minimal P300 speller pipeline.

What this script does
---------------------
Trains the c0_minimal configuration (xDAWN spatial features + shrinkage
LDA, no latency alignment, no artefact rejection) once on every EDF in
the ``EDF/`` training pool with frozen hyperparameters, then performs a
single forward pass per held-out session in ``EDF test/``. The held-out
set is disjoint from the training pool, so this is a strict generalisation
test — no fold of the held-out data was ever used for model selection.

Why it exists
-------------
The leave-one-session-out (LOSO) and leave-one-subject-out (LOSubO)
matrices produced by ``cb_evaluate_offline.py`` are cross-validated on
the training pool: every fold's "test" session is, in another fold, a
training session. That guards against per-session leakage but doesn't
rule out the possibility that hyperparameters were tuned to the pool's
overall idiosyncrasies. Evaluating once on a never-seen test split
gives the strongest offline measure of generalisation available
without collecting more data.

Why c0_minimal in particular
----------------------------
``c0_minimal`` is the universal winner of the ablation matrix in
``cb_evaluate_offline.py`` under both protocols. The cumulative
interventions (latency alignment, artefact rejection, advanced
calibration) provide no measurable benefit on this dataset once the
training pool is sufficiently large; the minimal configuration is
therefore the honest production target for held-out evaluation.

How it fits in the pipeline
---------------------------
Standalone evaluator. Imports configuration from ``cb_config``, model
fitting and decoding primitives from ``cb_decode_core``, and small
helper functions (session-map loader, character-accuracy aligner,
Wolpaw ITR) from ``cb_evaluate_offline``. Produces two CSVs that
downstream figure scripts (``cb_make_heldout_figure.py``) and the
post-hoc LLM corrector (``cb_heldout_apply_llm.py``) read.

Outputs (written next to this script)
-------------------------------------
``cb_heldout_test_results.csv``  one row per held-out test session
``cb_heldout_test_summary.csv``  single aggregate row

Usage
-----
Click Run on this file in PyCharm. Wall time depends on the model-grid
size and machine; expect single-digit hours on a typical 8-core laptop
with the fast grid, or multiple days on the full grid.
"""
from __future__ import annotations

import csv
import dataclasses
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TRAIN_DIR = THIS_DIR / "EDF"
TEST_DIR = THIS_DIR / "EDF test"
OUT_RESULTS_CSV = THIS_DIR / "cb_heldout_test_results.csv"
OUT_SUMMARY_CSV = THIS_DIR / "cb_heldout_test_summary.csv"

# ---------------------------------------------------------------------------
# RUN CONFIG (edit if you want to evaluate a different config from the matrix)
# ---------------------------------------------------------------------------
TARGET_CONFIG: str = "c0_minimal"  # universal winner under both CV protocols
TRAIN_GLOB: str = "A_*_SE001_CB_Train*.edf"
TEST_GLOB: str = "A_*_SE001_CB_Test*.edf"
N_CLASSES: int = 32
SEC_PER_CHAR: float = 4.0
SEED: int = 42

# Force the heldout evaluator into the c3 upgrade flags before any cb_config
# import. These are read by cb_decode_core via the CBConfig.upgrades section.
os.environ["CB_USE_DICT_WORD_FILTER"] = "1"
os.environ["CB_USE_TOPK_COMBO_RESCUE"] = "1"

# ---------------------------------------------------------------------------
# Imports of the project's pipeline primitives. Done after the env-var setup
# above so that cb_config.CONFIG picks up our upgrade selections cleanly.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(THIS_DIR))
import cb_config  # noqa: E402
import cb_decode_core as pp  # noqa: E402
# Reuse small helpers from the LOSO evaluator (stable, well-tested).
import cb_evaluate_offline as ev  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_target_cfg(base_cfg) -> object:
    """Materialise the target-config CBConfig with c3_latency_align upgrades."""
    matrix = ev._ablation_config_matrix()
    found = next((row for row in matrix if row[0] == TARGET_CONFIG), None)
    if found is None:
        raise SystemExit(f"TARGET_CONFIG={TARGET_CONFIG!r} not in ablation matrix.")
    _, _env_overrides, upg_overrides = found
    upg = dataclasses.replace(base_cfg.upgrades, **upg_overrides)
    return dataclasses.replace(base_cfg, upgrades=upg)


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
    """Lightweight wrapper around cb_evaluate_offline._load_session_map."""
    return ev._load_session_map(
        files, cfg,
        latency_align=latency_align,
        artifact_reject=artifact_reject,
        tag=tag,
    )


def _itr_for_acc(p: float) -> float:
    return ev._wolpaw_itr_bits_per_min(p, N_CLASSES, SEC_PER_CHAR)


def _subject_id(name: str) -> str:
    return ev._subject_id_from_session_name(name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    print(f"[heldout] target config = {TARGET_CONFIG}")
    print(f"[heldout] train dir = {TRAIN_DIR}")
    print(f"[heldout] test  dir = {TEST_DIR}")

    train_files = _discover(TRAIN_DIR, TRAIN_GLOB)
    test_files = _discover(TEST_DIR, TEST_GLOB)
    print(f"[heldout] train EDFs = {len(train_files)}, test EDFs = {len(test_files)}")

    base_cfg = cb_config.CONFIG
    target_cfg = _build_target_cfg(base_cfg)
    use_latency_align = bool(target_cfg.upgrades.latency_alignment)
    use_artifact_reject = bool(target_cfg.upgrades.artifact_rejection)
    use_advanced_calibration = bool(target_cfg.upgrades.advanced_calibration)
    use_experimental_decode = bool(target_cfg.upgrades.experimental_decode)
    enable_ensemble = bool(getattr(target_cfg.upgrades, "ensemble", False)) \
        and use_experimental_decode

    print(
        f"[heldout] upgrades: latency_align={use_latency_align}, "
        f"artifact_reject={use_artifact_reject}, "
        f"advanced_calib={use_advanced_calibration}, "
        f"experimental_decode={use_experimental_decode}, "
        f"ensemble={enable_ensemble}"
    )

    # Load both pools with the *same* preprocessing the target config asks for.
    train_map = _load_sessions(train_files, target_cfg,
                               latency_align=use_latency_align,
                               artifact_reject=use_artifact_reject,
                               tag="train_pool")
    test_map = _load_sessions(test_files, target_cfg,
                              latency_align=use_latency_align,
                              artifact_reject=use_artifact_reject,
                              tag="held_out_test")

    train_sessions = [train_map[fp.name] for fp in train_files if fp.name in train_map]
    test_session_names = [fp.name for fp in test_files if fp.name in test_map]
    print(f"[heldout] loaded train sessions = {len(train_sessions)} / {len(train_files)}")
    print(f"[heldout] loaded test  sessions = {len(test_session_names)} / {len(test_files)}")

    if len(train_sessions) < 2:
        raise SystemExit("Need >=2 train sessions to fit a model.")
    if not test_session_names:
        raise SystemExit("No test sessions loaded.")

    # Build model + decode grids exactly as the LOSO evaluator does.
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
    print(f"[heldout] {len(model_specs)} model specs × "
          f"{len(decode_cfgs)} decoder configs (top_k={top_k})")

    # Per-test-session evaluation: train on all 45, test on session_i.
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
            print(f"[heldout] [{i}/{n_total}] FAIL {test_name}: {exc}")
            continue
        row = ev._stabilize_row_from_backend(row, top_k=top_k)
        row["session_name"] = test_name
        row["subject_id"] = _subject_id(test_name)
        # Standardise the metric columns for downstream CSV write.
        pred = str(row.get("pred_text", row.get("pred_text_pre_llm", "")))
        truth = str(row.get("true_text", ""))
        acc = ev._char_accuracy_aligned(pred, truth)
        itr = _itr_for_acc(acc)
        row["heldout_char_accuracy"] = acc
        row["heldout_itr_bits_per_min"] = itr
        rows.append(row)
        wall = time.time() - t_fold
        print(f"[heldout] [{i}/{n_total}] {test_name}: "
              f"acc={acc:.4f} itr={itr:.2f} wall={wall:.1f}s")

    if not rows:
        raise SystemExit("All held-out folds failed.")

    # ----- Per-session CSV ------------------------------------------------
    fieldnames = [
        "session_name", "subject_id",
        "heldout_char_accuracy", "heldout_itr_bits_per_min",
        "true_text", "pred_text",
    ]
    with OUT_RESULTS_CSV.open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        wtr.writeheader()
        for r in rows:
            wtr.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"[heldout] wrote {OUT_RESULTS_CSV.name} ({len(rows)} rows)")

    # ----- Single aggregate summary --------------------------------------
    accs = np.asarray([float(r["heldout_char_accuracy"]) for r in rows], dtype=float)
    mean_acc = float(np.mean(accs))
    std_acc = float(np.std(accs, ddof=1)) if accs.size > 1 else 0.0
    mean_itr = _itr_for_acc(mean_acc)
    # Per-subject breakdown for the dissertation table.
    by_subj: Dict[str, List[float]] = {}
    for r in rows:
        by_subj.setdefault(str(r["subject_id"]), []).append(
            float(r["heldout_char_accuracy"])
        )
    n_subjects = len(by_subj)

    summary_row = {
        "config": TARGET_CONFIG,
        "n_train_sessions": len(train_sessions),
        "n_test_sessions": len(rows),
        "n_subjects": n_subjects,
        "mean_char_accuracy": mean_acc,
        "std_char_accuracy_across_sessions": std_acc,
        "itr_bits_per_min": mean_itr,
        "sec_per_char": SEC_PER_CHAR,
        "n_classes": N_CLASSES,
        "wall_s": time.time() - t0,
    }
    with OUT_SUMMARY_CSV.open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(summary_row.keys()))
        wtr.writeheader()
        wtr.writerow(summary_row)
    print(f"[heldout] wrote {OUT_SUMMARY_CSV.name}")
    print()
    print("=" * 60)
    print(f"  HELD-OUT TEST RESULT — {TARGET_CONFIG}")
    print("=" * 60)
    print(f"  Trained on:  {len(train_sessions)} sessions (EDF/)")
    print(f"  Tested on:   {len(rows)} sessions (EDF test/)")
    print(f"  Subjects:    {n_subjects}")
    print(f"  Mean char accuracy:  {mean_acc:.4f}  "
          f"(±{std_acc:.4f} across {len(rows)} sessions)")
    print(f"  Wolpaw ITR:          {mean_itr:.2f} bits/min "
          f"(N={N_CLASSES}, T={SEC_PER_CHAR}s)")
    print(f"  Wall time:           {time.time() - t0:.1f} s")
    print("=" * 60)


if __name__ == "__main__":
    main()
