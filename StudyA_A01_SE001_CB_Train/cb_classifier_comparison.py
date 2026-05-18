"""Decoder family comparison: head-to-head P300 classifier evaluation.

What this script does
---------------------
Compares three alternative P300 classifiers head-to-head against the
production shrinkage-LDA decoder on a subject-stratified subset of the
held-out test set (one test session per subject). The shrinkage-LDA
row is reused from ``cb_heldout_test_results.csv`` (filtered to the
matching sessions), so this script only fits the three alternative
classifier families. The output is a single 4-row table comparing
mean character accuracy and Wolpaw ITR.

Why it exists
-------------
The shrinkage-LDA decoder is the production choice for the rest of the
pipeline. This harness validates that choice empirically by comparing
against the canonical alternatives from the P300 BCI classification
literature — Krusienski et al. (2006) compared SWLDA against an SVM,
Blankertz et al. (2011) compared shrinkage LDA against plain LDA and
L2 logistic regression — without re-running the full multi-day
held-out evaluation for every family.

Compute budget
--------------
The production held-out evaluator runs every test session against the
full model-spec grid. This harness runs only the three alternative
classifier families on a subject-stratified subset of test sessions
at a fixed xDAWN component count, which is a small fraction of the
production budget and finishes in hours rather than days.

Sub-sampling rule
-----------------
For each subject, pick the lexicographically-first ``Test*.edf``
session under the configured glob. Deterministic, one paired
observation per subject across all four classifier families.

Fixed-spec rule
---------------
``n_xdawn = 3`` for every family, no PCA/ICA projector, no inner-CV
sweep. Three sits in the middle of the production xDAWN component
range and is the most-frequently-selected count in the existing
ablation logs.

Classifier families
-------------------
``slda_auto``  Ledoit-Wolf shrinkage LDA (lsqr solver, shrinkage='auto').
               Production decoder — reused from the held-out CSV.
``lda_plain``  Plain LDA without shrinkage. Tests whether the shrinkage
               step is doing useful work.
``logreg_l2``  L2-regularised logistic regression (C=1.0, balanced).
               Standard log-linear baseline.
``svm_linear`` LinearSVC (C=1.0, balanced, dual='auto'). The Krusienski-
               style large-margin reference baseline.

How it fits in the pipeline
---------------------------
Standalone post-hoc evaluator. Reads ``cb_heldout_test_results.csv``
read-only, imports ``cb_decode_core`` for feature extraction and model
fitting, monkey-patches ``make_estimator`` at runtime to add a Linear
SVM branch, and writes its own pair of result CSVs without touching
any other artefacts.

Outputs (written next to this script)
-------------------------------------
``cb_classifier_comparison_results.csv`` one row per (family, session)
``cb_classifier_comparison_summary.csv`` one row per family

Usage
-----
Click Run on this file in PyCharm.
"""
from __future__ import annotations

import csv
import dataclasses
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TRAIN_DIR = THIS_DIR / "EDF"
TEST_DIR = THIS_DIR / "EDF test"
OUT_RESULTS_CSV = THIS_DIR / "cb_classifier_comparison_results.csv"
OUT_SUMMARY_CSV = THIS_DIR / "cb_classifier_comparison_summary.csv"

# Where to find the production sLDA result to reuse.
HELDOUT_RESULTS_CSV_CANDIDATES = [
    THIS_DIR / "cb_heldout_test_results.csv",
    THIS_DIR / "Final CSVs" / "cb_heldout_test_results.csv",
]

# ---------------------------------------------------------------------------
# RUN CONFIG — match cb_heldout_test.py for an apples-to-apples comparison
# ---------------------------------------------------------------------------
TARGET_CONFIG: str = "c0_minimal"
TRAIN_GLOB: str = "A_*_SE001_CB_Train*.edf"
TEST_GLOB: str = "A_*_SE001_CB_Test*.edf"
N_CLASSES: int = 32
SEC_PER_CHAR: float = 4.0
SEED: int = 42
# Fixed xDAWN component count for all alternative families. Chosen
# from the middle of the production sweep [1..6]; see module docstring.
FIXED_N_XDAWN: int = 3

# Match cb_heldout_test.py upgrade flags so the reused sLDA result and
# the new alternative-family results both run under identical post-EEG
# decoder upgrades.
os.environ.setdefault("CB_USE_DICT_WORD_FILTER", "1")
os.environ.setdefault("CB_USE_TOPK_COMBO_RESCUE", "1")

sys.path.insert(0, str(THIS_DIR))
import cb_config  # noqa: E402
import cb_decode_core as pp  # noqa: E402
import cb_evaluate_offline as ev  # noqa: E402
from cb_decode_core import ModelSpec  # noqa: E402

from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402


# ---------------------------------------------------------------------------
# Monkey-patch: extend make_estimator with a Linear-SVM branch.
# ---------------------------------------------------------------------------
_ORIG_MAKE_ESTIMATOR = pp.make_estimator


def _make_estimator_with_svm(spec: ModelSpec, seed: int) -> Pipeline:
    """Wraps cb_decode_core.make_estimator so estimator=='svm' works."""
    if spec.estimator == "svm":
        steps = [("scaler", StandardScaler())]
        if spec.projector == "pca":
            from sklearn.decomposition import PCA
            steps.append(
                ("pca", PCA(n_components=0.95, whiten=True, svd_solver="full"))
            )
        clf = LinearSVC(
            C=spec.c_value,
            class_weight="balanced",
            dual="auto",
            max_iter=5000,
            random_state=seed,
        )
        steps.append(("clf", clf))
        return Pipeline(steps=steps)
    return _ORIG_MAKE_ESTIMATOR(spec, seed)


pp.make_estimator = _make_estimator_with_svm


# ---------------------------------------------------------------------------
# Family definitions — three alternatives only; sLDA is reused from disk.
# ---------------------------------------------------------------------------
def _build_family_specs() -> Dict[str, ModelSpec]:
    """Returns the three alternative families, one fixed spec each."""
    return {
        "lda_plain": ModelSpec(
            name=f"xdawn{FIXED_N_XDAWN}_lda_plain",
            feature_kind="xdawn",
            n_xdawn=FIXED_N_XDAWN,
            projector="none",
            estimator="lda",
            shrinkage=0.0,
        ),
        "logreg_l2": ModelSpec(
            name=f"xdawn{FIXED_N_XDAWN}_logreg_l2",
            feature_kind="xdawn",
            n_xdawn=FIXED_N_XDAWN,
            projector="none",
            estimator="logreg",
            c_value=1.0,
        ),
        "svm_linear": ModelSpec(
            name=f"xdawn{FIXED_N_XDAWN}_svm_linear",
            feature_kind="xdawn",
            n_xdawn=FIXED_N_XDAWN,
            projector="none",
            estimator="svm",
            c_value=1.0,
        ),
    }


# ---------------------------------------------------------------------------
# Subject-stratified subsampling: one Test session per subject.
# ---------------------------------------------------------------------------
def _subject_stratified_test_set(
    test_files: Sequence[Path],
) -> List[Path]:
    """For each subject, returns the lexicographically-first test EDF.

    13 subjects × 1 session = 13 entries. Deterministic given the
    glob ordering on disk; a re-run will pick exactly the same files.
    """
    by_subject: Dict[str, List[Path]] = {}
    for fp in test_files:
        sid = ev._subject_id_from_session_name(fp.name)
        by_subject.setdefault(sid, []).append(fp)
    picks: List[Path] = []
    for sid in sorted(by_subject.keys()):
        ordered = sorted(by_subject[sid], key=lambda p: p.name)
        picks.append(ordered[0])
    return picks


# ---------------------------------------------------------------------------
# Helpers shared with cb_heldout_test.py
# ---------------------------------------------------------------------------
def _build_target_cfg(base_cfg) -> object:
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


def _itr_for_acc(p: float) -> float:
    return ev._wolpaw_itr_bits_per_min(p, N_CLASSES, SEC_PER_CHAR)


def _subject_id(name: str) -> str:
    return ev._subject_id_from_session_name(name)


def _load_reused_slda_rows(
    test_session_names: Sequence[str],
) -> List[Dict[str, object]]:
    """Loads the sLDA per-session held-out rows from disk and filters to
    the subject-stratified 13-session subset. Mirrors the column shape
    used by _run_family so the two paths can share the output CSV.
    """
    src: Path | None = None
    for cand in HELDOUT_RESULTS_CSV_CANDIDATES:
        if cand.is_file():
            src = cand
            break
    if src is None:
        raise SystemExit(
            "Could not find cb_heldout_test_results.csv in any of: "
            + ", ".join(str(p) for p in HELDOUT_RESULTS_CSV_CANDIDATES)
            + ". Re-run cb_heldout_test.py first to generate the sLDA reference."
        )
    print(f"[comparison] reusing sLDA reference rows from {src}")
    wanted = set(test_session_names)
    out: List[Dict[str, object]] = []
    with src.open("r", newline="") as fh:
        rdr = csv.DictReader(fh)
        for row in rdr:
            sn = str(row.get("session_name", ""))
            if sn not in wanted:
                continue
            try:
                acc = float(row.get("heldout_char_accuracy", "nan"))
            except (TypeError, ValueError):
                acc = float("nan")
            try:
                itr = float(row.get("heldout_itr_bits_per_min", "nan"))
            except (TypeError, ValueError):
                itr = float("nan")
            out.append({
                "family": "slda_auto",
                "session_name": sn,
                "subject_id": str(row.get("subject_id", _subject_id(sn))),
                "heldout_char_accuracy": acc,
                "heldout_itr_bits_per_min": itr,
                "true_text": str(row.get("true_text", "")),
                "pred_text": str(row.get("pred_text", "")),
            })
    if len(out) != len(wanted):
        missing = sorted(wanted - {r["session_name"] for r in out})
        raise SystemExit(
            f"sLDA reference is missing rows for {len(missing)} of "
            f"{len(wanted)} sub-sampled sessions: {missing[:5]}..."
        )
    return out


# ---------------------------------------------------------------------------
# Per-family held-out evaluation (single fixed spec, no inner CV sweep)
# ---------------------------------------------------------------------------
def _run_family(
    family_name: str,
    spec: ModelSpec,
    decode_cfgs,
    top_k: int,
    train_sessions: List["pp.SessionData"],
    test_map: Dict[str, "pp.SessionData"],
    test_session_names: List[str],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    n_total = len(test_session_names)
    print(
        f"\n[family {family_name}] spec={spec.name}, "
        f"{n_total} held-out sessions"
    )
    for i, test_name in enumerate(test_session_names, start=1):
        t_fold = time.time()
        sessions = list(train_sessions) + [test_map[test_name]]
        hold = len(train_sessions)
        try:
            row = pp.run_outer_fold(
                sessions=sessions,
                hold=hold,
                model_specs=[spec],
                decode_cfgs=list(decode_cfgs),
                top_k=top_k,
                seed=SEED,
                single_char_only=True,
                enable_ensemble=False,
                use_adv_calibration=False,
                mode_name=f"family_{family_name}",
            )
        except Exception as exc:  # pragma: no cover — diagnostic-only
            print(f"[family {family_name}] [{i}/{n_total}] FAIL {test_name}: {exc}")
            continue
        row = ev._stabilize_row_from_backend(row, top_k=top_k)
        row["family"] = family_name
        row["session_name"] = test_name
        row["subject_id"] = _subject_id(test_name)
        pred = str(row.get("pred_text", row.get("pred_text_pre_llm", "")))
        truth = str(row.get("true_text", ""))
        acc = ev._char_accuracy_aligned(pred, truth)
        itr = _itr_for_acc(acc)
        row["heldout_char_accuracy"] = acc
        row["heldout_itr_bits_per_min"] = itr
        rows.append(row)
        wall = time.time() - t_fold
        print(
            f"[family {family_name}] [{i}/{n_total}] {test_name}: "
            f"acc={acc:.4f} itr={itr:.2f} wall={wall:.1f}s"
        )
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    print(f"[comparison] target config = {TARGET_CONFIG}")
    print(f"[comparison] train dir = {TRAIN_DIR}")
    print(f"[comparison] test  dir = {TEST_DIR}")
    print(f"[comparison] fixed n_xdawn = {FIXED_N_XDAWN}")

    warnings.filterwarnings("ignore", message=".*Liblinear failed.*")
    warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")

    train_files = _discover(TRAIN_DIR, TRAIN_GLOB)
    test_files = _discover(TEST_DIR, TEST_GLOB)
    sub_test_files = _subject_stratified_test_set(test_files)
    print(
        f"[comparison] train EDFs = {len(train_files)}, "
        f"held-out EDFs available = {len(test_files)}, "
        f"sub-sampled (one per subject) = {len(sub_test_files)}"
    )
    for fp in sub_test_files:
        print(f"           subject {_subject_id(fp.name):<5}  {fp.name}")

    base_cfg = cb_config.CONFIG
    target_cfg = _build_target_cfg(base_cfg)
    use_latency_align = bool(target_cfg.upgrades.latency_alignment)
    use_artifact_reject = bool(target_cfg.upgrades.artifact_rejection)

    # Load the train pool once and the 13-session held-out subset.
    train_map = ev._load_session_map(
        train_files, target_cfg,
        latency_align=use_latency_align,
        artifact_reject=use_artifact_reject,
        tag="train_pool",
    )
    test_map = ev._load_session_map(
        sub_test_files, target_cfg,
        latency_align=use_latency_align,
        artifact_reject=use_artifact_reject,
        tag="held_out_test_subsample",
    )
    train_sessions = [train_map[fp.name] for fp in train_files if fp.name in train_map]
    test_session_names = [fp.name for fp in sub_test_files if fp.name in test_map]
    print(
        f"[comparison] loaded train sessions = "
        f"{len(train_sessions)} / {len(train_files)}"
    )
    print(
        f"[comparison] loaded test  sessions = "
        f"{len(test_session_names)} / {len(sub_test_files)}"
    )
    if len(train_sessions) < 2:
        raise SystemExit("Need >=2 train sessions to fit a model.")
    if not test_session_names:
        raise SystemExit("No test sessions loaded.")

    decode_cfgs = pp.build_decode_configs(
        include_advanced=bool(getattr(target_cfg.decoder, "include_advanced_decode", True)),
        include_ranker=bool(getattr(target_cfg.decoder, "include_ranker_decode", False)),
        include_experimental=False,
    )
    top_k = int(getattr(target_cfg.decoder, "top_k", 5))

    # ----- Reuse sLDA reference rows ----------------------------------
    slda_rows = _load_reused_slda_rows(test_session_names)
    print(f"[comparison] sLDA reference rows reused = {len(slda_rows)}")

    # ----- Run the three alternative families -------------------------
    families = _build_family_specs()
    print(
        f"[comparison] running {len(families)} alternative families × "
        f"{len(test_session_names)} sessions × 1 spec each"
    )

    all_rows: List[Dict[str, object]] = list(slda_rows)
    for fam_name, spec in families.items():
        family_rows = _run_family(
            family_name=fam_name,
            spec=spec,
            decode_cfgs=decode_cfgs,
            top_k=top_k,
            train_sessions=train_sessions,
            test_map=test_map,
            test_session_names=test_session_names,
        )
        all_rows.extend(family_rows)

    if len(all_rows) <= len(slda_rows):
        raise SystemExit("All alternative families failed.")

    # ----- Per-(family, session) CSV -----------------------------------
    fieldnames = [
        "family", "session_name", "subject_id",
        "heldout_char_accuracy", "heldout_itr_bits_per_min",
        "true_text", "pred_text",
    ]
    with OUT_RESULTS_CSV.open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        wtr.writeheader()
        for r in all_rows:
            wtr.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"\n[comparison] wrote {OUT_RESULTS_CSV.name} ({len(all_rows)} rows)")

    # ----- Per-family summary CSV --------------------------------------
    by_family: Dict[str, List[Dict[str, object]]] = {}
    for r in all_rows:
        by_family.setdefault(str(r["family"]), []).append(r)

    family_order = ["slda_auto", "lda_plain", "logreg_l2", "svm_linear"]
    summary_rows: List[Dict[str, object]] = []
    for fam_name in family_order:
        rs = by_family.get(fam_name, [])
        if not rs:
            continue
        accs = np.asarray(
            [float(r["heldout_char_accuracy"]) for r in rs], dtype=float,
        )
        mean_acc = float(np.mean(accs))
        std_acc = float(np.std(accs, ddof=1)) if accs.size > 1 else 0.0
        mean_itr = _itr_for_acc(mean_acc)
        by_subj: Dict[str, List[float]] = {}
        for r in rs:
            by_subj.setdefault(str(r["subject_id"]), []).append(
                float(r["heldout_char_accuracy"])
            )
        summary_rows.append({
            "family": fam_name,
            "n_train_sessions": len(train_sessions),
            "n_test_sessions": len(rs),
            "n_subjects": len(by_subj),
            "mean_char_accuracy": mean_acc,
            "std_char_accuracy_across_sessions": std_acc,
            "itr_bits_per_min": mean_itr,
            "sec_per_char": SEC_PER_CHAR,
            "n_classes": N_CLASSES,
            "source": "reused_heldout_csv" if fam_name == "slda_auto" else "fitted_here",
        })

    with OUT_SUMMARY_CSV.open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        wtr.writeheader()
        for r in summary_rows:
            wtr.writerow(r)
    print(f"[comparison] wrote {OUT_SUMMARY_CSV.name}")

    # ----- Console summary ---------------------------------------------
    print()
    print("=" * 78)
    print(f"  CLASSIFIER FAMILY COMPARISON — {TARGET_CONFIG}, "
          f"subject-stratified n=13 held-out")
    print("=" * 78)
    print(f"  Trained on: {len(train_sessions)} sessions (EDF/)")
    print(f"  Tested on:  {len(test_session_names)} sessions "
          f"(EDF test/, one per subject)")
    print()
    print(f"  {'family':<14}  {'mean_acc':>10}  {'std':>8}  "
          f"{'itr_bpm':>10}  {'source':>22}")
    print(f"  {'-'*14}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*22}")
    for r in summary_rows:
        print(
            f"  {r['family']:<14}  "
            f"{r['mean_char_accuracy']:>10.4f}  "
            f"{r['std_char_accuracy_across_sessions']:>8.4f}  "
            f"{r['itr_bits_per_min']:>10.2f}  "
            f"{r['source']:>22}"
        )
    print()
    print(f"  Wall time: {time.time() - t0:.1f} s")
    print("=" * 78)


if __name__ == "__main__":
    main()
