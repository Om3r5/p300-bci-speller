"""Post-hoc sentence-LLM correction on Study F cross-cohort test results.

What this script does
---------------------
Reads the pre-LLM per-fold rows from ``cb_studyf_test_results.csv``
(and any per-subject shard CSVs ``cb_studyf_test_F_*.shard.csv``),
runs each row's ``pred_text`` through the production sentence-LLM
corrector (``cb_llm_sentence.correct_sentence``, gpt-4o-mini by
default), and recomputes character-level accuracy and Wolpaw ITR
against the original ``true_text``. Writes the result to an
augmented CSV.

Why it exists
-------------
``cb_studyf_test.py`` and ``cb_studyf_test_parallel.py`` write only
the raw EEG decoder output and the corresponding pre-LLM accuracy.
The sentence-LLM-corrected text is computed internally by
``_stabilize_row_from_backend`` in ``cb_evaluate_offline.py`` but is
never propagated to the per-fold CSV. Applying the LLM post-hoc to the
saved predictions reconstructs the missing column without re-running
the heavy EEG fitting pass: the LLM is a few-hundred-millisecond API
call per row, so the full post-hoc pass takes seconds.

Note: the production pipeline runs a dictionary word-rescue and a
top-k combo-rescue *before* the sentence LLM. Those rescue paths need
the per-trial top-k posteriors, which are not stored in the per-fold
CSV, so this script reports the sentence-LLM-only correction (the
heavy-lifting LLM component).

How it fits in the pipeline
---------------------------
Standalone post-processor. Imports the production LLM corrector
``cb_llm_sentence.correct_sentence``, the character-accuracy aligner,
and the Wolpaw-ITR helper from ``cb_evaluate_offline``. Read-only on
the upstream CSVs — never modifies the source files.

Read sources (read-only)
------------------------
``cb_studyf_test_results.csv`` (canonical merged output)
``cb_studyf_test_F_*.shard.csv`` (per-subject shards, if present)

Outputs (written next to this script)
-------------------------------------
``cb_studyf_test_results_with_llm.csv``  per-fold rows augmented with
``pred_text_llm``, ``studyf_char_accuracy_llm``,
``studyf_itr_bits_per_min_llm`` and ``llm_error``.
``cb_studyf_test_summary_with_llm.csv``  per-subject and overall
aggregate rows with both pre-LLM and LLM-corrected metrics.

Usage
-----
Click Run on this file in PyCharm. Idempotent — re-runnable any time
more shard rows land.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
CANONICAL_RESULTS_CSV = THIS_DIR / "cb_studyf_test_results.csv"
SHARD_GLOB = "cb_studyf_test_F_*.shard.csv"
OUT_RESULTS_CSV = THIS_DIR / "cb_studyf_test_results_with_llm.csv"
OUT_SUMMARY_CSV = THIS_DIR / "cb_studyf_test_summary_with_llm.csv"

N_CLASSES: int = 36
SEC_PER_CHAR: float = 4.0

sys.path.insert(0, str(THIS_DIR))
# Match cb_studyf_test.py upgrade env flags so the LLM-call configuration
# is identical to the production pipeline used during the offline ablation.
os.environ.setdefault("CB_USE_DICT_WORD_FILTER", "1")
os.environ.setdefault("CB_USE_TOPK_COMBO_RESCUE", "1")

from cb_llm_sentence import correct_sentence as llm_correct_sentence  # noqa: E402
from cb_llm_sentence import get_last_error as llm_get_last_error  # noqa: E402
from cb_evaluate_offline import _char_accuracy_aligned, _wolpaw_itr_bits_per_min  # noqa: E402


# ---------------------------------------------------------------------------
# CSV collection (read-only on every source)
# ---------------------------------------------------------------------------
def _collect_rows() -> List[Dict[str, str]]:
    """Merges the canonical CSV and every shard CSV into one row list,
    deduplicated on (subject_id, session_name). Read-only on every source.
    """
    rows: List[Dict[str, str]] = []
    seen: set = set()

    def _add(row: Dict[str, str]) -> None:
        sn = (row.get("session_name") or "").strip()
        sid = (row.get("subject_id") or "").strip()
        if not sn or (sid, sn) in seen:
            return
        rows.append(row)
        seen.add((sid, sn))

    if CANONICAL_RESULTS_CSV.is_file():
        with CANONICAL_RESULTS_CSV.open("r", newline="") as fh:
            for row in csv.DictReader(fh):
                _add(row)
        print(
            f"[apply_llm] read {len(rows)} rows from {CANONICAL_RESULTS_CSV.name}"
        )
    else:
        print(
            f"[apply_llm] WARNING: {CANONICAL_RESULTS_CSV.name} not found "
            "(no F_03 results to process from canonical CSV)"
        )

    n_before = len(rows)
    for shard in sorted(THIS_DIR.glob(SHARD_GLOB)):
        added_here = 0
        with shard.open("r", newline="") as fh:
            for row in csv.DictReader(fh):
                before = len(rows)
                _add(row)
                if len(rows) > before:
                    added_here += 1
        print(f"[apply_llm] read {added_here} new rows from {shard.name}")
    print(
        f"[apply_llm] total unique rows = {len(rows)} "
        f"(canonical: {n_before}, shards: {len(rows) - n_before})"
    )
    return rows


# ---------------------------------------------------------------------------
# Apply sentence LLM to one row.
# ---------------------------------------------------------------------------
def _correct_row(row: Dict[str, str]) -> Dict[str, str]:
    """Returns the row augmented with pred_text_llm + LLM-corrected metrics."""
    pred = (row.get("pred_text") or "").strip()
    truth = (row.get("true_text") or "").strip()
    out = dict(row)

    if not pred:
        out["pred_text_llm"] = ""
        out["studyf_char_accuracy_llm"] = ""
        out["studyf_itr_bits_per_min_llm"] = ""
        out["llm_error"] = "empty pred_text"
        return out

    # Only call the sentence LLM if there's at least one alphabetic
    # character — matches the gate in _stabilize_row_from_backend.
    use_llm = any(ch.isalpha() for ch in pred)
    if use_llm:
        try:
            llm_text = str(llm_correct_sentence(pred))
        except Exception as exc:  # pragma: no cover — diagnostic
            llm_text = pred
            out["llm_error"] = f"exception: {exc}"
        else:
            err = str(llm_get_last_error() or "")
            out["llm_error"] = err if (err and llm_text == pred) else ""
    else:
        llm_text = pred
        out["llm_error"] = "non-alpha pred_text"

    acc = _char_accuracy_aligned(llm_text, truth) if truth else 0.0
    itr = _wolpaw_itr_bits_per_min(acc, N_CLASSES, SEC_PER_CHAR)
    out["pred_text_llm"] = llm_text
    out["studyf_char_accuracy_llm"] = f"{acc:.6f}"
    out["studyf_itr_bits_per_min_llm"] = f"{itr:.6f}"
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("  cb_studyf_apply_llm.py — post-hoc sentence-LLM pass on Study F rows")
    print("=" * 72)

    rows = _collect_rows()
    if not rows:
        raise SystemExit("[apply_llm] no rows to process")

    corrected: List[Dict[str, str]] = []
    print(f"\n[apply_llm] running sentence-LLM on {len(rows)} rows ...")
    for i, row in enumerate(rows, start=1):
        t_row = time.time()
        out = _correct_row(row)
        wall = time.time() - t_row
        pred = (row.get("pred_text") or "").strip()
        truth = (row.get("true_text") or "").strip()
        llm = out.get("pred_text_llm", "")
        try:
            pre_acc = float(row.get("studyf_char_accuracy", "nan"))
        except (TypeError, ValueError):
            pre_acc = float("nan")
        try:
            post_acc = float(out.get("studyf_char_accuracy_llm", "nan"))
        except (TypeError, ValueError):
            post_acc = float("nan")
        delta = post_acc - pre_acc if not (np.isnan(pre_acc) or np.isnan(post_acc)) else float("nan")
        print(
            f"  [{i:>2}/{len(rows)}]  {row.get('subject_id',''):<5} "
            f"{row.get('session_name',''):<34}  "
            f"pred={pred!r:<14}  llm={llm!r:<14}  truth={truth!r:<14}  "
            f"acc={pre_acc:.3f}→{post_acc:.3f}  Δ={delta:+.3f}  "
            f"wall={wall*1000:.0f}ms"
        )
        corrected.append(out)

    # ----- Write augmented per-fold CSV --------------------------------
    fieldnames = [
        "subject_id", "session_name",
        "true_text", "pred_text", "pred_text_llm",
        "studyf_char_accuracy", "studyf_char_accuracy_llm",
        "studyf_itr_bits_per_min", "studyf_itr_bits_per_min_llm",
        "llm_error",
    ]
    with OUT_RESULTS_CSV.open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        wtr.writeheader()
        for r in corrected:
            wtr.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"\n[apply_llm] wrote {OUT_RESULTS_CSV.name} ({len(corrected)} rows)")

    # ----- Per-subject + overall summary -------------------------------
    by_subj: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in corrected:
        by_subj[str(r.get("subject_id", ""))].append(r)

    summary_rows: List[Dict[str, object]] = []

    def _agg(label: str, rs: List[Dict[str, str]]) -> Dict[str, object]:
        pre = np.asarray(
            [float(r.get("studyf_char_accuracy", "nan")) for r in rs],
            dtype=float,
        )
        post = np.asarray(
            [float(r.get("studyf_char_accuracy_llm", "nan")) for r in rs],
            dtype=float,
        )
        pre = pre[~np.isnan(pre)]
        post = post[~np.isnan(post)]
        pre_mean = float(np.mean(pre)) if pre.size else float("nan")
        post_mean = float(np.mean(post)) if post.size else float("nan")
        pre_std = float(np.std(pre, ddof=1)) if pre.size > 1 else 0.0
        post_std = float(np.std(post, ddof=1)) if post.size > 1 else 0.0
        pre_itr = _wolpaw_itr_bits_per_min(pre_mean, N_CLASSES, SEC_PER_CHAR) if pre.size else 0.0
        post_itr = _wolpaw_itr_bits_per_min(post_mean, N_CLASSES, SEC_PER_CHAR) if post.size else 0.0
        return {
            "scope": label,
            "n_sessions": len(rs),
            "mean_char_accuracy_pre_llm": pre_mean,
            "std_char_accuracy_pre_llm": pre_std,
            "itr_bits_per_min_pre_llm": pre_itr,
            "mean_char_accuracy_llm": post_mean,
            "std_char_accuracy_llm": post_std,
            "itr_bits_per_min_llm": post_itr,
            "delta_mean_acc": post_mean - pre_mean if not (np.isnan(pre_mean) or np.isnan(post_mean)) else float("nan"),
        }

    summary_rows.append(_agg("ALL", corrected))
    for sid in sorted(by_subj.keys()):
        summary_rows.append(_agg(sid, by_subj[sid]))

    sum_fields = list(summary_rows[0].keys())
    with OUT_SUMMARY_CSV.open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=sum_fields)
        wtr.writeheader()
        for r in summary_rows:
            wtr.writerow(r)
    print(f"[apply_llm] wrote {OUT_SUMMARY_CSV.name}")

    # ----- Console pretty-print ---------------------------------------
    print()
    print("=" * 88)
    print("  STUDY F CROSS-COHORT RESULTS — pre-LLM vs sentence-LLM-corrected")
    print("=" * 88)
    print(
        f"  {'scope':<6}  {'n':>3}  "
        f"{'pre_acc':>10}  {'llm_acc':>10}  {'Δ_acc':>8}  "
        f"{'pre_itr':>10}  {'llm_itr':>10}"
    )
    print(f"  {'-'*6}  {'-'*3}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*10}")
    for r in summary_rows:
        print(
            f"  {r['scope']:<6}  {r['n_sessions']:>3}  "
            f"{r['mean_char_accuracy_pre_llm']:>10.4f}  "
            f"{r['mean_char_accuracy_llm']:>10.4f}  "
            f"{r['delta_mean_acc']:>+8.4f}  "
            f"{r['itr_bits_per_min_pre_llm']:>10.2f}  "
            f"{r['itr_bits_per_min_llm']:>10.2f}"
        )
    print()
    print(f"  Total wall time: {time.time() - t0:.1f} s")
    print("=" * 88)


if __name__ == "__main__":
    main()
