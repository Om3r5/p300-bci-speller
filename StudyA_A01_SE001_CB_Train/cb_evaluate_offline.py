"""Offline cross-validated evaluation harness for the P300 speller.

What this module does
---------------------
Runs leave-one-out cross-validated evaluation of the P300 speller
pipeline on a folder of EDF recordings, using exactly the same model
fitting, character decoding, and language-model rescoring path as the
live runner. Supports two run modes:

* **Standard mode** — fits one configuration of the pipeline and
  reports pre-LLM, char-LLM, sentence-LLM, and word-row ITR for it.
* **Ablation mode** — sweeps a matrix of pipeline configurations
  (latency alignment, artefact rejection, advanced calibration,
  dictionary filter, top-K combo rescue, experimental decoder, etc.)
  under both leave-one-session-out and strict leave-one-subject-out
  cross-validation. Emits long-format CSVs that downstream figure
  scripts consume.

Why it exists
-------------
The trainer fits a single artefact for live use; this evaluator
quantifies how well the same pipeline generalises across sessions and
subjects, and how each cumulative intervention contributes (or fails
to contribute) to that generalisation. Because the evaluator imports
the exact same primitives from ``cb_decode_core`` that the live runner
uses at inference time, the reported metrics are directly comparable
across the offline and online paths.

How it fits in the pipeline
---------------------------
Imports ``cb_config`` for the global defaults, ``cb_decode_core`` for
all feature extraction and model fitting, and the LM helpers from
``cb_llm_char`` / ``cb_llm_sentence``. The CSV outputs feed into the
held-out evaluator (``cb_heldout_test``), the post-hoc LLM correctors,
the cross-cohort evaluator (``cb_studyf_test``), the dissertation
plot scripts, and the bootstrap-statistics pass.

PyCharm quick start
-------------------
1. Open this folder as the PyCharm project (or mark it as a Sources
   Root); the script self-bootstraps its directory onto ``sys.path``
   as a fallback so either layout works.
2. Edit the RUN CONFIG block below to choose between:
       ``RUN_MODE = "standard"``  single-config LOSO evaluation
       ``RUN_MODE = "ablation"``  multi-config ablation sweep
3. Click Run. No command-line arguments or environment variables
   required for the standard path. Power users can override any RUN
   CONFIG value via env vars (e.g. ``CB_ABLATION_MODE=1``); env vars
   always win over the constants defined below.

Outputs
-------
Standard mode:
    ``cb_itr_summary.csv``    pre-LLM / char-LLM / sentence-LLM ITR
                              row summary.

Ablation mode:
    ``cb_ablation_results.csv``       one row per (config, variant)
    ``cb_ablation_per_subject.csv``   one row per (config, variant,
                                      session) for variance analysis.

See the ABLATION section near the bottom of this file for the full
env-flag reference.
"""

from __future__ import annotations

import dataclasses
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np

# ---------------------------------------------------------------------------
# PyCharm click-run bootstrap: make sure this script's directory is on
# sys.path so sibling modules (cb_config, cb_decode_core, cb_llm_*) resolve
# regardless of which folder PyCharm treats as the project/working dir.
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

# Keep matplotlib/font cache writable in sandboxed environments.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")
os.environ.setdefault("MPLBACKEND", "Agg")

# ===========================================================================
# RUN CONFIG  --  edit these, press Run in PyCharm, done.
# Env vars override these values if you prefer CLI usage.
# ===========================================================================
# "standard"  -> single-config LOSO (evaluate_loso_offline)
# "ablation"  -> multi-config ablation sweep (run_ablation_sweep)
RUN_MODE: str = "ablation"

# Which folder to pull EDFs from. Your data layout is:
#     StudyA_A01_SE001_CB_Train/
#         EDF/         <- training files (CB_Train01..05 per subject)
#         EDF test/    <- held-out test files (CB_Test06..10 per subject)
# Accepted values:
#     "train"          -> cb_config.TRAIN_DATA_DIR  (EDF/)
#     "test"           -> cb_config.TEST_DATA_DIR   (EDF test/)
#     any other string -> treated as a folder path (absolute, or relative
#                          to this script's directory)
RUN_DATA_SPLIT: str = "train"

# Auto-pick an EDF pattern that matches the chosen split if you leave the
# ablation/standard patterns empty. Override with RUN_EDF_PATTERN below.
#   train -> "A_*_SE001_CB_Train*.edf"
#   test  -> "A_*_SE001_CB_Test*.edf"
RUN_EDF_PATTERN: str = ""  # empty -> auto from RUN_DATA_SPLIT

# Ablation mode only: restrict the EDF files included in the sweep.
# Leave empty to inherit RUN_EDF_PATTERN (or the auto default).
# Common patterns:
#   ""                          -> auto from RUN_DATA_SPLIT (all subjects)
#   "A_01_SE001_CB_Train*.edf"  -> just subject A_01's five training files
#   "A_*_SE001_CB_Train*.edf"   -> ALL subjects, training set (13 subjects,
#                                  45 sessions) — required for strict LOSO
#   "A_*_SE001_CB_Test*.edf"    -> ALL subjects, held-out test set
RUN_ABLATION_EDF_PATTERN: str = "A_*_SE001_CB_Train*.edf"

# Ablation mode only: comma-separated list of config names to run
# (e.g. "c0_minimal,c7_full_pipeline"). Empty = run all 8 configs.
# For the dissertation's final numbers leave this empty (all 8 configs);
# keep a subset like "c0_minimal,c2_dict_combo,c4_artifact_reject" while
# iterating to keep wall-clock low.
#
# >>> SANITY-CHECK MODE: two endpoint configs x two protocols = 4 CSVs,
# >>> ~10-20 min wall-clock. Once you've eyeballed the output, set this
# >>> back to "" for the full 8-config dissertation sweep.
RUN_ABLATION_ONLY: str = ""

# Ablation mode only: output CSV filename for the aggregate results.
# Leave empty to use the default "cb_ablation_results.csv". In "both"-protocol
# mode (RUN_CV_PROTOCOL = "both") the filename gets a ".session"/".subject"
# suffix inserted before the extension so the two runs do NOT overwrite
# each other. Set this when running a validation smoke test so the new CSV
# does NOT overwrite your previously committed baseline numbers.
RUN_ABLATION_CSV: str = ""

# Ablation mode only: use the fast CV grid (smaller model pool).
# Keep True for iteration speed; set False for final dissertation numbers.
RUN_ABLATION_FAST: bool = True

# Cross-validation protocol:
#   "session"  -> leave-one-session-out (45 folds). Matches historical
#                 behaviour; sessions from the same subject may appear in both
#                 train and test folds of different iterations (optimistic bias).
#   "subject"  -> strict leave-one-subject-out. For each held-out session, the
#                 training pool is restricted to sessions whose subject ID
#                 differs from the held-out session's subject (13 subjects ->
#                 still 45 fold rows, but zero same-subject leakage). Use this
#                 for the "does it generalise across people" number.
#   "both"     -> run the ablation TWICE, once per protocol, writing distinct
#                 CSVs (cb_ablation_results.session.csv /
#                 cb_ablation_results.subject.csv). Best for the final
#                 dissertation numbers: one click produces both tables.
RUN_CV_PROTOCOL: str = "both"
# ===========================================================================


def _resolve_run_data_dir(split_token: str) -> Path:
    """Map the RUN_DATA_SPLIT string to an absolute folder path."""
    token = str(split_token or "").strip()
    low = token.lower()
    if low in {"train", "training", "edf", "edf/"}:
        return _THIS_DIR / "EDF"
    if low in {"test", "held-out", "heldout", "edf test", "edf_test", "edftest"}:
        return _THIS_DIR / "EDF test"
    candidate = Path(token)
    if not candidate.is_absolute():
        candidate = _THIS_DIR / candidate
    return candidate


def _auto_pattern_for_split(split_token: str) -> str:
    """Pick a sensible all-subjects glob for the chosen split."""
    low = str(split_token or "").strip().lower()
    if low in {"test", "held-out", "heldout", "edf test", "edf_test", "edftest"}:
        return "A_*_SE001_CB_Test*.edf"
    return "A_*_SE001_CB_Train*.edf"


# Apply RUN CONFIG defaults to env vars (without clobbering anything the user
# already set in the PyCharm run configuration "Environment variables" field).
#
# Rules:
#   - "train" split (default) -> inherit cb_config defaults (subject A_01
#     five pinned training files, folder ./EDF/). Nothing written.
#   - "test" split            -> point at ./EDF test/ AND switch pattern
#     to CB_Test so discovery matches that folder's filenames.
#   - Custom split string     -> absolute/relative folder path; user is
#     responsible for also setting RUN_EDF_PATTERN if needed.
_split_lower = RUN_DATA_SPLIT.strip().lower()
if _split_lower not in {"train", "training", "edf", "edf/"}:
    _RUN_DATA_DIR = _resolve_run_data_dir(RUN_DATA_SPLIT)
    os.environ.setdefault("CB_DATA_DIR", str(_RUN_DATA_DIR))
    # When leaving the default split, the pinned CB_Train filenames are no
    # longer guaranteed to exist, so also set a pattern so discovery falls
    # back to glob-based file finding.
    os.environ.setdefault(
        "CB_EDF_PATTERN",
        RUN_EDF_PATTERN or _auto_pattern_for_split(RUN_DATA_SPLIT),
    )
elif RUN_EDF_PATTERN:
    # User overrode the pattern only (still training folder).
    os.environ.setdefault("CB_EDF_PATTERN", RUN_EDF_PATTERN)

if RUN_MODE.lower() == "ablation":
    os.environ.setdefault("CB_ABLATION_MODE", "1")

# Ablation pattern: explicit override wins; otherwise inherit the effective
# data pattern (env override or auto-from-split) or leave blank so the
# ablation runner uses its own default (A_*_SE001_CB_Train*.edf when the
# data folder is the training set).
if RUN_ABLATION_EDF_PATTERN:
    os.environ.setdefault("CB_ABLATION_EDF_PATTERN", RUN_ABLATION_EDF_PATTERN)
elif _split_lower not in {"train", "training", "edf", "edf/"}:
    os.environ.setdefault(
        "CB_ABLATION_EDF_PATTERN", _auto_pattern_for_split(RUN_DATA_SPLIT)
    )

_RUN_CV_PROTOCOL_LOW = str(RUN_CV_PROTOCOL or "").strip().lower()
# "both" is handled at __main__ (loop over the two protocols). For the single
# protocols we pin CB_CV_PROTOCOL here so run_ablation_sweep and the standard
# LOSO path both see the chosen value consistently.
if _RUN_CV_PROTOCOL_LOW and _RUN_CV_PROTOCOL_LOW != "both":
    os.environ.setdefault("CB_CV_PROTOCOL", _RUN_CV_PROTOCOL_LOW)

if RUN_ABLATION_ONLY:
    os.environ.setdefault("CB_ABLATION_ONLY", RUN_ABLATION_ONLY)
if RUN_ABLATION_CSV:
    os.environ.setdefault("CB_ABLATION_CSV", RUN_ABLATION_CSV)
os.environ.setdefault("CB_ABLATION_FAST", "1" if RUN_ABLATION_FAST else "0")

import cb_config
from cb_llm_sentence import correct_sentence as llm_correct_sentence
from cb_llm_sentence import get_last_error as llm_get_last_error
from cb_llm_sentence import choose_candidate_text as llm_choose_candidate_text
from cb_llm_char import choose_text_from_candidates as llm_char_choose_text
from cb_llm_char import get_last_error as llm_char_get_last_error

# Shared pipeline primitives. Previously lived in Python_Pipeline.py (first
# draft). The code moved verbatim into cb_decode_core.py so there is one
# canonical source for ERP feature builders, score calibration, LOSO
# orchestration, and the text-decoding helpers.
import cb_decode_core as pp
# Pickle-compat shim: artifacts saved before the rename reference the old
# module path `Python_Pipeline.*`. Alias the new module under the old names
# so pickle.load resolves legacy ScoreCalibration / ModelSpec / builder
# classes to their current home without retraining.
import sys as _sys
_sys.modules.setdefault("Python_Pipeline", pp)
_sys.modules.setdefault("bigP3BCI.StudyA_A01_SE001_CB_Train.Python_Pipeline", pp)

_WORD_SET: Optional[set[str]] = None
_DIGIT_CONFUSIONS: Dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "E": "5",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
    "A": "4",
}
_ALPHA_CONFUSIONS: Dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "3": "E",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
    "9": "G",
}


def _ranked_names(counter: Dict[str, int]) -> List[str]:
    """
    What: Helper `_ranked_names`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    return [name for name, _ in sorted(counter.items(), key=lambda it: (-int(it[1]), str(it[0])))]


def _shortlist_by_history(
    full_items: Sequence[object],
    name_counter: Dict[str, int],
    keep_n: int,
) -> List[object]:
    """
    What: Helper `_shortlist_by_history`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    if keep_n <= 0:
        return list(full_items)
    keep_n = max(1, min(int(keep_n), len(full_items)))
    by_name = {str(getattr(it, "name", "")): it for it in full_items}
    out: List[object] = []
    used: set[str] = set()
    for name in _ranked_names(name_counter):
        if name in by_name and name not in used:
            out.append(by_name[name])
            used.add(name)
            if len(out) >= keep_n:
                return out
    for it in full_items:
        nm = str(getattr(it, "name", ""))
        if nm in used:
            continue
        out.append(it)
        used.add(nm)
        if len(out) >= keep_n:
            break
    return out


def _load_word_set() -> set[str]:
    """
    What: Loader `_load_word_set`.
    Does: Reads external inputs and returns validated in-memory structures for downstream stages.
    Why: Early validation keeps bad data from propagating into training and decoding.
    """
    global _WORD_SET
    if _WORD_SET is not None:
        return _WORD_SET

    words: set[str] = set()
    custom = os.getenv("CB_WORDLIST_PATH", "").strip()
    paths: List[Path] = [Path(custom)] if custom else []
    paths.extend(
        [
            Path("/usr/share/dict/words"),
            Path("/usr/dict/words"),
            Path(__file__).resolve().parent / "english_words.txt",
        ]
    )

    for p in paths:
        try:
            if not p.exists() or not p.is_file():
                continue
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                w = line.strip().lower()
                if w.isalpha() and 2 <= len(w) <= 24:
                    words.add(w)
            if words:
                break
        except Exception:
            continue

    if not words:
        checked = ", ".join(str(p) for p in paths)
        raise RuntimeError(
            "Dictionary load failed: no valid dictionary found for lexical candidate generation. "
            f"Set CB_WORDLIST_PATH to a valid word-list file. Checked: {checked}"
        )
    _WORD_SET = words
    return words


def _extract_topk_rows_from_debug(row: Dict[str, object], token_len: int) -> List[List[str]]:
    """
    What: Extractor `_extract_topk_rows_from_debug`.
    Does: Pulls a focused subset of signals or metadata from broader inputs.
    Why: Separating extraction keeps feature/label alignment explicit and testable.
    """
    rows: List[List[str]] = []
    debug = row.get("char_refine_debug", [])
    if not isinstance(debug, list):
        return rows
    for step in debug:
        if not isinstance(step, dict):
            continue
        topk = step.get("topk", [])
        if isinstance(topk, list):
            rows.append([str(c) for c in topk if len(str(c)) == 1])
    return rows[:token_len] if token_len > 0 else rows


def _word_candidates_from_topk(
    raw_token: str,
    topk_rows: Sequence[Sequence[str]],
    max_branch: int = 5,
    max_out: int = 32,
) -> List[str]:
    """Build dictionary-only candidates using fuzzy alignment to per-position top-k.

    This is intentionally more permissive than strict per-position matching:
    it allows small position shifts and a small number of missing letters so
    real words like QUICKLY can still be proposed when one position is noisy.
    """
    token = str(raw_token).strip()
    if not token or not token.isalpha():
        return []
    n = len(token)
    if n <= 1 or len(topk_rows) < n:
        return []

    word_set = _load_word_set()
    rank_maps: List[Dict[str, int]] = []
    global_rank: Dict[str, int] = {}
    for pos in range(n):
        row = [str(c).upper() for c in topk_rows[pos] if len(str(c)) == 1 and str(c).isalpha()]
        if not row:
            row = [token[pos].upper()]
        row = row[: max(1, int(max_branch))]
        rmap: Dict[str, int] = {}
        for rank, ch in enumerate(row):
            if ch not in rmap:
                rmap[ch] = int(rank)
            prev = global_rank.get(ch)
            if prev is None or int(rank) < prev:
                global_rank[ch] = int(rank)
        rank_maps.append(rmap)

    start_letters = set(rank_maps[0].keys()) if rank_maps else set()
    start_letters.add(token[0].upper())
    len_min = max(2, n - 1)
    len_max = min(24, n + 1)

    # First-pass lexical pruning to keep scoring fast.
    candidates: List[str] = []
    token_chars = set(token.upper())
    for w in word_set:
        ww = w.strip().upper()
        if len(ww) < len_min or len(ww) > len_max:
            continue
        if ww[0] not in start_letters:
            continue
        overlap = len(token_chars.intersection(set(ww)))
        if overlap < max(2, n // 2):
            continue
        candidates.append(ww)

    if not candidates:
        return [token.upper()] if token.lower() in word_set else []

    def _align_score(word: str) -> float:
        """
        What: Helper `_align_score`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        m = len(word)
        neg = -1e9
        # DP over row index i and char index j, maximizing total score.
        dp = np.full((n + 1, m + 1), neg, dtype=float)
        dp[0, 0] = 0.0

        skip_row_pen = -0.55
        skip_char_pen = -0.75
        miss_pen = -1.15

        for i in range(n + 1):
            for j in range(m + 1):
                cur = float(dp[i, j])
                if cur <= -1e8:
                    continue

                if i < n:
                    nxt = cur + skip_row_pen
                    if nxt > dp[i + 1, j]:
                        dp[i + 1, j] = nxt
                if j < m:
                    nxt = cur + skip_char_pen
                    if nxt > dp[i, j + 1]:
                        dp[i, j + 1] = nxt
                if i < n and j < m:
                    ch = word[j]
                    rank = rank_maps[i].get(ch)
                    if rank is not None:
                        s = 2.40 - 0.45 * float(rank)
                    else:
                        g = global_rank.get(ch)
                        if g is not None:
                            s = 0.70 - 0.20 * float(g)
                        else:
                            s = miss_pen
                    nxt = cur + s
                    if nxt > dp[i + 1, j + 1]:
                        dp[i + 1, j + 1] = nxt

        norm = float(max(n, m))
        score = float(dp[n, m]) / norm
        if len(word) == n:
            score += 0.08
        if word[0] == token[0].upper():
            score += 0.12
        return score

    scored = [(w, _align_score(w)) for w in candidates]
    scored.sort(key=lambda it: it[1], reverse=True)

    min_score = 0.15
    out: List[str] = []
    seen = set()

    # Prefer the exact decoded token if it's already a valid word.
    if token.lower() in word_set:
        tok = token.upper()
        out.append(tok)
        seen.add(tok)

    for cand, sc in scored:
        if sc < min_score:
            break
        if cand in seen:
            continue
        out.append(cand)
        seen.add(cand)
        if len(out) >= int(max_out):
            break

    return out


def _token_mode(token: str, topk_rows: Sequence[Sequence[str]]) -> str:
    """
    What: Helper `_token_mode`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    t = str(token or "").strip()
    if not t:
        return "alnum"
    n = max(1, len(t))
    alpha = sum(1 for ch in t if ch.isalpha()) / float(n)
    digit = sum(1 for ch in t if ch.isdigit()) / float(n)
    sym = sum(1 for ch in t if not ch.isalnum()) / float(n)
    top1_digit = 0.0
    if topk_rows:
        c = 0
        for row in topk_rows[:n]:
            if row and str(row[0]).isdigit():
                c += 1
        top1_digit = c / float(n)
    if digit >= 0.45 or top1_digit >= 0.45:
        return "numeric"
    if alpha >= 0.75 and sym <= 0.20:
        return "alpha"
    return "alnum"


def _intelligibility_score(token: str) -> float:
    """
    What: Helper `_intelligibility_score`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    t = str(token or "")
    if not t:
        return -10.0
    n = max(1, len(t))
    alpha = sum(1 for ch in t if ch.isalpha()) / float(n)
    digit = sum(1 for ch in t if ch.isdigit()) / float(n)
    sym = sum(1 for ch in t if not ch.isalnum()) / float(n)
    score = (alpha + digit) - 1.45 * sym
    if t.isalpha() and len(t) >= 3:
        score += 0.15
    if t.isdigit() and len(t) >= 3:
        score += 0.25
    if all(not ch.isalnum() for ch in t):
        score -= 2.0
    return float(score)


def _mapped_chars_for_mode(ch: str, mode: str) -> List[str]:
    """
    What: Helper `_mapped_chars_for_mode`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    uc = str(ch).upper()
    out: List[str] = []
    if mode in {"numeric", "alnum"}:
        d = _DIGIT_CONFUSIONS.get(uc)
        if d:
            out.append(d)
    if mode in {"alpha", "alnum"}:
        a = _ALPHA_CONFUSIONS.get(uc)
        if a:
            out.append(a)
    return out


def _combo_candidates_from_topk(
    raw_token: str,
    topk_rows: Sequence[Sequence[str]],
    max_branch: int = 5,
    beam_width: int = 4096,
    max_out: int = 32,
) -> tuple[List[str], str]:
    """
    What: Helper `_combo_candidates_from_topk`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    token = str(raw_token).strip().upper()
    if not token:
        return [], "alnum"
    n = len(token)
    if n <= 0 or len(topk_rows) < n:
        return [], "alnum"

    mode = _token_mode(token, topk_rows)
    per_pos: List[List[tuple[str, float]]] = []
    keep_per_pos = max(3, int(max_branch) + 2)
    for pos in range(n):
        row = [str(c).upper() for c in topk_rows[pos] if len(str(c)) == 1]
        if not row:
            row = [token[pos]]
        row = row[: max(1, int(max_branch))]
        row_has_digit = any(ch.isdigit() for ch in row)
        row_has_alpha = any(ch.isalpha() for ch in row)
        rank_map: Dict[str, float] = {}
        for rank, ch in enumerate(row):
            if ch not in rank_map or float(rank) < rank_map[ch]:
                rank_map[ch] = float(rank)
            for mch in _mapped_chars_for_mode(ch, mode):
                if mode == "numeric":
                    map_pen = 1.25 if row_has_digit else 0.45
                elif mode == "alpha":
                    map_pen = 1.10 if row_has_alpha else 0.45
                else:
                    map_pen = 0.75
                mr = float(rank) + float(map_pen)
                if mch not in rank_map or mr < rank_map[mch]:
                    rank_map[mch] = mr
        sorted_opts = sorted(rank_map.items(), key=lambda kv: kv[1])[:keep_per_pos]
        per_pos.append([(ch, r) for ch, r in sorted_opts])

    beams: List[tuple[str, float]] = [("", 0.0)]
    beam_keep = max(int(beam_width), int(max_out) * 16)
    for pos, opts in enumerate(per_pos):
        nxt: List[tuple[str, float]] = []
        for pref, score in beams:
            for ch, rank in opts:
                s = float(score) + (1.90 - 0.55 * float(rank))
                if mode == "numeric":
                    if ch.isdigit():
                        s += 0.65
                    elif ch.isalpha():
                        s -= 0.20
                    else:
                        s -= 1.10
                elif mode == "alpha":
                    if ch.isalpha():
                        s += 0.45
                    elif ch.isdigit():
                        s -= 0.35
                    else:
                        s -= 1.10
                else:
                    if ch.isalnum():
                        s += 0.15
                    else:
                        s -= 0.90
                nxt.append((pref + ch, s))
        nxt.sort(key=lambda it: it[1], reverse=True)
        beams = nxt[:beam_keep]

    word_set = _load_word_set()
    scored: List[tuple[str, float]] = []
    for cand, sc in beams:
        alpha = sum(1 for ch in cand if ch.isalpha()) / float(n)
        digit = sum(1 for ch in cand if ch.isdigit()) / float(n)
        sym = sum(1 for ch in cand if not ch.isalnum()) / float(n)
        repeats = sum(1 for i in range(1, len(cand)) if cand[i] == cand[i - 1])
        score = float(sc) / float(max(1, n))
        score += 0.20 * (alpha + digit)
        score -= 0.85 * sym
        if mode == "alpha":
            if cand.lower() in word_set:
                score += 1.35
            else:
                score -= 0.25
        elif mode == "numeric":
            if cand.isdigit():
                score += 0.85
            elif digit >= 0.70:
                score += 0.20
            score -= 0.22 * float(repeats)
        else:
            if sym == 0.0:
                score += 0.20
        match = sum(1 for a, b in zip(cand, token) if a == b)
        score += 0.08 * float(match)
        scored.append((cand, score))

    scored.sort(key=lambda it: it[1], reverse=True)
    out: List[str] = []
    seen = set()
    for cand, _ in scored:
        if cand in seen:
            continue
        seen.add(cand)
        out.append(cand)
        if len(out) >= int(max_out):
            break
    return out, mode


def _sanitize_unintelligible(token: str, mode: str) -> str:
    """
    What: Sanitizer `_sanitize_unintelligible`.
    Does: Cleans malformed or out-of-range values before scoring/decoding.
    Why: Defensive sanitization prevents edge-case failures in batch and live use.
    """
    t = str(token or "")
    if not t:
        return t
    if mode == "numeric":
        dig = "".join(ch for ch in t if ch.isdigit())
        if dig:
            return dig
    alnum = "".join(ch for ch in t if ch.isalnum())
    return alnum if alnum else t


def _stabilize_row_from_backend(row: Dict[str, object], top_k: int) -> Dict[str, object]:
    """Normalize backend row so cb_* pipeline remains stable and reproducible.

    We keep raw EEG-decoded text as canonical pre-LLM output in the cb_ stack,
    then recompute sentence-level LLM metrics here.
    """
    out = dict(row)

    raw_pred = str(out.get("raw_pred_text", out.get("pred_text", "")))
    true_text = str(out.get("true_text", ""))
    acc1 = float(out.get("raw_acc_1best", out.get("acc_1best", 0.0)))
    sim = float(out.get("raw_text_similarity_pct", out.get("text_similarity_pct", 0.0)))
    topk_val = float(out.get(f"acc_top{top_k}", 0.0))

    out["pred_text"] = raw_pred
    out["acc_1best"] = acc1
    out["text_similarity_pct"] = sim
    out["pre_llm_strength"] = 0.50 * acc1 + 0.30 * topk_val + 0.20 * (sim / 100.0)

    topk_rows = _extract_topk_rows_from_debug(out, token_len=len(raw_pred))
    dict_word_candidates: List[str] = []
    local_word_pick = ""
    local_word_error = ""
    llm_word_pick = ""
    dict_pick_mode = os.getenv("CB_DICT_PICK_MODE", "eeg_top1").strip().lower()
    if os.getenv("CB_USE_DICT_WORD_FILTER", "1").strip().lower() not in {"0", "false", "no"}:
        dict_word_candidates = _word_candidates_from_topk(raw_pred, topk_rows)
        if dict_word_candidates:
            try:
                local_word_pick = str(llm_char_choose_text(dict_word_candidates, history=""))
            except Exception:
                local_word_pick = str(dict_word_candidates[0])
            if local_word_pick not in dict_word_candidates:
                local_word_pick = str(dict_word_candidates[0])
            local_word_error = str(llm_char_get_last_error() or "")

            # Default: deterministic EEG-ranked top-1 dictionary word.
            llm_word_pick = str(dict_word_candidates[0])
            if dict_pick_mode in {"chatgpt", "llm", "openai"}:
                try:
                    llm_word_pick = str(llm_choose_candidate_text(raw_pred, dict_word_candidates))
                except Exception:
                    llm_word_pick = str(dict_word_candidates[0])
                if llm_word_pick not in dict_word_candidates:
                    llm_word_pick = str(dict_word_candidates[0])

    combo_candidates: List[str] = []
    combo_pick = ""
    combo_pick_mode = os.getenv("CB_COMBO_PICK_MODE", "eeg_top1").strip().lower()
    combo_mode = _token_mode(raw_pred, topk_rows)
    combo_sanitized = False
    combo_reject_threshold = float(os.getenv("CB_COMBO_REJECT_THRESHOLD", "-0.05"))
    if os.getenv("CB_USE_TOPK_COMBO_RESCUE", "1").strip().lower() not in {"0", "false", "no"}:
        combo_candidates, combo_mode = _combo_candidates_from_topk(raw_pred, topk_rows)
        if combo_candidates:
            combo_pick = str(combo_candidates[0])
            if combo_mode == "numeric":
                for cand in combo_candidates:
                    cc = str(cand)
                    if cc.isdigit():
                        combo_pick = cc
                        break
                if combo_pick.startswith("0"):
                    for cand in combo_candidates:
                        cc = str(cand)
                        if cc.isdigit() and not cc.startswith("0"):
                            combo_pick = cc
                            break
            if combo_pick_mode in {"chatgpt", "llm", "openai"} and len(combo_candidates) > 1:
                try:
                    combo_pick = str(llm_choose_candidate_text(raw_pred, combo_candidates))
                except Exception:
                    combo_pick = str(combo_candidates[0])
                if combo_pick not in combo_candidates:
                    combo_pick = str(combo_candidates[0])

            if _intelligibility_score(combo_pick) < combo_reject_threshold:
                combo_pick = _sanitize_unintelligible(combo_pick, combo_mode)
                combo_sanitized = True

    # The combo rescue beam search penalises space characters heavily, so on
    # multi-word predictions it collapses "HELLO WORLD" into a single run-on
    # blob the sentence LM cannot recover from. Only accept combo_pick as the
    # sentence LM input when it preserves the raw prediction's word-boundary
    # structure — otherwise fall through to raw_pred so the sentence LM sees
    # the original spaces. See investigation notes next to _combo_candidates_from_topk.
    # Require the same number of word-boundary spaces in combo_pick as raw_pred;
    # a missing or extra boundary defeats the sentence LM just as badly as a
    # fully collapsed blob, so we demand exact structure preservation here.
    combo_preserves_structure = bool(combo_pick) and (
        str(raw_pred).count(" ") == str(combo_pick).count(" ")
    )
    if llm_word_pick:
        llm_input = llm_word_pick
    elif local_word_pick:
        llm_input = local_word_pick
    elif combo_pick and combo_preserves_structure:
        llm_input = combo_pick
    else:
        llm_input = raw_pred
    use_sentence_llm = any(ch.isalpha() for ch in str(llm_input))
    if use_sentence_llm:
        llm_text = llm_correct_sentence(llm_input)
    else:
        llm_text = str(llm_input)

    llm_error = ""
    if llm_text == llm_input:
        llm_error = str(llm_get_last_error() or "")
    llm_sim = pp.text_similarity_percent(llm_text, true_text)
    llm_acc = 1.0 if llm_text == true_text else 0.0

    out["llm_text"] = llm_text
    out["dict_word_candidates"] = dict_word_candidates
    out["local_word_pick"] = local_word_pick
    out["local_word_error"] = local_word_error
    out["llm_word_pick"] = llm_word_pick
    out["dict_pick_mode"] = dict_pick_mode
    out["combo_mode"] = combo_mode
    out["combo_pick_mode"] = combo_pick_mode
    out["combo_candidates"] = combo_candidates
    out["combo_pick"] = combo_pick
    out["combo_sanitized"] = bool(combo_sanitized)
    out["llm_error"] = llm_error
    out["llm_text_similarity_pct"] = float(llm_sim)
    out["llm_correction_accuracy"] = float(llm_acc)
    out["llm_free_text"] = llm_text
    return out


def _print_fold_row(row: Dict[str, object], top_k: int) -> None:
    """
    What: Helper `_print_fold_row`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    def _fmt_char(ch: object) -> str:
        """
        What: Helper `_fmt_char`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        s = str(ch)
        if s == " ":
            return "<SPACE>"
        if s == "\t":
            return "<TAB>"
        if s == "\n":
            return "<NEWLINE>"
        return s

    print(
        f"Hold-out {row['session']} | "
        f"1-best={float(row['acc_1best']):.3f} | Top-{top_k}={float(row[f'acc_top{top_k}']):.3f} | "
        f"Similarity={float(row['text_similarity_pct']):.2f}% | Pre-LLM={float(row['pre_llm_strength']):.3f} | "
        f"LLM-Acc={float(row.get('llm_correction_accuracy', 0.0)):.3f} | "
        f"LLM-Sim={float(row.get('llm_text_similarity_pct', row['text_similarity_pct'])):.2f}%"
    )
    print(
        f"  selected mode={row.get('mode', 'default')} | model={row['model']} | decode={row['decode']} | "
        f"inner(obj={float(row['inner_objective']):.3f}, 1={float(row['inner_mean1']):.3f}, "
        f"{top_k}={float(row[f'inner_meantop{top_k}']):.3f}, sim={float(row['inner_meansim_pct']):.2f}%)"
    )
    char_debug = row.get("char_refine_debug", [])
    pred_text = str(row.get("pred_text", ""))
    if isinstance(char_debug, list) and char_debug:
        print("  char-level decode (pred/top-k/local-llm-rank):")
        for step in char_debug:
            if not isinstance(step, dict):
                continue
            pos = int(step.get("pos", -1))
            pred_ch = pred_text[pos] if 0 <= pos < len(pred_text) else "?"
            base = _fmt_char(step.get("base", "?"))
            llm_pick = _fmt_char(step.get("llm_pick", "?"))
            final_pick = _fmt_char(step.get("final_pick", "?"))
            llm_same_as_eeg = bool(step.get("llm_same_as_eeg", False))
            topk = [_fmt_char(v) for v in step.get("topk", [])] if isinstance(step.get("topk", []), list) else []
            ranked = (
                [_fmt_char(v) for v in step.get("llm_ranked", [])]
                if isinstance(step.get("llm_ranked", []), list)
                else []
            )
            print(
                f"    [{pos + 1:02d}] pred={_fmt_char(pred_ch)} | base={base} | "
                f"topk={topk} | llm_rank={ranked} | same={llm_same_as_eeg} | "
                f"llm_pick={llm_pick} | final={final_pick}"
            )
    if str(row.get("char_llm_error", "")):
        print(f"  char llm error:  {row.get('char_llm_error', '')}")
    if isinstance(row.get("candidate_texts", []), list) and row.get("candidate_texts"):
        shown = [str(c) for c in row.get("candidate_texts", [])[:8]]
        print(f"  text candidates: {shown}")
        print(f"  local candidate: {row.get('local_llm_candidate_text', '')}")
        if str(row.get("local_llm_error", "")):
            print(f"  local llm error: {row.get('local_llm_error', '')}")
        print(f"  llm candidate:  {row.get('llm_candidate_text', row['pred_text'])}")
    if isinstance(row.get("dict_word_candidates", []), list) and row.get("dict_word_candidates"):
        shown = [str(c) for c in row.get("dict_word_candidates", [])[:8]]
        print(f"  dict candidates: {shown}")
        print(f"  dict pick mode:  {row.get('dict_pick_mode', 'eeg_top1')}")
        print(f"  local word pick: {row.get('local_word_pick', '')}")
        if str(row.get("local_word_error", "")):
            print(f"  local word err:  {row.get('local_word_error', '')}")
        print(f"  llm word pick:   {row.get('llm_word_pick', '')}")
    elif str(row.get("pred_text", "")).isalpha():
        print("  dict candidates: [] (no strong English-word match from top-k evidence)")
    if isinstance(row.get("combo_candidates", []), list) and row.get("combo_candidates"):
        shown = [str(c) for c in row.get("combo_candidates", [])[:8]]
        print(f"  combo mode:      {row.get('combo_mode', 'alnum')}")
        print(f"  combo pick mode: {row.get('combo_pick_mode', 'eeg_top1')}")
        print(f"  combo candidates:{shown}")
        print(f"  combo pick:      {row.get('combo_pick', '')}")
        if bool(row.get("combo_sanitized", False)):
            print("  combo sanitize:  applied (unintelligible chars reduced)")
    print(f"  predicted text: {row['pred_text']}")
    print(f"  true text:      {row['true_text']}")
    print(f"  llm text:       {row.get('llm_text', row['pred_text'])}")
    if str(row.get("llm_free_text", row.get("llm_text", ""))) != str(row.get("llm_text", "")):
        print(f"  llm free text:  {row.get('llm_free_text', row.get('llm_text', row['pred_text']))}")
    if str(row.get("llm_error", "")):
        print(f"  llm error:      {row.get('llm_error', '')}")


def _discover_edf_paths(cfg: Any) -> List[Path]:
    """Resolve EDF list from config (explicit list first, then pattern)."""
    data_dir = Path(cfg.data.data_dir).resolve()

    files: List[Path] = []
    if getattr(cfg.data, "edf_filenames", None):
        for name in cfg.data.edf_filenames:
            p = data_dir / str(name)
            if p.exists():
                files.append(p)

    if not files:
        pat = str(getattr(cfg.data, "edf_pattern", "*.edf"))
        files = pp.discover_edf_files(data_dir, pat)

    return files


def _load_session_map(
    files: Sequence[Path],
    cfg: Any,
    *,
    latency_align: bool,
    artifact_reject: bool,
    tag: str,
) -> Dict[str, pp.SessionData]:
    """
    What: Loader `_load_session_map`.
    Does: Reads external inputs and returns validated in-memory structures for downstream stages.
    Why: Early validation keeps bad data from propagating into training and decoding.
    """
    out: Dict[str, pp.SessionData] = {}
    use_eeg = tuple(getattr(cfg.signal, "eeg_channels", pp.DEFAULT_EEG))
    feat_win = np.asarray(getattr(cfg.signal, "feature_windows_s", pp.FEATURE_WINDOWS), dtype=float)

    for fpath in files:
        print(f"Loading [{tag}] {fpath.name} ...")
        try:
            sess = pp.extract_cb_one_file(
                fpath,
                use_eeg=use_eeg,
                feat_win=feat_win,
                apply_latency_align=latency_align,
                apply_artifact_reject=artifact_reject,
            )
            out[fpath.name] = sess
            print(
                f"  valid trials={sess.y.size}, chars={len(sess.char_vars)}, fs={sess.fs:.2f}, "
                f"lat_shift={sess.latency_shift_samp:+d} samp, art_removed={sess.removed_artifact_trials}"
            )
        except Exception as exc:
            warnings.warn(f"Skipping {fpath.name} [{tag}]: {exc}")

    return out


def _char_accuracy_aligned(pred: str, truth: str) -> float:
    """Position-wise char accuracy over min(len(pred), len(truth)).

    Kept deliberately simple: whichever string is shorter caps the count,
    so inserted/deleted chars at the tail are not scored. Matches what
    the pipeline's text-similarity displays as "mostly-correct but short".
    """
    pu = str(pred).upper()
    tu = str(truth).upper()
    m = min(len(pu), len(tu))
    if m <= 0:
        return 0.0
    hits = sum(1 for i in range(m) if pu[i] == tu[i])
    return float(hits) / float(m)


def _wolpaw_itr_bits_per_min(p: float, n_classes: int, sec_per_selection: float) -> float:
    """Wolpaw ITR in bits/minute.

    B(bits) = log2(N) + p*log2(p) + (1-p)*log2((1-p)/(N-1))  [clip p to [0,1]]
    ITR = B * (60 / T)
    Returns 0 when T<=0 or N<=1 or p is degenerate.
    """
    try:
        p = float(p)
        n = int(n_classes)
        t = float(sec_per_selection)
        if n <= 1 or t <= 0.0:
            return 0.0
        p = min(max(p, 0.0), 1.0)
        import math
        # Chance-level or perfect: closed-form edges.
        if p <= 0.0:
            # All wrong: B = log2(N) + log2(1/(N-1)) ~ degenerate but bounded.
            b = math.log2(n) + math.log2(1.0 / (n - 1))
        elif p >= 1.0:
            b = math.log2(n)
        else:
            b = (
                math.log2(n)
                + p * math.log2(p)
                + (1.0 - p) * math.log2((1.0 - p) / (n - 1))
            )
        b = max(b, 0.0)
        return float(b * (60.0 / t))
    except Exception:
        return 0.0


def _itr_for_rows(
    rows: Sequence[Dict[str, object]],
    *,
    pred_key: str,
    truth_key: str,
    n_classes: int,
    sec_per_selection: float,
) -> tuple[float, float]:
    """Return (mean_char_accuracy, mean_ITR_bits_per_min) across rows."""
    accs: List[float] = []
    for r in rows:
        pred = str(r.get(pred_key, r.get("pred_text", "")))
        truth = str(r.get(truth_key, r.get("true_text", "")))
        accs.append(_char_accuracy_aligned(pred, truth))
    if not accs:
        return 0.0, 0.0
    mean_acc = float(np.mean(accs))
    itrs = [
        _wolpaw_itr_bits_per_min(a, n_classes, sec_per_selection) for a in accs
    ]
    return mean_acc, float(np.mean(itrs))


# ---------------------------------------------------------------------------
# word_row variant: additive word-completion via the N-gram LM
# ---------------------------------------------------------------------------
# This variant does NOT re-score the EEG output. It simulates the "word row"
# user-interface intervention: given the true (ground-truth) text the user
# wants to type, for each word we check whether cb_word_predictor would have
# surfaced the full word in its top-N after the user typed a short prefix
# (min_prefix chars). When it would, the user picks the word from the
# bottom row of the matrix in ONE extra selection, replacing the remaining
# (len(word) - prefix_len) characters of that word.
#
# Character accuracy is inherited unchanged from pre_llm — the word-row pick
# happens IN PLACE OF characters, not in addition to them, so a correct pick
# produces a correct word. The only variable that changes in Wolpaw's ITR
# formula is the effective seconds-per-selection averaged over the full
# target sentence (fewer selections = higher bits/min).
#
# Two numbers are reported per fold:
#   * coverage_fraction  = saved_selections / total_selections_baseline
#   * effective_T        = sec_per_selection * (baseline - saved) / baseline
# ITR is then recomputed with the effective T and the unchanged pre_llm
# character accuracy.
#
# This is an optimistic upper bound: it assumes the prefix itself was typed
# correctly (prob = acc_pre ** prefix_len in reality, but we don't multiply
# by that factor here to keep the metric interpretable as "what the UI
# intervention could deliver given the current EEG char-rate"). The
# dissertation writeup makes this assumption explicit.
_WORD_PRED_MODULE = None  # lazily imported so missing module doesn't crash imports


def _get_word_predictor() -> Any:
    """Lazy import of cb_word_predictor. Returns None if unavailable."""
    global _WORD_PRED_MODULE
    if _WORD_PRED_MODULE is not None:
        return _WORD_PRED_MODULE
    try:
        import cb_word_predictor as _wp  # type: ignore
        _WORD_PRED_MODULE = _wp
        return _wp
    except Exception as exc:  # pragma: no cover
        print(f"[word_row] cb_word_predictor unavailable: {exc}")
        return None


def _word_row_simulate(
    true_text: str,
    *,
    top_n: int = 6,
    min_prefix: int = 2,
) -> Dict[str, float]:
    """Simulate the word-row UI on a single ground-truth sentence.

    Walks word by word through ``true_text``. For each word of length >=
    min_prefix + 2 (i.e. there is potential to save at least one selection),
    grows a prefix char-by-char starting from ``min_prefix`` and asks the
    word predictor for top-N completions given (typed_history + prefix). If
    the exact target word is returned, records a hit at that prefix length
    and moves on. If the LM never surfaces the target, the word is typed
    letter by letter as normal (no selections saved).

    Returns a dict with keys:
        baseline_selections : int   -- len(true_text) counting spaces
        word_row_selections : int   -- after word_row picks replace the tail
        saved_selections    : int   -- baseline - word_row (>= 0)
        coverage_fraction   : float -- saved / max(baseline, 1)
        word_hits           : int   -- number of words that triggered a pick
        total_words         : int   -- non-empty words in the sentence
    """
    wp = _get_word_predictor()
    truth = str(true_text).strip().upper()
    baseline = max(len(truth), 0)
    if wp is None or baseline == 0:
        return {
            "baseline_selections": float(baseline),
            "word_row_selections": float(baseline),
            "saved_selections": 0.0,
            "coverage_fraction": 0.0,
            "word_hits": 0.0,
            "total_words": 0.0,
        }

    # Split on single spaces, keep track of word boundaries.
    words = truth.split(" ")
    saved = 0
    hits = 0
    total_words = 0
    history = ""
    for wi, word in enumerate(words):
        if wi > 0:
            # space selection always counted in baseline; predictor uses the
            # trailing-space history as "expecting a new word".
            history += " "
        if not word:
            continue
        total_words += 1
        # Shortest word worth predicting: need prefix of >=min_prefix and
        # at least one saved selection (i.e. remaining tail > 1 char).
        if len(word) < min_prefix + 2:
            history += word
            continue
        hit_at: Optional[int] = None
        for k in range(min_prefix, len(word)):
            prefix = word[:k]
            try:
                cands = wp.predict_words(history + prefix, top_n=top_n)
            except Exception:
                cands = []
            cand_words = {str(getattr(c, "word", "")).upper() for c in cands}
            if word in cand_words:
                hit_at = k
                break
        if hit_at is not None:
            # Replace (len(word) - hit_at) remaining-char selections with
            # exactly 1 word-row selection.
            remaining_chars = len(word) - hit_at
            this_saved = remaining_chars - 1
            if this_saved > 0:
                saved += this_saved
                hits += 1
        history += word

    word_row_selections = max(baseline - saved, 1)
    coverage = float(saved) / float(baseline) if baseline > 0 else 0.0
    return {
        "baseline_selections": float(baseline),
        "word_row_selections": float(word_row_selections),
        "saved_selections": float(saved),
        "coverage_fraction": coverage,
        "word_hits": float(hits),
        "total_words": float(total_words),
    }


def _itr_word_row_for_rows(
    rows: Sequence[Dict[str, object]],
    *,
    n_classes: int,
    sec_per_selection: float,
    top_n: int = 6,
    min_prefix: int = 2,
) -> Tuple[float, float, float]:
    """Aggregate word_row ITR across folds.

    Returns (mean_char_accuracy, mean_itr_bits_per_min, mean_coverage).
    Character accuracy is inherited unchanged from ``pred_text`` (the pre_llm
    variant). ITR is recomputed per fold with an effective T scaled by
    (1 - coverage_fraction), matching the "fewer selections per sentence"
    interpretation of the word-row intervention.
    """
    if not rows:
        return 0.0, 0.0, 0.0
    accs: List[float] = []
    itrs: List[float] = []
    covs: List[float] = []
    for r in rows:
        pred = str(r.get("pred_text", ""))
        truth = str(r.get("true_text", ""))
        acc = _char_accuracy_aligned(pred, truth)
        sim = _word_row_simulate(truth, top_n=top_n, min_prefix=min_prefix)
        cov = float(sim["coverage_fraction"])
        eff_t = max(sec_per_selection * (1.0 - cov), 1e-6)
        itr = _wolpaw_itr_bits_per_min(acc, n_classes, eff_t)
        accs.append(acc)
        itrs.append(itr)
        covs.append(cov)
    return (
        float(np.mean(accs)),
        float(np.mean(itrs)),
        float(np.mean(covs)),
    )


def _itr_word_row_per_row(
    row: Dict[str, object],
    n_classes: int,
    sec_per_selection: float,
    *,
    top_n: int = 6,
    min_prefix: int = 2,
) -> Tuple[float, float, float]:
    """word_row (char_accuracy, ITR, coverage_fraction) for a single fold."""
    pred = str(row.get("pred_text", ""))
    truth = str(row.get("true_text", ""))
    acc = _char_accuracy_aligned(pred, truth)
    sim = _word_row_simulate(truth, top_n=top_n, min_prefix=min_prefix)
    cov = float(sim["coverage_fraction"])
    eff_t = max(sec_per_selection * (1.0 - cov), 1e-6)
    itr = _wolpaw_itr_bits_per_min(acc, n_classes, eff_t)
    return acc, itr, cov


def _print_summary(rows: Sequence[Dict[str, object]], top_k: int) -> None:
    """
    What: Helper `_print_summary`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    mean_1 = float(np.mean([float(r["acc_1best"]) for r in rows]))
    mean_k = float(np.mean([float(r[f"acc_top{top_k}"]) for r in rows]))
    mean_sim = float(np.mean([float(r["text_similarity_pct"]) for r in rows]))
    mean_strength = float(np.mean([float(r["pre_llm_strength"]) for r in rows]))
    mean_llm_acc = float(np.mean([float(r.get("llm_correction_accuracy", 0.0)) for r in rows]))
    mean_llm_sim = float(
        np.mean([float(r.get("llm_text_similarity_pct", r["text_similarity_pct"])) for r in rows])
    )

    # ITR reporting. Tuneable via env vars so dissertation sweeps can vary
    # the assumed timing model without code changes:
    #   CB_ITR_SEC_PER_CHAR    -> seconds per character selection (default 4.0)
    #   CB_ITR_N_CLASSES       -> alphabet size used for N in Wolpaw's formula
    #                             (default 32: A-Z + space + Bs + 4 punctuation;
    #                             set to 27 for A-Z + space only)
    itr_t = float(os.getenv("CB_ITR_SEC_PER_CHAR", "4.0"))
    itr_n = int(os.getenv("CB_ITR_N_CLASSES", "32"))
    acc_pre, itr_pre = _itr_for_rows(
        rows,
        pred_key="pred_text",
        truth_key="true_text",
        n_classes=itr_n,
        sec_per_selection=itr_t,
    )
    # char-LLM variant. Prefer llm_candidate_text (pre-sentence-LLM char pick)
    # if present; fall back to llm_text if not.
    acc_char, itr_char = _itr_for_rows(
        rows,
        pred_key="llm_candidate_text",
        truth_key="true_text",
        n_classes=itr_n,
        sec_per_selection=itr_t,
    )
    # sentence-LLM variant (final corrected text).
    acc_sent, itr_sent = _itr_for_rows(
        rows,
        pred_key="llm_text",
        truth_key="true_text",
        n_classes=itr_n,
        sec_per_selection=itr_t,
    )
    # word_row variant (additive N-gram word-completion: same char accuracy
    # as pre_llm, but sec_per_char effectively shorter due to word-row picks).
    acc_wr, itr_wr, cov_wr = _itr_word_row_for_rows(
        rows,
        n_classes=itr_n,
        sec_per_selection=itr_t,
    )

    print("\n=== SUMMARY ===")
    print(f"Mean 1-best accuracy   : {mean_1:.3f}")
    print(f"Mean Top-{top_k} accuracy : {mean_k:.3f}")
    print(f"Mean text similarity   : {mean_sim:.2f}%")
    print(f"Mean pre-LLM strength  : {mean_strength:.3f}")
    print(f"Mean LLM accuracy      : {mean_llm_acc:.3f}")
    print(f"Mean LLM similarity    : {mean_llm_sim:.2f}%")
    print(
        f"ITR (N={itr_n}, T={itr_t:.2f}s/char) bits/min: "
        f"pre-LLM={itr_pre:.2f} (acc={acc_pre:.3f}) | "
        f"char-LLM={itr_char:.2f} (acc={acc_char:.3f}) | "
        f"sentence-LLM={itr_sent:.2f} (acc={acc_sent:.3f}) | "
        f"word-row={itr_wr:.2f} (acc={acc_wr:.3f}, cov={cov_wr:.2f})"
    )
    # Best-effort CSV side output for dissertation reporting. Writes to
    # cb_itr_summary.csv next to this script so it always lands in the
    # StudyA_A01_SE001_CB_Train folder regardless of PyCharm's CWD.
    try:
        csv_path = Path(os.getenv("CB_ITR_CSV", str(_THIS_DIR / "cb_itr_summary.csv")))
        if not csv_path.is_absolute():
            csv_path = _THIS_DIR / csv_path
        header = "variant,mean_char_accuracy,itr_bits_per_min,n_classes,sec_per_char\n"
        rows_csv = [
            f"pre_llm,{acc_pre:.6f},{itr_pre:.6f},{itr_n},{itr_t:.6f}",
            f"char_llm,{acc_char:.6f},{itr_char:.6f},{itr_n},{itr_t:.6f}",
            f"sentence_llm,{acc_sent:.6f},{itr_sent:.6f},{itr_n},{itr_t:.6f}",
            f"word_row,{acc_wr:.6f},{itr_wr:.6f},{itr_n},{itr_t:.6f}",
        ]
        with csv_path.open("w", encoding="utf-8") as fh:
            fh.write(header)
            fh.write("\n".join(rows_csv) + "\n")
        print(f"[ITR] CSV written -> {csv_path}")
    except Exception as _exc:
        print(f"[ITR] CSV write skipped: {_exc}")

    print("\n=== FOLD RESULTS ===")
    for r in rows:
        print(
            f"{r['session']} | 1-best={float(r['acc_1best']):.3f} | "
            f"Top-{top_k}={float(r[f'acc_top{top_k}']):.3f} | "
            f"Sim={float(r['text_similarity_pct']):.2f}% | "
            f"Pre-LLM={float(r['pre_llm_strength']):.3f} | "
            f"LLM-Acc={float(r.get('llm_correction_accuracy', 0.0)):.3f} | "
            f"LLM-Sim={float(r.get('llm_text_similarity_pct', r['text_similarity_pct'])):.2f}% | "
            f"model={r['model']} | decode={r['decode']}"
        )
        print(f"  predicted text: {r['pred_text']}")
        print(f"  true text:      {r['true_text']}")
        print(f"  llm text:       {r.get('llm_text', r['pred_text'])}")
        if str(r.get("llm_error", "")):
            print(f"  llm error:      {r.get('llm_error', '')}")


# ---------------------------------------------------------------------------
# Strict leave-one-subject-out helpers
# ---------------------------------------------------------------------------
# The historical loop treats each EDF session file as one fold (45 folds
# from 45 sessions, drawn from 13 subjects with 3-5 sessions each). This
# leaks sibling sessions across train/test, which over-estimates accuracy
# versus a true cross-subject evaluation. CB_CV_PROTOCOL=subject forces a
# strict split: the training pool for session i is restricted to sessions
# whose subject ID differs from session i's subject. We still emit one
# fold row per session (so per-subject CSV format is unchanged), but the
# training set for that row now contains ZERO same-subject data.
_CV_PROTOCOL_SESSION = "session"
_CV_PROTOCOL_SUBJECT = "subject"


def _resolve_cv_protocol() -> str:
    """Read CB_CV_PROTOCOL env var, defaulting to the historical behaviour."""
    raw = os.getenv("CB_CV_PROTOCOL", _CV_PROTOCOL_SESSION).strip().lower()
    if raw in {"subject", "loso", "leave_one_subject_out", "strict"}:
        return _CV_PROTOCOL_SUBJECT
    return _CV_PROTOCOL_SESSION


def _subject_id_from_session_name(name: str) -> str:
    """Extract the subject ID (e.g. 'A_01') from a session filename.

    Format: <subject>_SE<NNN>_CB_Train<NN>.edf. We return the first two
    underscore-separated tokens (e.g. 'A_01'). Falls back to the whole name
    if the convention does not match so the caller never sees a None.
    """
    base = str(name)
    for suffix in (".edf", ".EDF"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    parts = base.split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return base


def _group_indices_by_subject(session_names: Sequence[str]) -> Dict[str, List[int]]:
    """Map subject_id -> sorted list of session indices within ``session_names``.

    Preserves the input ordering inside each group so per-subject CSV output
    is deterministic.
    """
    groups: Dict[str, List[int]] = {}
    for idx, name in enumerate(session_names):
        sid = _subject_id_from_session_name(name)
        groups.setdefault(sid, []).append(idx)
    return groups


def evaluate_loso_offline(
    cfg: Any = cb_config.CONFIG,
    on_fold_result: Optional[Callable[[Dict[str, object]], None]] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, object]]:
    """Run LOSO offline evaluation with metric parity to cb_decode_core."""
    def _emit_status(msg: str) -> None:
        """
        What: Helper `_emit_status`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        if on_status is not None:
            try:
                on_status(msg)
            except Exception:
                pass

    def _emit_fold(row: Dict[str, object]) -> None:
        """
        What: Helper `_emit_fold`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        if on_fold_result is not None:
            try:
                on_fold_result(row)
            except Exception:
                pass

    files = _discover_edf_paths(cfg)
    if not files:
        raise SystemExit(f"No EDF files found in: {Path(cfg.data.data_dir)}")

    print(f"Found {len(files)} EDF files")
    _emit_status(f"Found {len(files)} EDF files")

    use_latency_align = bool(getattr(cfg.upgrades, "latency_alignment", False))
    use_artifact_reject = bool(getattr(cfg.upgrades, "artifact_rejection", False))
    use_experimental_decode = bool(getattr(cfg.upgrades, "experimental_decode", False))
    use_advanced_calibration = bool(getattr(cfg.upgrades, "advanced_calibration", False))
    enable_ensemble = bool(getattr(cfg.upgrades, "ensemble", False)) and use_experimental_decode
    auto_fallback_cfg = bool(getattr(cfg.upgrades, "auto_fallback", False))

    upgrades_enabled = bool(
        use_experimental_decode or use_advanced_calibration or use_latency_align or use_artifact_reject
    )
    auto_fallback = auto_fallback_cfg and upgrades_enabled
    fallback_margin = float(getattr(cfg.upgrades, "fallback_margin", 0.02))

    print(
        "Upgrades active: "
        f"experimental_decode={use_experimental_decode}, "
        f"advanced_calibration={use_advanced_calibration}, "
        f"latency_align={use_latency_align}, "
        f"artifact_reject={use_artifact_reject}, "
        f"auto_fallback={auto_fallback}"
    )
    _emit_status(
        "Upgrades active: "
        f"experimental_decode={use_experimental_decode}, "
        f"advanced_calibration={use_advanced_calibration}, "
        f"latency_align={use_latency_align}, "
        f"artifact_reject={use_artifact_reject}, "
        f"auto_fallback={auto_fallback}"
    )

    top_k = int(getattr(cfg.decoder, "top_k", 5))
    decode_include_advanced = bool(getattr(cfg.decoder, "include_advanced_decode", True))
    decode_include_ranker = bool(getattr(cfg.decoder, "include_ranker_decode", False))
    seed = int(getattr(cfg.cv, "random_seed", 42))
    single_char_only = True

    fast = bool(getattr(cfg.cv, "fast", False))
    model_specs = pp.build_model_grid(fast=fast)
    max_models = int(getattr(cfg.cv, "max_models", 0))
    if max_models > 0:
        model_specs = model_specs[:max_models]
    adaptive_shortlist = bool(getattr(cfg.cv, "adaptive_shortlist", True))
    adaptive_start_fold = max(1, int(getattr(cfg.cv, "adaptive_start_fold", 1)))
    shortlist_models = max(1, int(getattr(cfg.cv, "shortlist_models", 10)))
    shortlist_decodes = max(1, int(getattr(cfg.cv, "shortlist_decodes", 10)))

    rows: List[Dict[str, object]]

    if auto_fallback:
        base_map = _load_session_map(
            files,
            cfg,
            latency_align=False,
            artifact_reject=False,
            tag="baseline",
        )
        up_map = _load_session_map(
            files,
            cfg,
            latency_align=use_latency_align,
            artifact_reject=use_artifact_reject,
            tag="upgraded",
        )

        common_files = [fp.name for fp in files if fp.name in base_map and fp.name in up_map]
        if len(common_files) < 2:
            raise SystemExit("Need at least 2 valid shared sessions for fallback LOSO.")

        sessions_base = [base_map[name] for name in common_files]
        sessions_up = [up_map[name] for name in common_files]

        total_base = int(sum(s.y.size for s in sessions_base))
        total_up = int(sum(s.y.size for s in sessions_up))
        print(f"\nTOTAL pooled trials (baseline) = {total_base}")
        print(f"TOTAL pooled trials (upgraded) = {total_up}")
        print(f"Detected {len(sessions_base[0].char_vars)} character channels")

        decode_cfgs_base = pp.build_decode_configs(
            include_advanced=decode_include_advanced,
            include_ranker=decode_include_ranker,
            include_experimental=False,
        )
        decode_cfgs_up = pp.build_decode_configs(
            include_advanced=decode_include_advanced,
            include_ranker=decode_include_ranker,
            include_experimental=use_experimental_decode,
        )

        print(
            f"Evaluating {len(model_specs)} model specs x "
            f"{len(decode_cfgs_base)} baseline decode configs and x "
            f"{len(decode_cfgs_up)} upgraded decode configs"
        )
        _emit_status(
            f"Evaluating {len(model_specs)} model specs x "
            f"{len(decode_cfgs_base)} baseline and x {len(decode_cfgs_up)} upgraded decoders"
        )

        rows = []
        margin = max(fallback_margin, 0.0)
        model_hits: Dict[str, int] = {}
        decode_hits_base: Dict[str, int] = {}
        decode_hits_up: Dict[str, int] = {}

        cv_protocol_ab = _resolve_cv_protocol()
        if cv_protocol_ab == _CV_PROTOCOL_SUBJECT:
            subject_groups_ab = _group_indices_by_subject(common_files)
            if len(subject_groups_ab) < 2:
                raise SystemExit(
                    f"CB_CV_PROTOCOL=subject needs >=2 distinct subjects; "
                    f"found {len(subject_groups_ab)}."
                )
            print(
                f"[CV/auto_fallback] protocol=subject: {len(subject_groups_ab)} "
                f"subjects, {len(common_files)} sessions."
            )

        for fold_idx in range(len(common_files)):
            cur_models = list(model_specs)
            cur_dec_base = list(decode_cfgs_base)
            cur_dec_up = list(decode_cfgs_up)
            if adaptive_shortlist and fold_idx >= adaptive_start_fold:
                cur_models = _shortlist_by_history(model_specs, model_hits, shortlist_models)
                cur_dec_base = _shortlist_by_history(decode_cfgs_base, decode_hits_base, shortlist_decodes)
                cur_dec_up = _shortlist_by_history(decode_cfgs_up, decode_hits_up, shortlist_decodes)
                print(
                    f"Adaptive shortlist [fold {fold_idx+1}/{len(common_files)}]: "
                    f"{len(cur_models)} models | {len(cur_dec_base)} baseline decoders | {len(cur_dec_up)} upgraded decoders"
                )
                _emit_status(
                    f"Adaptive shortlist fold {fold_idx+1}: {len(cur_models)} models / "
                    f"{len(cur_dec_base)} base decoders / {len(cur_dec_up)} upgraded decoders"
                )
            if cv_protocol_ab == _CV_PROTOCOL_SUBJECT:
                held_name_ab = common_files[fold_idx]
                held_subject_ab = _subject_id_from_session_name(held_name_ab)
                train_indices_ab = [
                    i for i in range(len(common_files))
                    if _subject_id_from_session_name(common_files[i]) != held_subject_ab
                ]
                if not train_indices_ab:
                    raise SystemExit(
                        f"CB_CV_PROTOCOL=subject: held-out subject {held_subject_ab} "
                        f"has no cross-subject training sessions in the auto_fallback path."
                    )
                fold_sessions_base = [sessions_base[i] for i in train_indices_ab] + [sessions_base[fold_idx]]
                fold_sessions_up = [sessions_up[i] for i in train_indices_ab] + [sessions_up[fold_idx]]
                hold_arg_ab = len(train_indices_ab)
            else:
                fold_sessions_base = sessions_base
                fold_sessions_up = sessions_up
                hold_arg_ab = fold_idx
            row_base = pp.run_outer_fold(
                sessions=fold_sessions_base,
                hold=hold_arg_ab,
                model_specs=cur_models,
                decode_cfgs=cur_dec_base,
                top_k=top_k,
                seed=seed,
                single_char_only=single_char_only,
                enable_ensemble=False,
                use_adv_calibration=False,
                mode_name="baseline",
            )
            row_up = pp.run_outer_fold(
                sessions=fold_sessions_up,
                hold=hold_arg_ab,
                model_specs=cur_models,
                decode_cfgs=cur_dec_up,
                top_k=top_k,
                seed=seed,
                single_char_only=single_char_only,
                enable_ensemble=enable_ensemble,
                use_adv_calibration=use_advanced_calibration,
                mode_name="upgraded",
            )

            chosen = pp.choose_outer_row(
                baseline_row=row_base,
                upgraded_row=row_up,
                top_k=top_k,
                margin=margin,
            )
            chosen = _stabilize_row_from_backend(chosen, top_k=top_k)
            chosen["cv_protocol"] = cv_protocol_ab
            chosen["subject_id"] = _subject_id_from_session_name(common_files[fold_idx])
            _print_fold_row(chosen, top_k=top_k)
            print(
                "  chooser(inner objective): "
                f"baseline={float(row_base['inner_objective']):.3f}, "
                f"upgraded={float(row_up['inner_objective']):.3f}, "
                f"margin={margin:.3f} -> {chosen['mode']}"
            )
            model_name = str(chosen.get("model", ""))
            decode_name = str(chosen.get("decode", ""))
            if model_name:
                model_hits[model_name] = int(model_hits.get(model_name, 0)) + 1
            if decode_name:
                if str(chosen.get("mode", "baseline")) == "upgraded":
                    decode_hits_up[decode_name] = int(decode_hits_up.get(decode_name, 0)) + 1
                else:
                    decode_hits_base[decode_name] = int(decode_hits_base.get(decode_name, 0)) + 1
            rows.append(chosen)
            _emit_fold(chosen)

    else:
        sess_map = _load_session_map(
            files,
            cfg,
            latency_align=use_latency_align,
            artifact_reject=use_artifact_reject,
            tag="single",
        )
        ordered_files = [fp.name for fp in files if fp.name in sess_map]
        sessions = [sess_map[name] for name in ordered_files]

        if len(sessions) < 2:
            raise SystemExit("Need at least 2 valid sessions for LOSO.")

        total_trials = int(sum(s.y.size for s in sessions))
        print(f"\nTOTAL pooled trials = {total_trials}")
        print(f"Detected {len(sessions[0].char_vars)} character channels")

        decode_cfgs = pp.build_decode_configs(
            include_advanced=decode_include_advanced,
            include_ranker=decode_include_ranker,
            include_experimental=use_experimental_decode,
        )
        print(f"Evaluating {len(model_specs)} model specs x {len(decode_cfgs)} decode configs")
        _emit_status(f"Evaluating {len(model_specs)} model specs x {len(decode_cfgs)} decode configs")
        rows = []
        mode_name = "upgraded" if use_experimental_decode else "baseline"
        model_hits: Dict[str, int] = {}
        decode_hits: Dict[str, int] = {}

        # Resolve CV protocol once for this run.
        cv_protocol = _resolve_cv_protocol()
        subject_groups = _group_indices_by_subject(ordered_files)
        n_subjects = len(subject_groups)
        if cv_protocol == _CV_PROTOCOL_SUBJECT:
            if n_subjects < 2:
                raise SystemExit(
                    f"CB_CV_PROTOCOL=subject needs >=2 distinct subjects; "
                    f"found {n_subjects}."
                )
            print(
                f"[CV] protocol=subject (strict leave-one-subject-out); "
                f"{n_subjects} subjects, {len(sessions)} sessions -> "
                f"{len(sessions)} fold rows, each trained on non-sibling sessions only."
            )
            _emit_status(
                f"CV protocol=subject: {n_subjects} subjects / {len(sessions)} sessions"
            )
        else:
            print(
                f"[CV] protocol=session (leave-one-session-out); "
                f"{n_subjects} subjects, {len(sessions)} sessions -> "
                f"{len(sessions)} fold rows (sibling sessions may appear in train pool)."
            )

        def _build_fold_inputs(fold_idx: int):
            """Compute (fold_sessions, hold_arg) for this fold under the
            resolved CV protocol."""
            if cv_protocol == _CV_PROTOCOL_SUBJECT:
                held_name = ordered_files[fold_idx]
                held_subject = _subject_id_from_session_name(held_name)
                train_indices = [
                    i for i in range(len(sessions))
                    if _subject_id_from_session_name(ordered_files[i]) != held_subject
                ]
                if not train_indices:
                    raise SystemExit(
                        f"CB_CV_PROTOCOL=subject: held-out subject {held_subject} "
                        f"has no cross-subject training sessions available."
                    )
                fold_sessions = [sessions[i] for i in train_indices] + [sessions[fold_idx]]
                hold_arg = len(train_indices)
            else:
                fold_sessions = sessions
                hold_arg = fold_idx
            return fold_sessions, hold_arg

        def _run_one_fold(fold_idx: int, cur_models, cur_decodes):
            """Run one LOSO fold and return the stabilised row dict."""
            fold_sessions, hold_arg = _build_fold_inputs(fold_idx)
            row = pp.run_outer_fold(
                sessions=fold_sessions,
                hold=hold_arg,
                model_specs=cur_models,
                decode_cfgs=cur_decodes,
                top_k=top_k,
                seed=seed,
                single_char_only=single_char_only,
                enable_ensemble=enable_ensemble,
                use_adv_calibration=use_advanced_calibration,
                mode_name=mode_name,
            )
            row = _stabilize_row_from_backend(row, top_k=top_k)
            row["cv_protocol"] = cv_protocol
            row["subject_id"] = _subject_id_from_session_name(ordered_files[fold_idx])
            return row

        for fold_idx in range(len(sessions)):
            cur_models = list(model_specs)
            cur_decodes = list(decode_cfgs)
            if adaptive_shortlist and fold_idx >= adaptive_start_fold:
                cur_models = _shortlist_by_history(model_specs, model_hits, shortlist_models)
                cur_decodes = _shortlist_by_history(decode_cfgs, decode_hits, shortlist_decodes)
                print(
                    f"Adaptive shortlist [fold {fold_idx+1}/{len(sessions)}]: "
                    f"{len(cur_models)} models | {len(cur_decodes)} decoders"
                )
                _emit_status(
                    f"Adaptive shortlist fold {fold_idx+1}: {len(cur_models)} models / "
                    f"{len(cur_decodes)} decoders"
                )
            row = _run_one_fold(fold_idx, cur_models, cur_decodes)
            _print_fold_row(row, top_k=top_k)
            model_name = str(row.get("model", ""))
            decode_name = str(row.get("decode", ""))
            if model_name:
                model_hits[model_name] = int(model_hits.get(model_name, 0)) + 1
            if decode_name:
                decode_hits[decode_name] = int(decode_hits.get(decode_name, 0)) + 1
            rows.append(row)
            _emit_fold(row)

    _print_summary(rows, top_k=top_k)
    _emit_status("Evaluation finished")
    return rows


# -----------------------------------------------------------------------------
# Ablation sweep runner
# -----------------------------------------------------------------------------
#
# Why: A dissertation-quality result needs a table of marginal effects, not
# a single "pipeline vs baseline" number. This runner sweeps a fixed matrix
# of decode/LLM/upgrade configurations through the existing LOSO evaluator
# and emits a CSV with per-config, per-variant (pre-LLM / char-LLM /
# sentence-LLM) accuracy and Wolpaw ITR, plus a per-subject breakdown.
#
# Activation:
#   CB_ABLATION_MODE=1 python cb_evaluate_offline.py
#
# Tunables (env flags):
#   CB_ABLATION_CSV            output path for the aggregate CSV
#                              (default: cb_ablation_results.csv)
#   CB_ABLATION_PER_SUBJECT_CSV per-subject breakdown CSV path
#                              (default: cb_ablation_per_subject.csv)
#   CB_ABLATION_EDF_PATTERN    EDF glob to sweep. Set "A_*_SE001_CB_Train*.edf"
#                              to run every subject. Defaults to cfg.data
#                              (i.e. whatever the single-subject config uses).
#   CB_ABLATION_MAX_FILES      Cap number of EDFs per run (0 = no cap).
#                              Use for smoke-testing; must be >= 2 so LOSO
#                              has at least two folds.
#   CB_ABLATION_MAX_CONFIGS    Cap number of configs in the matrix
#                              (0 = all 8 default configs).
#   CB_ABLATION_ONLY           Comma-separated config names to run exclusively
#                              (e.g. "c0_minimal,c7_full"). Empty = run all.
#   CB_ABLATION_SKIP           Comma-separated config names to skip.
#   CB_ABLATION_FAST           "1" (default) uses the fast model grid so an
#                              ablation sweep completes in reasonable wall
#                              time. "0" runs the full grid.
#   CB_ITR_SEC_PER_CHAR        Shared with the per-run ITR block. Used here
#                              to compute per-config ITR.
#   CB_ITR_N_CLASSES           Shared with the per-run ITR block.


def _ablation_config_matrix() -> List[Tuple[str, Dict[str, str], Dict[str, bool]]]:
    """Default ablation matrix.

    Each tuple = (config_name, env_overrides, upgrade_overrides).

    Configurations are cumulative: each row adds one capability to the
    previous, so the CSV reads left-to-right as a marginal-effect table.
    """
    return [
        (
            "c0_minimal",
            {"CB_USE_DICT_WORD_FILTER": "0", "CB_USE_TOPK_COMBO_RESCUE": "0"},
            {
                "artifact_rejection": False,
                "latency_alignment": False,
                "experimental_decode": False,
                "advanced_calibration": False,
                "auto_fallback": False,
                "ensemble": False,
            },
        ),
        (
            "c1_dict",
            {"CB_USE_DICT_WORD_FILTER": "1", "CB_USE_TOPK_COMBO_RESCUE": "0"},
            {
                "artifact_rejection": False,
                "latency_alignment": False,
                "experimental_decode": False,
                "advanced_calibration": False,
                "auto_fallback": False,
                "ensemble": False,
            },
        ),
        (
            "c2_dict_combo",
            {"CB_USE_DICT_WORD_FILTER": "1", "CB_USE_TOPK_COMBO_RESCUE": "1"},
            {
                "artifact_rejection": False,
                "latency_alignment": False,
                "experimental_decode": False,
                "advanced_calibration": False,
                "auto_fallback": False,
                "ensemble": False,
            },
        ),
        (
            "c3_latency_align",
            {"CB_USE_DICT_WORD_FILTER": "1", "CB_USE_TOPK_COMBO_RESCUE": "1"},
            {
                "artifact_rejection": False,
                "latency_alignment": True,
                "experimental_decode": False,
                "advanced_calibration": False,
                "auto_fallback": False,
                "ensemble": False,
            },
        ),
        (
            "c4_artifact_reject",
            {"CB_USE_DICT_WORD_FILTER": "1", "CB_USE_TOPK_COMBO_RESCUE": "1"},
            {
                "artifact_rejection": True,
                "latency_alignment": True,
                "experimental_decode": False,
                "advanced_calibration": False,
                "auto_fallback": False,
                "ensemble": False,
            },
        ),
        (
            "c5_advanced_calib",
            {"CB_USE_DICT_WORD_FILTER": "1", "CB_USE_TOPK_COMBO_RESCUE": "1"},
            {
                "artifact_rejection": True,
                "latency_alignment": True,
                "experimental_decode": False,
                "advanced_calibration": True,
                "auto_fallback": False,
                "ensemble": False,
            },
        ),
        (
            "c6_experimental_decode",
            {"CB_USE_DICT_WORD_FILTER": "1", "CB_USE_TOPK_COMBO_RESCUE": "1"},
            {
                "artifact_rejection": True,
                "latency_alignment": True,
                "experimental_decode": True,
                "advanced_calibration": True,
                "auto_fallback": True,
                "ensemble": False,
            },
        ),
        (
            "c7_full_pipeline",
            {"CB_USE_DICT_WORD_FILTER": "1", "CB_USE_TOPK_COMBO_RESCUE": "1"},
            {
                "artifact_rejection": True,
                "latency_alignment": True,
                "experimental_decode": True,
                "advanced_calibration": True,
                "auto_fallback": True,
                "ensemble": True,
            },
        ),
    ]


def _build_ablation_cfg(
    base_cfg: Any,
    upgrade_overrides: Dict[str, bool],
    edf_pattern: str,
    max_files: int,
    fast: bool,
) -> Any:
    """Materialize a per-config CBConfig by mutating frozen dataclasses via replace().

    - Applies upgrade flag overrides.
    - Optionally swaps edf_pattern and clears edf_filenames so discovery uses
      the pattern.
    - If max_files > 0, clamps discovery to the first N matching files by
      expanding the pattern up-front and writing them into edf_filenames.
    - Optionally forces cv.fast = True so the model grid stays small.
    """
    upg = dataclasses.replace(base_cfg.upgrades, **upgrade_overrides)
    data_cfg = base_cfg.data
    if edf_pattern:
        data_cfg = dataclasses.replace(
            data_cfg, edf_pattern=edf_pattern, edf_filenames=()
        )
    if max_files and max_files > 0:
        # Pre-expand pattern so we can slice deterministically.
        data_dir = Path(data_cfg.data_dir).resolve()
        pat = str(data_cfg.edf_pattern or "*.edf")
        try:
            all_matches = pp.discover_edf_files(data_dir, pat)
        except Exception:
            all_matches = sorted(data_dir.glob(pat))
        trimmed = tuple(p.name for p in all_matches[: int(max_files)])
        if len(trimmed) < 2:
            raise SystemExit(
                f"CB_ABLATION_MAX_FILES={max_files} left <2 files for pattern {pat!r} "
                f"in {data_dir}; LOSO needs >=2."
            )
        data_cfg = dataclasses.replace(data_cfg, edf_filenames=trimmed)
    cv_cfg = base_cfg.cv
    if fast:
        cv_cfg = dataclasses.replace(cv_cfg, fast=True)
    return dataclasses.replace(base_cfg, upgrades=upg, data=data_cfg, cv=cv_cfg)


def _itr_per_row(
    row: Dict[str, object],
    pred_key: str,
    n_classes: int,
    sec_per_selection: float,
) -> Tuple[float, float]:
    """Char accuracy + ITR for a single fold row."""
    pred = str(row.get(pred_key, row.get("pred_text", "")))
    truth = str(row.get("true_text", ""))
    acc = _char_accuracy_aligned(pred, truth)
    itr = _wolpaw_itr_bits_per_min(acc, n_classes, sec_per_selection)
    return acc, itr


def run_ablation_sweep() -> None:
    """Iterate the ablation matrix, running a full LOSO per config.

    Writes two CSVs:
      - aggregate (one row per config x variant) at CB_ABLATION_CSV
      - per-subject breakdown (one row per config x session x variant)
        at CB_ABLATION_PER_SUBJECT_CSV

    Both files are rewritten after every config so a mid-sweep crash still
    leaves usable partial results on disk.
    """
    base_cfg = cb_config.CONFIG

    csv_path = Path(
        os.getenv("CB_ABLATION_CSV", str(_THIS_DIR / "cb_ablation_results.csv"))
    )
    if not csv_path.is_absolute():
        csv_path = _THIS_DIR / csv_path
    per_subj_csv_path = Path(
        os.getenv(
            "CB_ABLATION_PER_SUBJECT_CSV",
            str(_THIS_DIR / "cb_ablation_per_subject.csv"),
        )
    )
    if not per_subj_csv_path.is_absolute():
        per_subj_csv_path = _THIS_DIR / per_subj_csv_path
    edf_pattern = os.getenv("CB_ABLATION_EDF_PATTERN", "").strip()
    max_files = int(os.getenv("CB_ABLATION_MAX_FILES", "0"))
    max_configs = int(os.getenv("CB_ABLATION_MAX_CONFIGS", "0"))
    only = {
        s.strip() for s in os.getenv("CB_ABLATION_ONLY", "").split(",") if s.strip()
    }
    skip = {
        s.strip() for s in os.getenv("CB_ABLATION_SKIP", "").split(",") if s.strip()
    }
    fast = os.getenv("CB_ABLATION_FAST", "1").strip().lower() in {"1", "true", "yes", "on"}

    itr_t = float(os.getenv("CB_ITR_SEC_PER_CHAR", "4.0"))
    itr_n = int(os.getenv("CB_ITR_N_CLASSES", "32"))

    matrix = _ablation_config_matrix()
    if max_configs > 0:
        matrix = matrix[:max_configs]
    if only:
        matrix = [row for row in matrix if row[0] in only]
    if skip:
        matrix = [row for row in matrix if row[0] not in skip]
    if not matrix:
        print("[ABL] No configurations selected after ONLY/SKIP filters; nothing to do.")
        return

    cv_protocol_abl = _resolve_cv_protocol()
    print(
        f"[ABL] Ablation sweep: {len(matrix)} configs | pattern={edf_pattern or '(default)'} "
        f"| max_files={max_files} | fast={fast} | ITR T={itr_t:.2f}s N={itr_n} "
        f"| cv_protocol={cv_protocol_abl}"
    )

    agg_header = (
        "config,variant,mean_char_accuracy,itr_bits_per_min,n_sessions,"
        "sec_per_char,n_classes,wall_s,ok,cv_protocol"
    )
    subj_header = (
        "config,variant,session,subject,char_accuracy,itr_bits_per_min,"
        "sec_per_char,n_classes,cv_protocol"
    )
    agg_rows: List[str] = [agg_header]
    subj_rows: List[str] = [subj_header]

    def _flush() -> None:
        """
        What: Helper `_flush`.
        Does: Writes partial ablation CSVs so a mid-sweep crash still leaves progress on disk.
        Why: Long ablation sweeps take hours; durable checkpoints prevent lost work.
        """
        try:
            with csv_path.open("w", encoding="utf-8") as fh:
                fh.write("\n".join(agg_rows) + "\n")
            with per_subj_csv_path.open("w", encoding="utf-8") as fh:
                fh.write("\n".join(subj_rows) + "\n")
        except Exception as exc:
            print(f"[ABL] WARN: CSV flush failed: {exc}")

    for (name, env_kv, upg_kv) in matrix:
        # Snapshot env before mutating so we can restore after the config runs.
        saved_env = {k: os.environ.get(k) for k in env_kv.keys()}
        for k, v in env_kv.items():
            os.environ[k] = str(v)
        try:
            try:
                run_cfg = _build_ablation_cfg(
                    base_cfg,
                    upgrade_overrides=upg_kv,
                    edf_pattern=edf_pattern,
                    max_files=max_files,
                    fast=fast,
                )
            except SystemExit as exc:
                print(f"[ABL] {name} SKIPPED: {exc}")
                agg_rows.append(
                    f"{name},pre_llm,0.000000,0.000000,0,{itr_t:.6f},{itr_n},0.00,skip,{cv_protocol_abl}"
                )
                agg_rows.append(
                    f"{name},char_llm,0.000000,0.000000,0,{itr_t:.6f},{itr_n},0.00,skip,{cv_protocol_abl}"
                )
                agg_rows.append(
                    f"{name},sentence_llm,0.000000,0.000000,0,{itr_t:.6f},{itr_n},0.00,skip,{cv_protocol_abl}"
                )
                agg_rows.append(
                    f"{name},word_row,0.000000,0.000000,0,{itr_t:.6f},{itr_n},0.00,skip,{cv_protocol_abl}"
                )
                _flush()
                continue

            print(f"\n### ABLATION CONFIG: {name} ###")
            env_preview = ", ".join(f"{k}={v}" for k, v in env_kv.items())
            upg_preview = ", ".join(f"{k}={v}" for k, v in upg_kv.items())
            print(f"[ABL] env: {env_preview}")
            print(f"[ABL] upgrades: {upg_preview}")

            t0 = time.time()
            try:
                rows = evaluate_loso_offline(run_cfg)
                wall = time.time() - t0
                # Aggregate across folds (equivalent to what _print_summary prints).
                acc_pre, itr_pre = _itr_for_rows(
                    rows,
                    pred_key="pred_text",
                    truth_key="true_text",
                    n_classes=itr_n,
                    sec_per_selection=itr_t,
                )
                acc_char, itr_char = _itr_for_rows(
                    rows,
                    pred_key="llm_candidate_text",
                    truth_key="true_text",
                    n_classes=itr_n,
                    sec_per_selection=itr_t,
                )
                acc_sent, itr_sent = _itr_for_rows(
                    rows,
                    pred_key="llm_text",
                    truth_key="true_text",
                    n_classes=itr_n,
                    sec_per_selection=itr_t,
                )
                # word_row: additive N-gram word-completion variant. Uses the
                # unchanged pre_llm char accuracy but scales sec_per_char by
                # the coverage fraction (fewer selections per sentence).
                acc_wr, itr_wr, cov_wr = _itr_word_row_for_rows(
                    rows,
                    n_classes=itr_n,
                    sec_per_selection=itr_t,
                )
                agg_rows.append(
                    f"{name},pre_llm,{acc_pre:.6f},{itr_pre:.6f},{len(rows)},"
                    f"{itr_t:.6f},{itr_n},{wall:.2f},ok,{cv_protocol_abl}"
                )
                agg_rows.append(
                    f"{name},char_llm,{acc_char:.6f},{itr_char:.6f},{len(rows)},"
                    f"{itr_t:.6f},{itr_n},{wall:.2f},ok,{cv_protocol_abl}"
                )
                agg_rows.append(
                    f"{name},sentence_llm,{acc_sent:.6f},{itr_sent:.6f},{len(rows)},"
                    f"{itr_t:.6f},{itr_n},{wall:.2f},ok,{cv_protocol_abl}"
                )
                agg_rows.append(
                    f"{name},word_row,{acc_wr:.6f},{itr_wr:.6f},{len(rows)},"
                    f"{itr_t:.6f},{itr_n},{wall:.2f},ok,{cv_protocol_abl}"
                )
                # Per-subject breakdown for variance analysis.
                for r in rows:
                    session_name = str(r.get("session", ""))
                    # Subject = first two tokens of the filename, e.g. "A_01".
                    parts = session_name.replace(".edf", "").split("_")
                    subject_id = "_".join(parts[:2]) if len(parts) >= 2 else session_name
                    # Per-row cv_protocol (tagged inside evaluate_loso_offline)
                    # falls back to the sweep-level protocol if not present.
                    row_cv_protocol = str(r.get("cv_protocol", cv_protocol_abl))
                    for (variant_name, pred_key) in (
                        ("pre_llm", "pred_text"),
                        ("char_llm", "llm_candidate_text"),
                        ("sentence_llm", "llm_text"),
                    ):
                        acc_r, itr_r = _itr_per_row(
                            r, pred_key, itr_n, itr_t
                        )
                        subj_rows.append(
                            f"{name},{variant_name},{session_name},{subject_id},"
                            f"{acc_r:.6f},{itr_r:.6f},{itr_t:.6f},{itr_n},{row_cv_protocol}"
                        )
                    # word_row per-subject row.
                    acc_r, itr_r, _cov_r = _itr_word_row_per_row(
                        r, itr_n, itr_t
                    )
                    subj_rows.append(
                        f"{name},word_row,{session_name},{subject_id},"
                        f"{acc_r:.6f},{itr_r:.6f},{itr_t:.6f},{itr_n},{row_cv_protocol}"
                    )
                print(
                    f"[ABL] {name}: pre={acc_pre:.3f}/{itr_pre:.2f} "
                    f"char={acc_char:.3f}/{itr_char:.2f} "
                    f"sent={acc_sent:.3f}/{itr_sent:.2f} "
                    f"word_row={acc_wr:.3f}/{itr_wr:.2f} (cov={cov_wr:.2f})"
                    f"  ({wall:.1f}s, {len(rows)} folds)"
                )
            except Exception as exc:
                wall = time.time() - t0
                print(f"[ABL] {name} FAILED after {wall:.1f}s: {exc}")
                agg_rows.append(
                    f"{name},pre_llm,0.000000,0.000000,0,{itr_t:.6f},{itr_n},"
                    f"{wall:.2f},error,{cv_protocol_abl}"
                )
                agg_rows.append(
                    f"{name},char_llm,0.000000,0.000000,0,{itr_t:.6f},{itr_n},"
                    f"{wall:.2f},error,{cv_protocol_abl}"
                )
                agg_rows.append(
                    f"{name},sentence_llm,0.000000,0.000000,0,{itr_t:.6f},{itr_n},"
                    f"{wall:.2f},error,{cv_protocol_abl}"
                )
                agg_rows.append(
                    f"{name},word_row,0.000000,0.000000,0,{itr_t:.6f},{itr_n},"
                    f"{wall:.2f},error,{cv_protocol_abl}"
                )
            _flush()
        finally:
            # Restore env snapshot so subsequent configs start clean.
            for k, orig in saved_env.items():
                if orig is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = orig

    _flush()
    print(f"\n[ABL] Wrote aggregate CSV -> {csv_path}")
    print(f"[ABL] Wrote per-subject CSV -> {per_subj_csv_path}")
    print("\n=== ABLATION SUMMARY (aggregate) ===")
    for line in agg_rows:
        print(line)


def _apply_runtime_data_overrides(cfg: Any) -> Any:
    """Override cfg.data.data_dir / edf_pattern from env vars.

    The RUN CONFIG block at the top of this file writes CB_DATA_DIR and
    CB_EDF_PATTERN into the environment (unless the user already set them).
    When either points at a real folder or pattern, rebuild the dataclass
    so the rest of the pipeline just sees the override transparently.
    """
    data_cfg = cfg.data
    env_dir = os.getenv("CB_DATA_DIR", "").strip()
    env_pat = os.getenv("CB_EDF_PATTERN", "").strip()

    new_dir = data_cfg.data_dir
    new_filenames = data_cfg.edf_filenames
    new_pattern = data_cfg.edf_pattern

    if env_dir:
        override_dir = Path(env_dir).expanduser()
        if not override_dir.is_absolute():
            override_dir = (_THIS_DIR / override_dir).resolve()
        if override_dir != Path(data_cfg.data_dir).resolve():
            new_dir = override_dir
            # When pointing at a different folder, the pinned EDF_FILENAMES
            # list no longer necessarily exists there. Drop it and fall back
            # to the pattern so discovery works against the new folder.
            new_filenames = ()

    if env_pat:
        new_pattern = env_pat
        # Explicit pattern override -> also drop the hard-coded filename list
        # so discovery actually honors the glob.
        new_filenames = ()

    if (new_dir, new_filenames, new_pattern) == (
        data_cfg.data_dir,
        data_cfg.edf_filenames,
        data_cfg.edf_pattern,
    ):
        return cfg

    new_data = dataclasses.replace(
        data_cfg,
        data_dir=new_dir,
        edf_filenames=new_filenames,
        edf_pattern=new_pattern,
    )
    print(
        f"[run] Data folder: {new_data.data_dir}  "
        f"pattern: {new_data.edf_pattern}"
    )
    return dataclasses.replace(cfg, data=new_data)


def _suffixed_csv_name(raw_name: str, default_base: str, protocol: str) -> str:
    """Insert a ``.<protocol>`` suffix before the extension.

    Examples (protocol="session"):
        ""                          -> "cb_ablation_results.session.csv"
        "cb_ablation_postfix.csv"   -> "cb_ablation_postfix.session.csv"
        "/abs/path/out.csv"         -> "/abs/path/out.session.csv"
    """
    name = (raw_name or default_base).strip() or default_base
    p = Path(name)
    stem = p.stem
    suffix = p.suffix or ".csv"
    new = f"{stem}.{protocol}{suffix}"
    if p.parent and str(p.parent) not in ("", "."):
        return str(p.with_name(new))
    return new


def _run_ablation_for_protocol(protocol: str) -> None:
    """Run one ablation sweep under the given CV protocol.

    Saves the prior env values for the keys we mutate so the caller can
    invoke this back-to-back for both protocols without cross-contamination.
    """
    env_keys = ("CB_CV_PROTOCOL", "CB_ABLATION_CSV", "CB_ABLATION_PER_SUBJECT_CSV")
    saved = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["CB_CV_PROTOCOL"] = protocol
        os.environ["CB_ABLATION_CSV"] = _suffixed_csv_name(
            RUN_ABLATION_CSV, "cb_ablation_results.csv", protocol
        )
        os.environ["CB_ABLATION_PER_SUBJECT_CSV"] = _suffixed_csv_name(
            "", "cb_ablation_per_subject.csv", protocol
        )
        print(
            f"\n======================================================\n"
            f"  ABLATION SWEEP  |  CV protocol = {protocol!r}\n"
            f"  aggregate  CSV -> {os.environ['CB_ABLATION_CSV']}\n"
            f"  per-subject CSV -> {os.environ['CB_ABLATION_PER_SUBJECT_CSV']}\n"
            f"======================================================"
        )
        run_ablation_sweep()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    _effective_cfg = _apply_runtime_data_overrides(cb_config.CONFIG)
    _ablation_on = os.getenv("CB_ABLATION_MODE", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    if _ablation_on:
        # Monkey-patch cb_config.CONFIG so run_ablation_sweep (which reads it
        # directly) sees the overridden data folder / pattern.
        cb_config.CONFIG = _effective_cfg  # type: ignore[misc]
        if _RUN_CV_PROTOCOL_LOW == "both":
            for _proto in ("session", "subject"):
                _run_ablation_for_protocol(_proto)
            print(
                "\n[ABL] Both protocols complete. Compare the two aggregate "
                "CSVs to quantify the optimistic bias of session-level CV."
            )
        else:
            run_ablation_sweep()
    else:
        evaluate_loso_offline(_effective_cfg)
