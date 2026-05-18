#!/usr/bin/env python3
"""Core decode primitives for the P300 checkerboard speller pipeline.

What this module does
---------------------
The single source of truth for every pipeline primitive that is reused
across the offline evaluator (``cb_evaluate_offline``), the live runner
(``cb_live_cyton_gui``), and the trainer (``cb_train_dataset_model``).
Bundles the entire feature-extraction, model-selection, and decoding
stack into one importable module so that no primitive is duplicated
between consumers and no silent drift between paths can occur.

Capabilities
------------
* Nested cross-validation orchestration (outer evaluation + inner
  model/decoder hyperparameter selection)
* xDAWN spatial filtering (fit and transform)
* PCA and FastICA projector branches, wired as scikit-learn pipelines
* CSP / filter-bank CSP (FBCSP) feature extractors
* Robust top-K checkerboard decoding and text-similarity scoring
* ERP feature builders, score calibration (affine and Platt), and the
  LOSO orchestration that the trainer uses to produce pickled base-
  model artefacts.

Why it exists
-------------
P300 speller pipelines are sprawling — feature extraction, multiple
classifier families, character-level decoding, score calibration, and
language-model fusion are all interdependent. Keeping every primitive
in one module guarantees that what the live runner evaluates at
inference time is byte-identical to what the offline trainer optimised
against. Earlier in development these primitives lived in a top-level
``Python_Pipeline.py`` reference; this module supersedes that file.

Legacy pickle compatibility
---------------------------
Older artefacts pickled when the primitives lived in
``Python_Pipeline.py`` continue to load. Entry-point scripts install
``sys.modules['Python_Pipeline'] = cb_decode_core`` before any
``pickle.load``, so the old fully-qualified class paths resolve here.

How it fits in the pipeline
---------------------------
Imported by every consumer that needs feature extraction, model
fitting, or character decoding. Imports ``cb_config`` for the global
defaults and the optional language-model helpers from ``cb_llm_char``
and ``cb_llm_sentence`` for the post-decode rescorers.

Usage
-----
Imported as a library by every consumer. Can also be invoked directly
for offline LOSO evaluation:
    python3 cb_decode_core.py --data-folder . --top-k 5
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
import warnings
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Keep matplotlib/font cache writable in sandboxed environments.
# Use platform-appropriate temp dir rather than hardcoded /tmp (breaks on Windows).
_TMP_ROOT = Path(tempfile.gettempdir())
try:
    (_TMP_ROOT / "matplotlib").mkdir(parents=True, exist_ok=True)
except Exception:
    pass
os.environ.setdefault("MPLCONFIGDIR", str(_TMP_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_TMP_ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")


def _dependency_guard() -> None:
    """
    What: Helper `_dependency_guard`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    missing: List[str] = []
    for mod in ("numpy", "scipy", "sklearn", "mne"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        joined = ", ".join(missing)
        raise SystemExit(
            "Missing dependencies: "
            f"{joined}\nInstall with:\n"
            "  python3 -m pip install numpy scipy scikit-learn mne"
        )


_dependency_guard()

import mne  # noqa: E402
import numpy as np  # noqa: E402
from mne.decoding import CSP  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402
from sklearn.decomposition import FastICA, PCA  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

mne.set_log_level("ERROR")

try:
    from cb_llm_sentence import correct_sentence as llm_correct_sentence  # noqa: E402
    from cb_llm_sentence import get_last_error as llm_get_last_error  # noqa: E402
    from cb_llm_sentence import choose_candidate_text as llm_choose_candidate_text  # noqa: E402
except Exception:
    def llm_correct_sentence(raw_text: str) -> str:  # type: ignore[no-redef]
        """
        What: Helper `llm_correct_sentence`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        return str(raw_text)

    def llm_get_last_error() -> str:  # type: ignore[no-redef]
        """
        What: Helper `llm_get_last_error`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        return ""

    def llm_choose_candidate_text(raw_text: str, candidates: Sequence[str]) -> str:  # type: ignore[no-redef]
        """
        What: Helper `llm_choose_candidate_text`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        return str(candidates[0]) if candidates else str(raw_text)

try:
    from cb_llm_char import refine_characters as llm_char_refine  # noqa: E402
    from cb_llm_char import rank_flash_candidates as llm_char_rank  # noqa: E402
    from cb_llm_char import choose_text_from_candidates as llm_char_choose_text  # noqa: E402
    from cb_llm_char import get_last_error as llm_char_get_last_error  # noqa: E402
except Exception:
    def llm_char_refine(topk_chars: Sequence[str], history: str = "") -> str:  # type: ignore[no-redef]
        """
        What: Helper `llm_char_refine`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        return str(topk_chars[0]) if topk_chars else ""

    def llm_char_rank(topk_chars: Sequence[str], history: str = "") -> List[str]:  # type: ignore[no-redef]
        """
        What: Helper `llm_char_rank`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        return [str(c) for c in topk_chars]

    def llm_char_choose_text(candidates: Sequence[str], history: str = "") -> str:  # type: ignore[no-redef]
        """
        What: Helper `llm_char_choose_text`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        return str(candidates[0]) if candidates else ""

    def llm_char_get_last_error() -> str:  # type: ignore[no-redef]
        """
        What: Helper `llm_char_get_last_error`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        return ""


USE_CHAR_TOPK_REFINEMENT = os.getenv("CB_USE_CHAR_TOPK_REFINEMENT", "1").strip().lower() not in {
    "0", "false", "no"
}
ALLOW_LOCAL_PRELLM_MUTATION = os.getenv("CB_ALLOW_LOCAL_PRELLM_MUTATION", "0").strip().lower() in {
    "1", "true", "yes", "on"
}


DEFAULT_EEG = ("EEG_Pz", "EEG_Cz", "EEG_POz", "EEG_Oz")
FEATURE_WINDOWS = np.array([[0.20, 0.30], [0.30, 0.40], [0.40, 0.50], [0.50, 0.60]])
FBCSP_BANDS = ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 20.0), (20.0, 30.0))
EPS = 1e-8
LETTER_SET = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGIT_SET = set("0123456789")
USE_ADV_CALIBRATION = False


@dataclass
class DecodeConfig:
    """
    What: Configuration/model descriptor `DecodeConfig`.
    Does: Stores immutable parameters describing decoder/model behavior.
    Why: Typed descriptors reduce parameter drift between folds.
    """
    name: str
    zscore: bool = False
    flash_norm: bool = False
    probabilistic: bool = False
    llr_weight: float = 1.0
    top1_by_hits: bool = False
    hit_weight: float = 0.0
    category_prior: bool = False
    category_penalty: float = 0.0
    mode_filter: bool = False
    adaptive_stop: bool = False
    min_flash_fraction: float = 0.6
    conf_margin_z: float = 1.15
    conf_margin_abs: float = 0.0
    use_ranker: bool = False
    use_beam: bool = False
    beam_width: int = 8
    lm_weight: float = 0.0


@dataclass(frozen=True)
class ModelSpec:
    """
    What: Configuration/model descriptor `ModelSpec`.
    Does: Stores immutable parameters describing decoder/model behavior.
    Why: Typed descriptors reduce parameter drift between folds.
    """
    name: str
    feature_kind: str  # xdawn | fbcsp | hybrid
    n_xdawn: int = 1
    n_csp: int = 4
    projector: str = "none"  # none | pca | ica
    estimator: str = "lda"  # lda | logreg
    shrinkage: Optional[float | str] = "auto"
    c_value: float = 1.0


@dataclass
class ScoreCalibration:
    """
    What: Class `ScoreCalibration`.
    Does: Groups related state and methods for one module responsibility.
    Why: Encapsulation keeps boundaries clear in a large monolithic pipeline file.
    """
    kind: str
    bias: float = 0.0
    scale: float = 1.0
    platt_a: float = 1.0
    platt_b: float = 0.0
    model: Optional[Any] = None


@dataclass
class SessionData:
    """
    What: Data record `SessionData`.
    Does: Bundles related arrays/metrics exchanged between pipeline stages.
    Why: Structured records reduce key mismatches and make interfaces explicit.
    """
    file: str
    fs: float
    x_erp: np.ndarray  # [n_trials, n_features]
    y: np.ndarray  # bool [n_trials]
    e: np.ndarray  # [n_times, n_trials, n_ch]
    te: np.ndarray  # [n_times]
    stim_on: np.ndarray  # [n_trials]
    curr_tgt_on: np.ndarray  # [n_trials]
    char_mat: np.ndarray  # [n_samples, n_chars]
    char_vars: List[str]
    latency_shift_samp: int = 0
    removed_artifact_trials: int = 0


@dataclass
class DecodeResult:
    """
    What: Data record `DecodeResult`.
    Does: Bundles related arrays/metrics exchanged between pipeline stages.
    Why: Structured records reduce key mismatches and make interfaces explicit.
    """
    acc1: float
    acc_topk: float
    sim_pct: float
    pred1: List[str]
    pred_topk: List[List[str]]
    true_chars: List[str]


@dataclass
class InnerStats:
    """
    What: Data record `InnerStats`.
    Does: Bundles related arrays/metrics exchanged between pipeline stages.
    Why: Structured records reduce key mismatches and make interfaces explicit.
    """
    mean1: float
    meank: float
    meansim: float
    std1: float
    min1: float
    objective: float


@dataclass
class BestSelection:
    """
    What: Data record `BestSelection`.
    Does: Bundles related arrays/metrics exchanged between pipeline stages.
    Why: Structured records reduce key mismatches and make interfaces explicit.
    """
    model: Optional[ModelSpec]
    decode: DecodeConfig
    stats: InnerStats
    ensemble_models: Optional[List[ModelSpec]] = None
    ensemble_weights: Optional[np.ndarray] = None


def complexity_penalty(spec: ModelSpec, dec: DecodeConfig) -> float:
    """
    What: Helper `complexity_penalty`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    pen = 0.0
    if dec.probabilistic:
        pen += 0.040
    if dec.adaptive_stop:
        pen += 0.055
    if dec.use_ranker:
        pen += 0.040
    if dec.use_beam:
        pen += 0.012
    if dec.probabilistic and dec.category_prior:
        pen += 0.020
    if spec.projector == "ica":
        pen += 0.005
    return pen


@dataclass
class CharLanguageModel:
    """
    What: Language model container `CharLanguageModel`.
    Does: Stores character-level language priors and transition probabilities.
    Why: Language priors provide textual constraints for noisy symbol decoding.
    """
    symbols: List[str]
    sym_to_idx: Dict[str, int]
    log_init: np.ndarray
    log_trans: np.ndarray


def normalize_name(name: str) -> str:
    """
    What: Normalizer `normalize_name`.
    Does: Transforms raw values into a stable representation expected by later logic.
    Why: Stable normalization reduces fold-to-fold variance and brittle behavior.
    """
    return "".join(ch for ch in name.lower() if ch.isalnum() or ch == "_")


def resolve_channel(raw_names: Sequence[str], target: str) -> Optional[str]:
    """
    What: Helper `resolve_channel`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    target_n = normalize_name(target)
    raw_norm = {normalize_name(ch): ch for ch in raw_names}
    if target_n in raw_norm:
        return raw_norm[target_n]
    for ch in raw_names:
        if ch.lower() == target.lower():
            return ch
    for ch in raw_names:
        if normalize_name(ch).endswith(target_n):
            return ch
    return None


def to_numeric_1d(x: np.ndarray) -> np.ndarray:
    """
    What: Helper `to_numeric_1d`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    arr = np.asarray(x, dtype=float).reshape(-1)
    if not np.isfinite(arr).all():
        finite = np.isfinite(arr)
        if finite.any():
            idx = np.arange(arr.size)
            arr[~finite] = np.interp(idx[~finite], idx[finite], arr[finite])
        else:
            arr[:] = 0.0
    return arr


def bandpass_1d(sig: np.ndarray, fs: float, low: float = 0.5, high: float = 30.0) -> np.ndarray:
    """
    What: Helper `bandpass_1d`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    ny = 0.5 * fs
    lo = max(low, 0.01)
    hi = min(high, ny - 0.01)
    if not lo < hi:
        return sig.copy()
    b, a = butter(3, [lo, hi], btype="bandpass", fs=fs)
    return filtfilt(b, a, sig, axis=-1)


def bandpass_epochs(epochs: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    """
    What: Helper `bandpass_epochs`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    ny = 0.5 * fs
    lo = max(low, 0.01)
    hi = min(high, ny - 0.01)
    if not lo < hi:
        return epochs.copy()
    b, a = butter(3, [lo, hi], btype="bandpass", fs=fs)
    return filtfilt(b, a, epochs, axis=-1)


def levenshtein_distance(a: str, b: str) -> int:
    """
    What: Helper `levenshtein_distance`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    la, lb = len(a), len(b)
    d = np.zeros((la + 1, lb + 1), dtype=int)
    d[:, 0] = np.arange(la + 1)
    d[0, :] = np.arange(lb + 1)
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    return int(d[la, lb])


def text_similarity_percent(pred_text: str, true_text: str) -> float:
    """
    What: Helper `text_similarity_percent`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    m = max(len(pred_text), len(true_text))
    if m == 0:
        return 100.0
    dist = levenshtein_distance(pred_text, true_text)
    return max(0.0, (1.0 - dist / m) * 100.0)


def refine_pred_from_topk_with_local_llm(
    pred_topk: Sequence[Sequence[str]],
    lm: Optional[CharLanguageModel] = None,
) -> Tuple[List[str], List[Dict[str, object]]]:
    """Refine top-1 character sequence using local char-level LLM over top-k sets.

    Returns:
        refined_chars, debug_steps
    """
    def _cat(ch: str) -> str:
        """
        What: Helper `_cat`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        s = str(ch)
        if len(s) == 1 and s.isalpha():
            return "letter"
        if len(s) == 1 and s.isdigit():
            return "digit"
        return "symbol"

    refined: List[str] = []
    debug_steps: List[Dict[str, object]] = []
    history = ""
    for pos, row in enumerate(pred_topk):
        cands = [str(c) for c in row if str(c)]
        if not cands:
            refined.append("?")
            debug_steps.append(
                {
                    "pos": int(pos),
                    "base": "?",
                    "topk": [],
                    "llm_ranked": [],
                    "llm_pick": "?",
                    "final_pick": "?",
                }
            )
            history += refined[-1]
            continue

        ranked = llm_char_rank(cands, history=history)
        ranked = [str(c) for c in ranked if str(c) in cands]
        if not ranked:
            ranked = list(cands)
        llm_same_as_eeg = ranked == cands
        if llm_same_as_eeg and lm is not None:
            # Deterministic fallback rerank from lightweight char LM when
            # local LLM returns unchanged EEG order.
            lm_scored: List[Tuple[float, int, str]] = []
            for i_c, ch in enumerate(cands):
                sc = score_text_with_char_lm(list(history + ch), lm)
                lm_scored.append((float(sc), -int(i_c), ch))
            lm_scored.sort(reverse=True)
            ranked = [ch for _, _, ch in lm_scored]

        llm_pick = str(llm_char_refine(ranked[: min(5, len(ranked))], history=history))
        choice = llm_pick
        if llm_pick not in cands:
            llm_pick = ranked[0]
            choice = llm_pick

        # Preserve EEG top-1 category unless local model agrees with a
        # same-category alternative; this avoids letter->symbol drift.
        base_cat = _cat(cands[0])
        if _cat(choice) != base_cat:
            same_cat = [c for c in ranked if _cat(c) == base_cat]
            if same_cat:
                choice = same_cat[0]
            else:
                choice = cands[0]

        refined.append(choice)
        debug_steps.append(
            {
                "pos": int(pos),
                "base": str(cands[0]),
                "topk": [str(c) for c in cands],
                "llm_ranked": [str(c) for c in ranked],
                "llm_same_as_eeg": bool(llm_same_as_eeg),
                "llm_pick": str(llm_pick),
                "final_pick": str(choice),
            }
        )
        history += choice
    return refined, debug_steps


def score_text_with_char_lm(chars: Sequence[str], lm: Optional[CharLanguageModel]) -> float:
    """Sequence score under lightweight char LM (higher is better)."""
    if lm is None:
        return 0.0
    seq = [str(c) for c in chars]
    if not seq:
        return 0.0

    idxs = [lm.sym_to_idx.get(ch, -1) for ch in seq]
    score = 0.0
    oov_penalty = -8.0

    for i, idx in enumerate(idxs):
        if idx < 0:
            score += oov_penalty
            continue
        if i == 0:
            score += float(lm.log_init[idx])
            continue
        prev = idxs[i - 1]
        if prev < 0:
            score += float(lm.log_init[idx]) - 1.5
        else:
            score += float(lm.log_trans[prev, idx])
    return float(score)


def build_text_candidates_from_topk(
    pred_topk: Sequence[Sequence[str]],
    base_text: str,
    refine_debug: Optional[Sequence[Dict[str, object]]] = None,
    lm: Optional[CharLanguageModel] = None,
    max_branch: int = 5,
    beam_width: int = 256,
    max_candidates: int = 12,
) -> List[str]:
    """Build candidate full texts from per-position top-k character sets.

    Candidates are ordered using local-Mistral ranking hints (when available),
    EEG rank positions, and a lightweight char LM for stability.
    """
    if not pred_topk:
        return [str(base_text)] if str(base_text) else []

    debug_by_pos: Dict[int, Dict[str, object]] = {}
    for item in refine_debug or []:
        try:
            p = int(item.get("pos", -1))
        except Exception:
            p = -1
        if p >= 0:
            debug_by_pos[p] = item

    def _cat(ch: str) -> str:
        """
        What: Helper `_cat`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        s = str(ch)
        if len(s) == 1 and s.isalpha():
            return "letter"
        if len(s) == 1 and s.isdigit():
            return "digit"
        return "symbol"

    # Sequence-level prior: if top-1 stream is mostly letters/digits,
    # steer each position toward that family before branching.
    base_cats = [_cat(str(row[0])) for row in pred_topk if row]
    n_letter = sum(1 for c in base_cats if c == "letter")
    n_digit = sum(1 for c in base_cats if c == "digit")
    global_mode: Optional[str] = None
    if n_letter >= n_digit + 2:
        global_mode = "letter"
    elif n_digit >= n_letter + 2:
        global_mode = "digit"

    ordered_rows: List[List[str]] = []
    for pos, row in enumerate(pred_topk):
        seen = set()
        cands: List[str] = []
        for ch in row:
            s = str(ch)
            if not s or s in seen:
                continue
            seen.add(s)
            cands.append(s)
        if not cands:
            cands = ["?"]

        step = debug_by_pos.get(pos)
        if step is not None:
            ranked = [str(c) for c in step.get("llm_ranked", []) if str(c) in cands]
            if ranked:
                cands = ranked + [c for c in cands if c not in ranked]

        if global_mode in {"letter", "digit"}:
            in_mode = [c for c in cands if _cat(c) == global_mode]
            out_mode = [c for c in cands if _cat(c) != global_mode]
            if in_mode:
                cands = in_mode + out_mode

        keep_n = max(1, min(int(max_branch), len(cands)))
        ordered_rows.append(cands[:keep_n])

    beams: List[Tuple[str, float]] = [("", 0.0)]
    for row in ordered_rows:
        nxt: List[Tuple[str, float]] = []
        for text_now, score_now in beams:
            for rank, ch in enumerate(row):
                # Lower rank (EEG+local choice) should dominate.
                add = -0.25 * float(rank)
                if (not ch.isalnum()) and ch != " ":
                    add -= 0.10
                nxt.append((text_now + ch, score_now + add))
        nxt.sort(key=lambda it: it[1], reverse=True)
        beams = nxt[: max(int(beam_width), int(max_candidates) * 3)]

    scored: List[Tuple[str, float]] = []
    for text_now, score_now in beams:
        lm_score = score_text_with_char_lm(list(text_now), lm)
        total = score_now + 0.35 * lm_score
        scored.append((text_now, total))
    scored.sort(key=lambda it: it[1], reverse=True)

    out: List[str] = []
    seen_text = set()

    def _push(text_val: str) -> None:
        """
        What: Helper `_push`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        s = str(text_val)
        if not s or s in seen_text:
            return
        seen_text.add(s)
        out.append(s)

    _push(str(base_text))
    for text_now, _ in scored:
        _push(text_now)
        if len(out) >= int(max_candidates):
            break
    return out


def normalize_vec(x: np.ndarray) -> np.ndarray:
    """
    What: Normalizer `normalize_vec`.
    Does: Transforms raw values into a stable representation expected by later logic.
    Why: Stable normalization reduces fold-to-fold variance and brittle behavior.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    sd = float(np.std(x))
    if sd < EPS:
        return x - float(np.mean(x))
    return (x - float(np.mean(x))) / sd


def stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """
    What: Helper `stable_sigmoid`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    """
    What: Helper `prob_to_logit`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def robust_zscore(x: np.ndarray) -> np.ndarray:
    """
    What: Helper `robust_zscore`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    if mad < EPS:
        sd = max(float(np.std(x)), EPS)
        return (x - med) / sd
    return 0.6745 * (x - med) / mad


def apply_time_shift(e: np.ndarray, shift: int) -> np.ndarray:
    """
    What: Apply/merge helper `apply_time_shift`.
    Does: Applies transforms or merges evidence streams into a final representation.
    Why: Explicit composition points prevent silent mismatches between modalities.
    """
    if shift == 0:
        return e.copy()
    out = np.zeros_like(e)
    if shift > 0:
        out[shift:, :, :] = e[:-shift, :, :]
    else:
        s = -shift
        out[:-s, :, :] = e[s:, :, :]
    return out


def estimate_latency_shift_samples(e: np.ndarray, te: np.ndarray, max_abs_shift: int = 12) -> int:
    # Conservative unsupervised jitter correction from average ERP peak.
    """
    What: Helper `estimate_latency_shift_samples`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    mean_erp = np.mean(e, axis=(1, 2))
    idx = (te >= 0.26) & (te <= 0.50)
    if not np.any(idx):
        return 0
    zone_t = te[idx]
    zone_erp = mean_erp[idx]
    if zone_erp.size >= 5:
        kernel = np.ones(5, dtype=float) / 5.0
        zone_erp = np.convolve(zone_erp, kernel, mode="same")
    pk = int(np.argmax(zone_erp))
    peak_t = float(zone_t[pk])
    # If the peak is weak or at the search window edge, avoid risky shifting.
    edge_margin = max(1, int(round(0.10 * zone_erp.size)))
    if pk < edge_margin or pk >= zone_erp.size - edge_margin:
        return 0
    prom = float(np.max(zone_erp) - np.median(zone_erp))
    if prom < 0.25 * max(float(np.std(mean_erp)), EPS):
        return 0
    target_t = 0.34
    if abs(target_t - peak_t) < 0.025:
        return 0
    dt = float(np.median(np.diff(te))) if te.size > 1 else 1.0 / 256.0
    shift = int(round((target_t - peak_t) / max(dt, EPS)))
    shift = int(np.clip(shift, -2, 2))
    if abs(shift) < 2:
        return 0
    return int(np.clip(shift, -max_abs_shift, max_abs_shift))


def artifact_trial_mask(e: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Robustly reject heavy-amplitude/noise trials while preserving enough target trials.
    """
    What: Helper `artifact_trial_mask`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    epochs = np.transpose(e, (1, 2, 0))  # [trials, ch, time]
    ptp = np.ptp(epochs, axis=2)
    trial_ptp = np.max(ptp, axis=1)
    trial_var = np.mean(np.var(epochs, axis=2), axis=1)
    z_ptp = np.abs(robust_zscore(trial_ptp))
    z_var = np.abs(robust_zscore(trial_var))
    base_mask = (z_ptp < 7.5) & (z_var < 7.5)

    # If too aggressive, relax thresholds but keep worst outliers removed.
    keep_ratio = float(np.mean(base_mask)) if base_mask.size else 1.0
    if keep_ratio < 0.80:
        base_mask = (z_ptp < 8.5) & (z_var < 8.5)
    if float(np.mean(base_mask)) < 0.55:
        hard_outlier = (z_ptp > 11.0) | (z_var > 11.0)
        base_mask = ~hard_outlier

    # Preserve minimal positives for supervised learning.
    yb = y.astype(bool)
    if np.sum(base_mask & yb) < 12 and np.sum(yb) >= 12:
        pos_idx = np.flatnonzero(yb)
        base_mask[pos_idx] = True
    return base_mask


def extract_symbol(var_name: str) -> str:
    """
    What: Extractor `extract_symbol`.
    Does: Pulls structured features/labels/metadata from raw inputs.
    Why: Separating extraction keeps shape and alignment assumptions explicit.
    """
    return var_name.split("_", 1)[0]


def normalize_symbol_for_text(symbol: str) -> str:
    # "Sp" is the checkerboard space key; decode to an actual space.
    """
    What: Normalizer `normalize_symbol_for_text`.
    Does: Transforms raw values into a stable representation expected by later logic.
    Why: Stable normalization reduces fold-to-fold variance and brittle behavior.
    """
    if symbol == "Sp":
        return " "
    return symbol


def is_decodable_symbol(symbol: str, single_char_only: bool) -> bool:
    """
    What: Helper `is_decodable_symbol`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    s = normalize_symbol_for_text(symbol)
    if not single_char_only:
        return True
    return len(s) == 1


def symbol_category(symbol: str) -> str:
    """
    What: Helper `symbol_category`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    s = normalize_symbol_for_text(symbol)
    if len(s) != 1:
        return "other"
    if s in LETTER_SET:
        return "letter"
    if s in DIGIT_SET:
        return "digit"
    return "other"


def session_selection_ids(sess: SessionData) -> np.ndarray:
    """
    What: Helper `session_selection_ids`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    new_sel = np.concatenate([[True], np.diff(sess.curr_tgt_on) != 0])
    return np.cumsum(new_sel) - 1


def session_symbol_pool(sess: SessionData, single_char_only: bool) -> Tuple[List[str], np.ndarray]:
    """
    What: Helper `session_symbol_pool`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    raw_symbols = [extract_symbol(v) for v in sess.char_vars]
    symbols = [normalize_symbol_for_text(s) for s in raw_symbols]
    decode_mask = np.array([is_decodable_symbol(s, single_char_only) for s in raw_symbols], dtype=bool)
    decode_pool = np.flatnonzero(decode_mask)
    if decode_pool.size == 0:
        decode_pool = np.arange(len(sess.char_vars), dtype=int)
    return symbols, decode_pool


def extract_true_sequence(sess: SessionData, single_char_only: bool = True) -> List[str]:
    """
    What: Extractor `extract_true_sequence`.
    Does: Pulls structured features/labels/metadata from raw inputs.
    Why: Separating extraction keeps shape and alignment assumptions explicit.
    """
    symbols, decode_pool = session_symbol_pool(sess, single_char_only=single_char_only)
    sel_id = session_selection_ids(sess)
    n_sel = int(sel_id.max()) + 1 if sel_id.size else 0
    out: List[str] = []
    decode_set = set(int(i) for i in decode_pool.tolist())

    for s in range(n_sel):
        idx = sel_id == s
        y_sel = sess.y[idx]
        ons = sess.stim_on[idx]
        target_hits = np.zeros(len(sess.char_vars), dtype=float)
        tgt_flash_idx = np.flatnonzero(y_sel)
        target_intersection: Optional[set[int]] = None
        for i in range(y_sel.size):
            shown = np.flatnonzero(sess.char_mat[int(ons[i]), :] > 0)
            if y_sel[i]:
                target_hits[shown] += 1.0
        for i in tgt_flash_idx:
            shown = set(np.flatnonzero(sess.char_mat[int(ons[i]), :] > 0).tolist())
            if target_intersection is None:
                target_intersection = shown
            else:
                target_intersection &= shown

        true_idx: Optional[int] = None
        if target_intersection:
            cand = [i for i in sorted(target_intersection) if i in decode_set]
            if not cand:
                cand = sorted(target_intersection)
            if cand:
                c_arr = np.array(cand, dtype=int)
                true_idx = int(c_arr[np.argmax(target_hits[c_arr])])
        if true_idx is None:
            cand = np.flatnonzero(target_hits > 0)
            cand = np.array([i for i in cand if i in decode_set], dtype=int)
            if cand.size == 0:
                cand = decode_pool
            true_idx = int(cand[np.argmax(target_hits[cand])]) if cand.size else 0
        out.append(symbols[true_idx])
    return out


def build_char_lm(train_sessions: Sequence[SessionData], single_char_only: bool = True) -> Optional[CharLanguageModel]:
    """
    What: Builder `build_char_lm`.
    Does: Constructs derived objects used by fitting, scoring, or decoding.
    Why: Centralized builders keep configuration-to-implementation mapping consistent.
    """
    sequences: List[List[str]] = []
    vocab: set[str] = set()
    for sess in train_sessions:
        seq = extract_true_sequence(sess, single_char_only=single_char_only)
        if not seq:
            continue
        sequences.append(seq)
        vocab.update(seq)
    if not sequences or not vocab:
        return None

    symbols = sorted(vocab)
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    v = len(symbols)
    alpha = 0.5
    init_counts = np.full(v, alpha, dtype=float)
    trans_counts = np.full((v, v), alpha, dtype=float)
    for seq in sequences:
        first = sym_to_idx[seq[0]]
        init_counts[first] += 1.0
        for i in range(1, len(seq)):
            p = sym_to_idx[seq[i - 1]]
            c = sym_to_idx[seq[i]]
            trans_counts[p, c] += 1.0
    log_init = np.log(init_counts / np.sum(init_counts))
    trans_row_sum = np.sum(trans_counts, axis=1, keepdims=True)
    log_trans = np.log(trans_counts / trans_row_sum)
    return CharLanguageModel(symbols=symbols, sym_to_idx=sym_to_idx, log_init=log_init, log_trans=log_trans)


def beam_decode_indices(
    emissions: Sequence[np.ndarray],
    decode_pool: np.ndarray,
    symbols: Sequence[str],
    lm: Optional[CharLanguageModel],
    beam_width: int,
    lm_weight: float,
) -> List[int]:
    """
    What: Decoder helper `beam_decode_indices`.
    Does: Converts trial-level evidence into symbol/word predictions.
    Why: Isolated decoding logic makes accuracy/speed tradeoffs easier to tune.
    """
    if not emissions:
        return []
    n_pool = int(len(decode_pool))
    if n_pool == 0:
        return []
    bw = max(1, int(beam_width))

    def _lm_init(sym: str) -> float:
        """
        What: Helper `_lm_init`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        if lm is None:
            return 0.0
        idx = lm.sym_to_idx.get(sym)
        if idx is None:
            return -math.log(len(lm.symbols) + 1.0)
        return float(lm.log_init[idx])

    def _lm_trans(prev_sym: str, curr_sym: str) -> float:
        """
        What: Helper `_lm_trans`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        if lm is None:
            return 0.0
        p = lm.sym_to_idx.get(prev_sym)
        c = lm.sym_to_idx.get(curr_sym)
        if p is None and c is None:
            return -math.log(len(lm.symbols) + 1.0)
        if p is None:
            return _lm_init(curr_sym)
        if c is None:
            return -math.log(len(lm.symbols) + 1.0)
        return float(lm.log_trans[p, c])

    beams: List[Tuple[float, List[int]]] = []
    e0 = emissions[0]
    for j in range(n_pool):
        g = int(decode_pool[j])
        sym = symbols[g]
        s = float(e0[j]) + lm_weight * _lm_init(sym)
        beams.append((s, [g]))
    beams.sort(key=lambda x: x[0], reverse=True)
    beams = beams[:bw]

    for t in range(1, len(emissions)):
        et = emissions[t]
        cand_beams: List[Tuple[float, List[int]]] = []
        for score, seq in beams:
            prev_sym = symbols[seq[-1]]
            for j in range(n_pool):
                g = int(decode_pool[j])
                sym = symbols[g]
                lm_term = _lm_trans(prev_sym, sym)
                new_score = score + float(et[j]) + lm_weight * lm_term
                cand_beams.append((new_score, seq + [g]))
        cand_beams.sort(key=lambda x: x[0], reverse=True)
        beams = cand_beams[:bw]

    return beams[0][1] if beams else []


def resolve_true_index(
    sess: SessionData,
    ons: np.ndarray,
    y_sel: np.ndarray,
    target_hits: np.ndarray,
    score_hits: np.ndarray,
    decode_mask: np.ndarray,
    decode_pool: np.ndarray,
) -> int:
    """
    What: Helper `resolve_true_index`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    tgt_flash_idx = np.flatnonzero(y_sel)
    target_intersection: Optional[set[int]] = None
    for i in tgt_flash_idx:
        shown = set(np.flatnonzero(sess.char_mat[int(ons[i]), :] > 0).tolist())
        if target_intersection is None:
            target_intersection = shown
        else:
            target_intersection &= shown

    if target_intersection:
        cand = np.array(sorted(target_intersection), dtype=int)
        cand = cand[decode_mask[cand]]
        if cand.size == 0:
            cand = np.array(sorted(target_intersection), dtype=int)
        return int(cand[np.argmax(target_hits[cand])])
    if np.sum(target_hits) > 0:
        cand = np.flatnonzero((target_hits > 0) & decode_mask)
        if cand.size == 0:
            cand = np.flatnonzero(target_hits > 0)
        return int(cand[np.argmax(target_hits[cand])])
    cand = np.flatnonzero((score_hits > 0) & decode_mask)
    if cand.size == 0:
        cand = np.flatnonzero(score_hits > 0)
    if cand.size == 0:
        cand = decode_pool
    return int(cand[np.argmax(score_hits[cand])])


def build_candidate_feature_matrix(
    acc: np.ndarray,
    score_hits: np.ndarray,
    shown_count: np.ndarray,
    symbol_cats: np.ndarray,
    decode_pool: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    What: Builder `build_candidate_feature_matrix`.
    Does: Constructs derived objects used by fitting, scoring, or decoding.
    Why: Centralized builders keep configuration-to-implementation mapping consistent.
    """
    pool = decode_pool.astype(int)
    a = acc[pool]
    h = score_hits[pool]
    n = shown_count[pool]
    a_mu = float(np.mean(a))
    a_sd = max(float(np.std(a)), EPS)
    h_mu = float(np.mean(h))
    h_sd = max(float(np.std(h)), EPS)
    a_z = (a - a_mu) / a_sd
    h_z = (h - h_mu) / h_sd
    flash = a / np.maximum(n, 1.0)
    pos_rate = h / np.maximum(n, 1.0)

    ord_idx = np.argsort(a)[::-1]
    rank = np.empty_like(ord_idx, dtype=float)
    rank[ord_idx] = np.arange(ord_idx.size, dtype=float)
    rank_norm = 1.0 - rank / max(float(ord_idx.size - 1), 1.0)
    margin = float(np.max(a)) - a

    cats = symbol_cats[pool]
    is_letter = (cats == "letter").astype(float)
    is_digit = (cats == "digit").astype(float)
    is_other = (cats == "other").astype(float)

    feats = np.column_stack(
        [
            a,
            a_z,
            h,
            h_z,
            n,
            flash,
            pos_rate,
            margin,
            rank_norm,
            is_letter,
            is_digit,
            is_other,
        ]
    )
    return feats, pool


def fit_candidate_ranker(
    train_pairs: Sequence[Tuple[SessionData, np.ndarray]],
    decode_cfg: DecodeConfig,
    single_char_only: bool,
) -> Optional[Pipeline]:
    """
    What: Training/selection helper `fit_candidate_ranker`.
    Does: Fits model/calibration parameters or selects best candidates from metrics.
    Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
    """
    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    for sess, scores in train_pairs:
        raw_symbols = [extract_symbol(v) for v in sess.char_vars]
        symbol_cats = np.array([symbol_category(s) for s in raw_symbols], dtype=object)
        decode_mask = np.array([is_decodable_symbol(s, single_char_only) for s in raw_symbols], dtype=bool)
        decode_pool = np.flatnonzero(decode_mask)
        if decode_pool.size == 0:
            decode_pool = np.arange(len(sess.char_vars), dtype=int)
            decode_mask = np.ones(len(sess.char_vars), dtype=bool)

        sel_id = session_selection_ids(sess)
        n_sel = int(sel_id.max()) + 1 if sel_id.size else 0
        for s in range(n_sel):
            idx = sel_id == s
            scr = scores[idx].astype(float).copy()
            y_sel = sess.y[idx]
            ons = sess.stim_on[idx]
            if decode_cfg.zscore:
                scr = (scr - float(np.mean(scr))) / max(float(np.std(scr)), EPS)

            acc = np.zeros(len(sess.char_vars), dtype=float)
            shown_count = np.zeros(len(sess.char_vars), dtype=float)
            score_hits = np.zeros(len(sess.char_vars), dtype=float)
            target_hits = np.zeros(len(sess.char_vars), dtype=float)

            for i in range(scr.size):
                shown = np.flatnonzero(sess.char_mat[int(ons[i]), :] > 0)
                if shown.size == 0:
                    continue
                acc[shown] += scr[i]
                shown_count[shown] += 1.0
                if scr[i] > 0:
                    score_hits[shown] += 1.0
                if y_sel[i]:
                    target_hits[shown] += 1.0

            if decode_cfg.flash_norm:
                acc = acc / np.maximum(shown_count, 1.0)

            true_idx = resolve_true_index(
                sess=sess,
                ons=ons,
                y_sel=y_sel,
                target_hits=target_hits,
                score_hits=score_hits,
                decode_mask=decode_mask,
                decode_pool=decode_pool,
            )
            feats, pool = build_candidate_feature_matrix(
                acc=acc,
                score_hits=score_hits,
                shown_count=shown_count,
                symbol_cats=symbol_cats,
                decode_pool=decode_pool,
            )
            labels = (pool == true_idx).astype(int)
            x_list.append(feats)
            y_list.append(labels)

    if not x_list:
        return None
    x = np.vstack(x_list)
    y = np.concatenate(y_list)
    if np.unique(y).size < 2:
        return None

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    model.fit(x, y)
    return model


def discover_edf_files(data_folder: Path, pattern: str) -> List[Path]:
    """
    What: Loader `discover_edf_files`.
    Does: Reads external inputs and returns validated structures used by downstream stages.
    Why: Early validation prevents corrupted inputs from affecting model selection.
    """
    files = sorted(data_folder.glob(pattern))
    if not files:
        files = sorted(data_folder.glob("*.edf"))
    return files


def infer_eeg_channels_from_names(ch_names: Sequence[str]) -> List[str]:
    """
    What: Helper `infer_eeg_channels_from_names`.
    Does: Infers EEG electrode channels from EDF channel names in stable order.
    Why: Full-electrode workflows should avoid hardcoded channel lists.
    """
    names = [str(ch) for ch in ch_names]
    eeg = [ch for ch in names if str(ch).upper().startswith("EEG_")]
    if eeg:
        return eeg
    # Fallback for files that encode EEG names without underscore.
    eeg = [ch for ch in names if "EEG" in normalize_name(ch)]
    return eeg


def discover_eeg_channels_from_edf(path: Path) -> List[str]:
    """
    What: Loader `discover_eeg_channels_from_edf`.
    Does: Reads EDF metadata and returns all inferred EEG electrode channel names.
    Why: Training/inference entrypoints may need full-electrode auto-discovery.
    """
    raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
    try:
        ch_names = list(raw.ch_names)
    finally:
        try:
            raw.close()
        except Exception:
            pass
    return infer_eeg_channels_from_names(ch_names)


def extract_cb_one_file(
    path: Path,
    use_eeg: Sequence[str],
    feat_win: np.ndarray,
    apply_latency_align: bool = False,
    apply_artifact_reject: bool = False,
    target_fs: Optional[float] = None,
) -> SessionData:
    """
    What: Extractor `extract_cb_one_file`.
    Does: Pulls structured features/labels/metadata from raw inputs.
    Why: Separating extraction keeps shape and alignment assumptions explicit.

    ``target_fs`` (Hz, optional) triggers an MNE resample of the raw EDF
    *before* marker and epoch extraction. Useful for matching a live
    acquisition rate (e.g. OpenBCI Cyton runs at 250 Hz but some training
    EDFs are at 256 Hz — resampling once here avoids an artifact/live
    mismatch at load time).
    """
    raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
    fs_native = float(raw.info["sfreq"])
    if target_fs is not None and float(target_fs) > 0.0 and abs(float(target_fs) - fs_native) > 0.5:
        # MNE's resample resamples all channels, including marker channels.
        # Marker channels are square impulses — resampling can blur them, so
        # we resample EEG/marker channels separately with different strategies.
        # Simplest: use MNE resample (polyphase) which preserves onsets well
        # enough when ``npad="auto"`` and ``window="boxcar"`` is avoided.
        try:
            raw = raw.resample(float(target_fs), npad="auto", verbose="ERROR")
        except Exception:
            # Fallback: keep native fs (artifact will hint native rate).
            pass
    fs = float(raw.info["sfreq"])
    ch_names = list(raw.ch_names)

    requested_eeg = [str(ch).strip() for ch in use_eeg if str(ch).strip()]
    if requested_eeg:
        eeg_ch = []
        for target in requested_eeg:
            resolved = resolve_channel(ch_names, target)
            if resolved is None:
                raise ValueError(f"{path.name}: could not resolve EEG channel '{target}'")
            eeg_ch.append(resolved)
    else:
        eeg_ch = infer_eeg_channels_from_names(ch_names)
        if not eeg_ch:
            raise ValueError(f"{path.name}: could not infer EEG channels from EDF header")

    stim_begin_ch = resolve_channel(ch_names, "StimulusBegin")
    stim_type_ch = resolve_channel(ch_names, "StimulusType")
    curr_tgt_ch = resolve_channel(ch_names, "CurrentTarget")
    if not stim_begin_ch or not stim_type_ch or not curr_tgt_ch:
        raise ValueError(
            f"{path.name}: missing required marker channels "
            "(StimulusBegin / StimulusType / CurrentTarget)"
        )

    marker_norms = {
        normalize_name(stim_begin_ch),
        normalize_name(stim_type_ch),
        normalize_name(curr_tgt_ch),
    }

    char_vars = [
        ch
        for ch in ch_names
        if "_" in ch and not ch.upper().startswith("EEG_") and normalize_name(ch) not in marker_norms
    ]
    if not char_vars:
        raise ValueError(f"{path.name}: no character channels were detected")

    eeg = raw.get_data(picks=eeg_ch)
    eeg_len = int(eeg.shape[1])
    if eeg_len < 300:
        raise ValueError(f"{path.name}: EEG length too short ({eeg_len})")

    stim_begin = to_numeric_1d(raw.get_data(picks=[stim_begin_ch])[0])[:eeg_len]
    stim_type = to_numeric_1d(raw.get_data(picks=[stim_type_ch])[0])[:eeg_len]
    curr_tgt = to_numeric_1d(raw.get_data(picks=[curr_tgt_ch])[0])[:eeg_len]

    char_mat = np.vstack(
        [to_numeric_1d(raw.get_data(picks=[ch])[0])[:eeg_len] for ch in char_vars]
    ).T
    char_mat[~np.isfinite(char_mat)] = 0.0

    eeg_clean = np.zeros((eeg_len, len(eeg_ch)), dtype=float)
    for ci, ch in enumerate(eeg_ch):
        sig = to_numeric_1d(raw.get_data(picks=[ch])[0])[:eeg_len]
        sig = bandpass_1d(sig, fs, 0.5, 30.0)
        eeg_clean[:, ci] = sig

    stim_on = np.flatnonzero(np.diff(stim_begin) > 0) + 1
    stim_on = stim_on[stim_on < eeg_len]
    if stim_on.size == 0:
        raise ValueError(f"{path.name}: no valid stimulus onsets detected")

    y = stim_type[stim_on] > 0
    curr_tgt_on = curr_tgt[stim_on]

    tmin, tmax = -0.2, 0.8
    pre_s = int(round(abs(tmin) * fs))
    post_s = int(round(tmax * fs))
    win = pre_s + post_s + 1
    te = np.arange(-pre_s, post_s + 1, dtype=float) / fs

    e = np.full((win, stim_on.size, len(eeg_ch)), np.nan, dtype=float)
    for ci in range(len(eeg_ch)):
        for ti, onset in enumerate(stim_on):
            i1 = int(onset - pre_s)
            i2 = int(onset + post_s)
            if i1 >= 0 and i2 < eeg_len:
                seg = eeg_clean[i1 : i2 + 1, ci].copy()
                seg -= float(np.mean(seg[:pre_s]))
                e[:, ti, ci] = seg

    valid = np.isfinite(e).all(axis=(0, 2))
    if not valid.any():
        raise ValueError(f"{path.name}: no valid epochs after preprocessing")

    e = e[:, valid, :]
    y = y[valid]
    stim_on = stim_on[valid]
    curr_tgt_on = curr_tgt_on[valid]

    lat_shift = 0
    removed_art = 0
    if apply_latency_align:
        lat_shift = estimate_latency_shift_samples(e, te, max_abs_shift=12)
        if lat_shift != 0:
            e = apply_time_shift(e, lat_shift)

    if apply_artifact_reject:
        good_trials = artifact_trial_mask(e, y)
        removed_art = int(np.sum(~good_trials))
        if not np.any(good_trials):
            raise ValueError(f"{path.name}: all trials removed by artifact handling")
        e = e[:, good_trials, :]
        y = y[good_trials]
        stim_on = stim_on[good_trials]
        curr_tgt_on = curr_tgt_on[good_trials]

    n_trials = int(e.shape[1])
    n_ch = int(e.shape[2])
    x = np.zeros((n_trials, n_ch * feat_win.shape[0]), dtype=float)
    col = 0
    for ci in range(n_ch):
        for wi in range(feat_win.shape[0]):
            idx = (te >= feat_win[wi, 0]) & (te <= feat_win[wi, 1])
            x[:, col] = np.mean(e[idx, :, ci], axis=0)
            col += 1

    return SessionData(
        file=path.name,
        fs=fs,
        x_erp=x,
        y=y.astype(bool),
        e=e,
        te=te,
        stim_on=stim_on.astype(int),
        curr_tgt_on=curr_tgt_on.astype(float),
        char_mat=char_mat,
        char_vars=char_vars,
        latency_shift_samp=lat_shift,
        removed_artifact_trials=removed_art,
    )


def concat_sessions_epochs(sessions: Sequence[SessionData]) -> Tuple[np.ndarray, np.ndarray]:
    """
    What: Helper `concat_sessions_epochs`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    epochs = np.concatenate([np.transpose(s.e, (1, 2, 0)) for s in sessions], axis=0)
    y = np.concatenate([s.y.astype(int) for s in sessions], axis=0)
    return epochs, y


def xdawn_fit(e: np.ndarray, y: np.ndarray, n_comp: int) -> np.ndarray:
    """
    What: Helper `xdawn_fit`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    yb = y.astype(bool).reshape(-1)
    n_t, n_tr, n_ch = e.shape
    if n_tr != yb.size:
        raise ValueError("xDAWN fit: epochs/labels mismatch")
    if (not yb.any()) or (not (~yb).any()):
        return np.eye(n_ch, min(n_comp, n_ch))

    x = e.reshape(-1, n_ch)
    c = np.cov(x, rowvar=False)

    tt = np.mean(e[:, yb, :], axis=1)
    tn = np.mean(e[:, ~yb, :], axis=1)
    tt = tt - np.mean(tt, axis=0, keepdims=True)
    tn = tn - np.mean(tn, axis=0, keepdims=True)
    rs = 0.5 * ((tt.T @ tt) / n_t + (tn.T @ tn) / n_t)

    reg = 1e-6 * float(np.trace(c)) / max(n_ch, 1)
    vals, vecs = np.linalg.eigh(c + reg * np.eye(n_ch))
    vals = np.maximum(vals, EPS)
    wwhite = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T

    m = wwhite @ rs @ wwhite.T
    d, u = np.linalg.eigh(m)
    idx = np.argsort(d)[::-1]
    u = u[:, idx]

    # Cap at number of channels only; the caller chooses n_comp via the grid.
    # Previously this silently capped at 3, which limited the xDAWN grid.
    n_comp_eff = min(int(n_comp), n_ch)
    return wwhite.T @ u[:, :n_comp_eff]


def apply_spatial_filter(e: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    What: Apply/merge helper `apply_spatial_filter`.
    Does: Applies transforms or merges evidence streams into a final representation.
    Why: Explicit composition points prevent silent mismatches between modalities.
    """
    n_t, n_tr, n_ch = e.shape
    if w.shape[0] != n_ch:
        raise ValueError("Spatial filter projection mismatch")
    z = e.reshape(-1, n_ch) @ w
    return z.reshape(n_t, n_tr, w.shape[1])


def extract_xdawn_features(e: np.ndarray, w: np.ndarray, te: np.ndarray, feat_win: np.ndarray) -> np.ndarray:
    """
    What: Extractor `extract_xdawn_features`.
    Does: Pulls structured features/labels/metadata from raw inputs.
    Why: Separating extraction keeps shape and alignment assumptions explicit.
    """
    ep = apply_spatial_filter(e, w)
    base_idx = te < 0
    if np.any(base_idx):
        b = np.mean(ep[base_idx, :, :], axis=0, keepdims=True)
        ep = ep - b

    n_comp = ep.shape[2]
    n_w = feat_win.shape[0]
    x = np.zeros((ep.shape[1], n_comp * n_w), dtype=float)
    col = 0
    for ci in range(n_comp):
        for wi in range(n_w):
            idx = (te >= feat_win[wi, 0]) & (te <= feat_win[wi, 1])
            x[:, col] = np.mean(ep[idx, :, ci], axis=0)
            col += 1
    return x


class FeatureBuilder:
    """
    What: Feature builder `FeatureBuilder`.
    Does: Implements fit/transform behavior for a specific feature family.
    Why: A builder abstraction allows swapping feature strategies consistently.
    """
    def fit(self, sessions: Sequence[SessionData]) -> None:
        """
        What: Training/selection helper `fit`.
        Does: Fits model/calibration parameters or selects best candidates from metrics.
        Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
        """
        raise NotImplementedError

    def transform(self, session: SessionData) -> np.ndarray:
        """
        What: Helper `transform`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        raise NotImplementedError

    def transform_many(self, sessions: Sequence[SessionData]) -> Tuple[np.ndarray, np.ndarray]:
        """
        What: Helper `transform_many`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        x_list = [self.transform(s) for s in sessions]
        y = np.concatenate([s.y.astype(int) for s in sessions], axis=0)
        return np.vstack(x_list), y


class ERPXDAWNBuilder(FeatureBuilder):
    """
    What: Feature builder `ERPXDAWNBuilder`.
    Does: Implements fit/transform behavior for a specific feature family.
    Why: A builder abstraction allows swapping feature strategies consistently.
    """
    def __init__(self, feat_win: np.ndarray, n_xdawn: int):
        """
        What: Initializer for `ERPXDAWNBuilder`.
        Does: Sets up runtime state, configuration, and dependencies for later methods.
        Why: Predictable initialization avoids hidden state bugs in long training/eval runs.
        """
        self.feat_win = feat_win
        self.n_xdawn = n_xdawn
        self.w: Optional[np.ndarray] = None

    def fit(self, sessions: Sequence[SessionData]) -> None:
        """
        What: Training/selection helper `fit`.
        Does: Fits model/calibration parameters or selects best candidates from metrics.
        Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
        """
        e = np.concatenate([s.e for s in sessions], axis=1)
        y = np.concatenate([s.y.astype(int) for s in sessions], axis=0)
        self.w = xdawn_fit(e, y, self.n_xdawn)

    def transform(self, session: SessionData) -> np.ndarray:
        """
        What: Helper `transform`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        if self.w is None:
            raise RuntimeError("ERPXDAWNBuilder not fitted")
        x_xd = extract_xdawn_features(session.e, self.w, session.te, self.feat_win)
        return np.hstack([session.x_erp, x_xd])


class FBCSPBuilder(FeatureBuilder):
    """
    What: Feature builder `FBCSPBuilder`.
    Does: Implements fit/transform behavior for a specific feature family.
    Why: A builder abstraction allows swapping feature strategies consistently.
    """
    def __init__(self, bands: Sequence[Tuple[float, float]], n_csp: int):
        """
        What: Initializer for `FBCSPBuilder`.
        Does: Sets up runtime state, configuration, and dependencies for later methods.
        Why: Predictable initialization avoids hidden state bugs in long training/eval runs.
        """
        self.bands = list(bands)
        self.n_csp = n_csp
        self.models: List[CSP] = []
        self.fs: Optional[float] = None

    def fit(self, sessions: Sequence[SessionData]) -> None:
        """
        What: Training/selection helper `fit`.
        Does: Fits model/calibration parameters or selects best candidates from metrics.
        Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
        """
        fs_vals = np.array([s.fs for s in sessions], dtype=float)
        self.fs = float(np.median(fs_vals))
        epochs, y = concat_sessions_epochs(sessions)
        if np.unique(y).size < 2:
            raise ValueError("FBCSP needs both classes in training folds")

        self.models = []
        n_comp = min(self.n_csp, epochs.shape[1])
        for low, high in self.bands:
            xb = bandpass_epochs(epochs, self.fs, low, high)
            csp = CSP(
                n_components=n_comp,
                reg="oas",
                log=True,
                norm_trace=False,
                transform_into="average_power",
            )
            csp.fit(xb, y)
            self.models.append(csp)

    def transform(self, session: SessionData) -> np.ndarray:
        """
        What: Helper `transform`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        if not self.models or self.fs is None:
            raise RuntimeError("FBCSPBuilder not fitted")
        epochs = np.transpose(session.e, (1, 2, 0))
        feats: List[np.ndarray] = []
        for (low, high), csp in zip(self.bands, self.models):
            xb = bandpass_epochs(epochs, session.fs, low, high)
            feats.append(csp.transform(xb))
        return np.hstack(feats)


class HybridBuilder(FeatureBuilder):
    """
    What: Feature builder `HybridBuilder`.
    Does: Implements fit/transform behavior for a specific feature family.
    Why: A builder abstraction allows swapping feature strategies consistently.
    """
    def __init__(self, left: FeatureBuilder, right: FeatureBuilder):
        """
        What: Initializer for `HybridBuilder`.
        Does: Sets up runtime state, configuration, and dependencies for later methods.
        Why: Predictable initialization avoids hidden state bugs in long training/eval runs.
        """
        self.left = left
        self.right = right

    def fit(self, sessions: Sequence[SessionData]) -> None:
        """
        What: Training/selection helper `fit`.
        Does: Fits model/calibration parameters or selects best candidates from metrics.
        Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
        """
        self.left.fit(sessions)
        self.right.fit(sessions)

    def transform(self, session: SessionData) -> np.ndarray:
        """
        What: Helper `transform`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
        """
        return np.hstack([self.left.transform(session), self.right.transform(session)])


def make_builder(spec: ModelSpec, feat_win: np.ndarray) -> FeatureBuilder:
    """
    What: Builder `make_builder`.
    Does: Constructs derived objects used by fitting, scoring, or decoding.
    Why: Centralized builders keep configuration-to-implementation mapping consistent.
    """
    if spec.feature_kind == "xdawn":
        return ERPXDAWNBuilder(feat_win=feat_win, n_xdawn=spec.n_xdawn)
    if spec.feature_kind == "fbcsp":
        return FBCSPBuilder(bands=FBCSP_BANDS, n_csp=spec.n_csp)
    if spec.feature_kind == "hybrid":
        return HybridBuilder(
            ERPXDAWNBuilder(feat_win=feat_win, n_xdawn=spec.n_xdawn),
            FBCSPBuilder(bands=FBCSP_BANDS, n_csp=spec.n_csp),
        )
    raise ValueError(f"Unknown feature kind: {spec.feature_kind}")


def make_estimator(spec: ModelSpec, seed: int) -> Pipeline:
    """
    What: Builder `make_estimator`.
    Does: Constructs derived objects used by fitting, scoring, or decoding.
    Why: Centralized builders keep configuration-to-implementation mapping consistent.
    """
    steps = [("scaler", StandardScaler())]
    if spec.projector == "pca":
        steps.append(("pca", PCA(n_components=0.95, whiten=True, svd_solver="full")))
    elif spec.projector == "ica":
        # PCA pre-whitening before ICA improves numerical stability.
        steps.append(("pca_preica", PCA(n_components=0.99, whiten=True, svd_solver="full")))
        steps.append(
            (
                "ica",
                FastICA(
                    n_components=None,
                    whiten="unit-variance",
                    algorithm="parallel",
                    whiten_solver="svd",
                    random_state=seed,
                    max_iter=4000,
                    tol=5e-3,
                ),
            )
        )

    if spec.estimator == "lda":
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=spec.shrinkage)
    elif spec.estimator == "logreg":
        clf = LogisticRegression(
            C=spec.c_value,
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
        )
    else:
        raise ValueError(f"Unknown estimator: {spec.estimator}")

    steps.append(("clf", clf))
    return Pipeline(steps=steps)


def compute_model_scores(model: Pipeline, x: np.ndarray) -> np.ndarray:
    """
    What: Helper `compute_model_scores`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    if hasattr(model, "decision_function"):
        s = model.decision_function(x)
        s = np.asarray(s).reshape(-1)
        return s
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(x)[:, 1]
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))
    return model.predict(x).astype(float).reshape(-1)


def fit_affine_calibration(scores: np.ndarray, y: np.ndarray) -> ScoreCalibration:
    """
    What: Training/selection helper `fit_affine_calibration`.
    Does: Fits model/calibration parameters or selects best candidates from metrics.
    Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
    """
    pos = scores[y == 1]
    neg = scores[y == 0]
    if pos.size == 0 or neg.size == 0:
        return ScoreCalibration(kind="affine", bias=0.0, scale=1.0)
    bias = 0.5 * (float(np.median(pos)) + float(np.median(neg)))
    s = float(np.std(np.concatenate([pos, neg])))
    if s < EPS:
        s = 1.0
    return ScoreCalibration(kind="affine", bias=bias, scale=1.0 / s)


def fit_platt_calibration(scores: np.ndarray, y: np.ndarray) -> ScoreCalibration:
    """
    What: Training/selection helper `fit_platt_calibration`.
    Does: Fits model/calibration parameters or selects best candidates from metrics.
    Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
    """
    x = scores.reshape(-1, 1)
    lr = LogisticRegression(C=2.0, max_iter=1000, solver="lbfgs")
    lr.fit(x, y)
    a = float(lr.coef_[0, 0])
    b = float(lr.intercept_[0])
    return ScoreCalibration(kind="platt", platt_a=a, platt_b=b)


def apply_calibration_proba(scores: np.ndarray, cal: ScoreCalibration) -> np.ndarray:
    """
    What: Apply/merge helper `apply_calibration_proba`.
    Does: Applies transforms or merges evidence streams into a final representation.
    Why: Explicit composition points prevent silent mismatches between modalities.
    """
    s = np.asarray(scores, dtype=float).reshape(-1)
    if cal.kind == "affine":
        logits = (s - cal.bias) * cal.scale
        return stable_sigmoid(logits)
    if cal.kind == "platt":
        logits = cal.platt_a * s + cal.platt_b
        return stable_sigmoid(logits)
    return stable_sigmoid(s)


def binary_logloss(y: np.ndarray, p: np.ndarray) -> float:
    """
    What: Helper `binary_logloss`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    yb = np.asarray(y, dtype=float).reshape(-1)
    return float(-np.mean(yb * np.log(p) + (1.0 - yb) * np.log(1.0 - p)))


def fit_score_calibration(scores: np.ndarray, y: np.ndarray) -> ScoreCalibration:
    """
    What: Training/selection helper `fit_score_calibration`.
    Does: Fits model/calibration parameters or selects best candidates from metrics.
    Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
    """
    s = np.asarray(scores, dtype=float).reshape(-1)
    yb = np.asarray(y, dtype=int).reshape(-1)
    if s.size != yb.size or s.size == 0 or np.unique(yb).size < 2:
        return ScoreCalibration(kind="affine", bias=0.0, scale=1.0)
    if not USE_ADV_CALIBRATION:
        return fit_affine_calibration(s, yb)

    min_class = int(min(np.sum(yb == 0), np.sum(yb == 1)))
    candidates = ["affine", "platt"]

    n_splits = min(4, min_class)
    if n_splits < 2:
        # Too little data for safe CV model selection.
        return fit_affine_calibration(s, yb)

    builder = {
        "affine": fit_affine_calibration,
        "platt": fit_platt_calibration,
    }
    penalties = {"affine": 0.0, "platt": 0.0010}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1337)
    best_kind = "affine"
    best_loss = np.inf
    losses_by_kind: Dict[str, float] = {}

    for kind in candidates:
        losses: List[float] = []
        fit_fn = builder[kind]
        for tr, va in skf.split(s, yb):
            try:
                cal = fit_fn(s[tr], yb[tr])
                p = apply_calibration_proba(s[va], cal)
                losses.append(binary_logloss(yb[va], p))
            except Exception:
                losses = []
                break
        if not losses:
            continue
        val = float(np.mean(losses)) + penalties[kind]
        losses_by_kind[kind] = val
        if val < best_loss:
            best_loss = val
            best_kind = kind

    # Keep Platt only when it clearly beats affine on CV log-loss.
    if "affine" in losses_by_kind and "platt" in losses_by_kind:
        if losses_by_kind["platt"] > losses_by_kind["affine"] - 0.010:
            best_kind = "affine"

    try:
        return builder[best_kind](s, yb)
    except Exception:
        return fit_affine_calibration(s, yb)


def apply_score_calibration(scores: np.ndarray, cal: ScoreCalibration) -> np.ndarray:
    """
    What: Apply/merge helper `apply_score_calibration`.
    Does: Applies transforms or merges evidence streams into a final representation.
    Why: Explicit composition points prevent silent mismatches between modalities.
    """
    p = apply_calibration_proba(scores, cal)
    return prob_to_logit(p)


def combine_calibrated_scores(score_list: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """
    What: Apply/merge helper `combine_calibrated_scores`.
    Does: Applies transforms or merges evidence streams into a final representation.
    Why: Explicit composition points prevent silent mismatches between modalities.
    """
    if not score_list:
        raise ValueError("No score vectors to combine")
    if len(score_list) == 1:
        return np.asarray(score_list[0], dtype=float).copy()

    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size != len(score_list):
        w = np.ones(len(score_list), dtype=float)
    w = np.maximum(w, 0.0)
    if float(np.sum(w)) <= 0:
        w[:] = 1.0
    w /= float(np.sum(w))

    z_scores = [normalize_vec(np.asarray(s, dtype=float).reshape(-1)) for s in score_list]
    n = z_scores[0].size
    if any(v.size != n for v in z_scores):
        raise ValueError("Score vectors must have equal length for ensembling")
    stacked = np.vstack(z_scores)
    return np.sum(stacked * w[:, None], axis=0)


def decode_cb_topk(
    sess: SessionData,
    scores: np.ndarray,
    k: int,
    decode_cfg: DecodeConfig,
    single_char_only: bool = True,
    lm: Optional[CharLanguageModel] = None,
    ranker: Optional[Pipeline] = None,
) -> DecodeResult:
    """
    What: Decoder helper `decode_cb_topk`.
    Does: Converts trial-level evidence into symbol/word predictions.
    Why: Isolated decoding logic makes accuracy/speed tradeoffs easier to tune.
    """
    raw_symbols = [extract_symbol(v) for v in sess.char_vars]
    char_symbols = [normalize_symbol_for_text(s) for s in raw_symbols]
    symbol_cats = np.array([symbol_category(s) for s in raw_symbols], dtype=object)
    decode_mask = np.array([is_decodable_symbol(s, single_char_only) for s in raw_symbols], dtype=bool)
    decode_pool = np.flatnonzero(decode_mask)
    if decode_pool.size == 0:
        decode_pool = np.arange(len(sess.char_vars), dtype=int)
        decode_mask = np.ones(len(sess.char_vars), dtype=bool)
    k_eff = min(k, decode_pool.size)

    new_sel = np.concatenate([[True], np.diff(sess.curr_tgt_on) != 0])
    sel_id = np.cumsum(new_sel) - 1
    n_sel = int(sel_id.max()) + 1 if sel_id.size else 0

    pred1_idx: List[int] = []
    pred_top_idx: List[List[int]] = []
    true_idx_list: List[int] = []
    sel_cache: List[Dict[str, np.ndarray]] = []
    cat_mass = {"letter": 0.0, "digit": 0.0, "other": 0.0}
    beam_emissions: List[np.ndarray] = []

    for s in range(n_sel):
        idx = sel_id == s
        scr = scores[idx].astype(float).copy()
        y_sel = sess.y[idx]
        ons = sess.stim_on[idx]

        if decode_cfg.zscore:
            scr = (scr - float(np.mean(scr))) / max(float(np.std(scr)), EPS)

        acc = np.zeros(len(sess.char_vars), dtype=float)
        ll = np.zeros(len(sess.char_vars), dtype=float)
        shown_count = np.zeros(len(sess.char_vars), dtype=float)
        score_hits = np.zeros(len(sess.char_vars), dtype=float)
        score_hits_full = np.zeros(len(sess.char_vars), dtype=float)
        target_hits_full = np.zeros(len(sess.char_vars), dtype=float)

        for i in range(scr.size):
            shown = np.flatnonzero(sess.char_mat[int(ons[i]), :] > 0)
            if shown.size == 0:
                continue
            if scr[i] > 0:
                score_hits_full[shown] += 1.0
            if y_sel[i]:
                target_hits_full[shown] += 1.0

        stop_at = scr.size
        min_stop = max(3, int(math.ceil(decode_cfg.min_flash_fraction * max(scr.size, 1))))

        for i in range(scr.size):
            shown = np.flatnonzero(sess.char_mat[int(ons[i]), :] > 0)
            if shown.size == 0:
                continue
            acc[shown] += scr[i]
            shown_count[shown] += 1.0
            if scr[i] > 0:
                score_hits[shown] += 1.0
            p = float(np.clip(stable_sigmoid(scr[i]), 1e-6, 1.0 - 1e-6))
            logp = math.log(p)
            logq = math.log(1.0 - p)
            ll += logq
            ll[shown] += logp - logq

            if decode_cfg.adaptive_stop and (i + 1) >= min_stop and (i + 1) < scr.size:
                if decode_cfg.probabilistic:
                    cand_now = (
                        decode_cfg.llr_weight * normalize_vec(ll[decode_pool])
                        + (1.0 - decode_cfg.llr_weight) * normalize_vec(acc[decode_pool])
                    )
                else:
                    cand_now = acc[decode_pool].copy()
                    if decode_cfg.flash_norm:
                        c_show = np.maximum(shown_count[decode_pool], 1.0)
                        cand_now = cand_now / c_show
                if cand_now.size >= 2:
                    order = np.argsort(cand_now)[::-1]
                    top1 = float(cand_now[order[0]])
                    top2 = float(cand_now[order[1]])
                    margin_abs = top1 - top2
                    margin_z = margin_abs / max(float(np.std(cand_now)), EPS)
                    if margin_z >= decode_cfg.conf_margin_z and margin_abs >= decode_cfg.conf_margin_abs:
                        stop_at = i + 1
                        break

        if stop_at < scr.size:
            shown_count *= 0.0
            score_hits *= 0.0
            acc *= 0.0
            ll *= 0.0
            for i in range(stop_at):
                shown = np.flatnonzero(sess.char_mat[int(ons[i]), :] > 0)
                if shown.size == 0:
                    continue
                acc[shown] += scr[i]
                shown_count[shown] += 1.0
                if scr[i] > 0:
                    score_hits[shown] += 1.0
                p = float(np.clip(stable_sigmoid(scr[i]), 1e-6, 1.0 - 1e-6))
                logp = math.log(p)
                logq = math.log(1.0 - p)
                ll += logq
                ll[shown] += logp - logq

        if decode_cfg.flash_norm:
            acc = acc / np.maximum(shown_count, 1.0)

        sel_cache.append(
            {
                "acc": acc,
                "ll": ll,
                "score_hits": score_hits,
                "target_hits_full": target_hits_full,
                "score_hits_full": score_hits_full,
                "shown_count": shown_count,
                "y_sel": y_sel.astype(bool),
                "ons": ons.astype(int),
                "stop_at": np.array([stop_at], dtype=int),
            }
        )

        if decode_cfg.category_prior:
            if decode_cfg.probabilistic:
                pool_score = (
                    decode_cfg.llr_weight * normalize_vec(ll[decode_pool])
                    + (1.0 - decode_cfg.llr_weight) * normalize_vec(acc[decode_pool])
                )
            else:
                pool_score = acc[decode_pool]
            tau = max(float(np.std(pool_score)), 0.5)
            logits = pool_score / tau
            logits -= float(np.max(logits))
            probs = np.exp(logits)
            probs /= max(float(np.sum(probs)), EPS)
            pool_cats = symbol_cats[decode_pool]
            for cat in ("letter", "digit", "other"):
                cat_mass[cat] += float(np.sum(probs[pool_cats == cat]))

    dominant_category: Optional[str] = None
    if decode_cfg.category_prior:
        total = cat_mass["letter"] + cat_mass["digit"] + cat_mass["other"]
        if total > 0:
            dom = max(cat_mass, key=cat_mass.get)
            dominance = cat_mass[dom] / total
            if dom in ("letter", "digit") and dominance >= 0.55:
                dominant_category = dom

    for c in sel_cache:
        acc = c["acc"].astype(float).copy()
        ll = c["ll"].astype(float).copy()
        score_hits = c["score_hits"]
        target_hits_full = c["target_hits_full"]
        score_hits_full = c["score_hits_full"]
        y_sel = c["y_sel"]
        ons = c["ons"]
        shown_count = c["shown_count"] if "shown_count" in c else np.zeros_like(acc)

        pool_score = np.zeros(decode_pool.size, dtype=float)
        full_score = np.zeros(len(sess.char_vars), dtype=float)

        if ranker is not None:
            feats, pool = build_candidate_feature_matrix(
                acc=acc,
                score_hits=score_hits,
                shown_count=shown_count,
                symbol_cats=symbol_cats,
                decode_pool=decode_pool,
            )
            prob = ranker.predict_proba(feats)[:, 1]
            prob = np.clip(prob, 1e-6, 1.0 - 1e-6)
            rank_scores = np.log(prob / (1.0 - prob))
            if dominant_category is not None and decode_cfg.category_penalty > 0:
                mask_dom = symbol_cats[pool] != dominant_category
                if np.any(mask_dom):
                    rank_scores[mask_dom] -= decode_cfg.category_penalty * max(float(np.std(rank_scores)), 1.0)
            ord_idx = pool[np.argsort(rank_scores)[::-1]]
            full_score[pool] = rank_scores
            beam_emissions.append(normalize_vec(rank_scores))
        else:
            if decode_cfg.probabilistic:
                pool_score = (
                    decode_cfg.llr_weight * normalize_vec(ll[decode_pool])
                    + (1.0 - decode_cfg.llr_weight) * normalize_vec(acc[decode_pool])
                )
            else:
                pool_score = acc[decode_pool].astype(float).copy()

            if dominant_category is not None and decode_cfg.category_penalty > 0:
                mask_dom = symbol_cats[decode_pool] != dominant_category
                if np.any(mask_dom):
                    pool_score[mask_dom] -= decode_cfg.category_penalty * max(float(np.std(pool_score)), 1.0)

            ord_idx = decode_pool[np.argsort(pool_score)[::-1]]
            full_score[decode_pool] = pool_score
            beam_emissions.append(normalize_vec(pool_score))
        top_idx = ord_idx[:k_eff]

        if decode_cfg.top1_by_hits and top_idx.size > 0:
            a = normalize_vec(full_score[top_idx])
            h = normalize_vec(score_hits[top_idx])
            mix = a + decode_cfg.hit_weight * h
            pred_idx = top_idx[int(np.argmax(mix))]
        else:
            pred_idx = int(top_idx[0]) if top_idx.size > 0 else int(np.argmax(acc))

        true_idx = resolve_true_index(
            sess=sess,
            ons=ons,
            y_sel=y_sel,
            target_hits=target_hits_full,
            score_hits=score_hits_full,
            decode_mask=decode_mask,
            decode_pool=decode_pool,
        )

        pred1_idx.append(int(pred_idx))
        pred_top_idx.append([int(i) for i in top_idx])
        true_idx_list.append(int(true_idx))

    if not pred1_idx:
        return DecodeResult(0.0, 0.0, 0.0, [], [], [])

    if decode_cfg.use_beam and beam_emissions:
        beam_idx = beam_decode_indices(
            emissions=beam_emissions,
            decode_pool=decode_pool,
            symbols=char_symbols,
            lm=lm,
            beam_width=decode_cfg.beam_width,
            lm_weight=decode_cfg.lm_weight,
        )
        if len(beam_idx) == len(pred1_idx):
            pred1_idx = [int(i) for i in beam_idx]

    if decode_cfg.mode_filter:
        n_letter = sum(1 for i in pred1_idx if symbol_cats[i] == "letter")
        n_digit = sum(1 for i in pred1_idx if symbol_cats[i] == "digit")
        dominant_mode: Optional[str] = None
        if n_letter >= n_digit + 2:
            dominant_mode = "letter"
        elif n_digit >= n_letter + 2:
            dominant_mode = "digit"
        if dominant_mode is not None:
            for si, idx_now in enumerate(pred1_idx):
                if symbol_cats[idx_now] == dominant_mode:
                    continue
                for cand in pred_top_idx[si]:
                    if symbol_cats[cand] == dominant_mode:
                        pred1_idx[si] = int(cand)
                        break

    pred1 = [char_symbols[i] for i in pred1_idx]
    pred_top = [[char_symbols[i] for i in row] for row in pred_top_idx]
    true_chars = [char_symbols[i] for i in true_idx_list]

    acc1 = float(np.mean([p == t for p, t in zip(pred1, true_chars)]))
    acc_topk = float(
        np.mean([t in row for t, row in zip(true_chars, pred_top)]) if pred_top else 0.0
    )
    sim_pct = text_similarity_percent("".join(pred1), "".join(true_chars))
    return DecodeResult(acc1=acc1, acc_topk=acc_topk, sim_pct=sim_pct, pred1=pred1, pred_topk=pred_top, true_chars=true_chars)


def build_decode_configs(
    include_advanced: bool = False,
    include_ranker: bool = False,
    include_experimental: bool = False,
) -> List[DecodeConfig]:
    # Stable baseline decode set (kept as default).
    """
    What: Builder `build_decode_configs`.
    Does: Constructs derived objects used by fitting, scoring, or decoding.
    Why: Centralized builders keep configuration-to-implementation mapping consistent.
    """
    base = [
        DecodeConfig(name="raw"),
        DecodeConfig(name="z", zscore=True),
        DecodeConfig(name="z_flash", zscore=True, flash_norm=True),
        DecodeConfig(name="raw_top1_hits_b05", top1_by_hits=True, hit_weight=0.5),
        DecodeConfig(name="raw_top1_hits_b10", top1_by_hits=True, hit_weight=1.0),
        DecodeConfig(name="z_top1_hits_b05", zscore=True, top1_by_hits=True, hit_weight=0.5),
        DecodeConfig(name="raw_top1_hits_b10_mode", top1_by_hits=True, hit_weight=1.0, mode_filter=True),
        DecodeConfig(name="z_top1_hits_b05_mode", zscore=True, top1_by_hits=True, hit_weight=0.5, mode_filter=True),
        DecodeConfig(
            name="raw_top1_hits_b10_mode_beam",
            top1_by_hits=True,
            hit_weight=1.0,
            mode_filter=True,
            use_beam=True,
            beam_width=10,
            lm_weight=0.35,
        ),
        DecodeConfig(
            name="z_top1_hits_b05_mode_beam",
            zscore=True,
            top1_by_hits=True,
            hit_weight=0.5,
            mode_filter=True,
            use_beam=True,
            beam_width=10,
            lm_weight=0.30,
        ),
    ]
    # New probabilistic/adaptive decoders (opt-in to avoid default instability).
    experimental = [
        DecodeConfig(name="prob_raw", probabilistic=True, llr_weight=1.0),
        DecodeConfig(name="prob_mix08", probabilistic=True, llr_weight=0.8),
        DecodeConfig(name="prob_z_mode", zscore=True, probabilistic=True, llr_weight=1.0, mode_filter=True),
        DecodeConfig(
            name="prob_z_mode_beam",
            zscore=True,
            probabilistic=True,
            llr_weight=1.0,
            mode_filter=True,
            use_beam=True,
            beam_width=10,
            lm_weight=0.35,
        ),
        DecodeConfig(
            name="prob_z_mode_adapt",
            zscore=True,
            probabilistic=True,
            llr_weight=1.0,
            mode_filter=True,
            adaptive_stop=True,
            min_flash_fraction=0.60,
            conf_margin_z=1.20,
        ),
        DecodeConfig(
            name="prob_z_mix_adapt",
            zscore=True,
            probabilistic=True,
            llr_weight=0.8,
            adaptive_stop=True,
            min_flash_fraction=0.55,
            conf_margin_z=1.10,
        ),
        DecodeConfig(
            name="prob_z_catp05",
            zscore=True,
            probabilistic=True,
            llr_weight=1.0,
            category_prior=True,
            category_penalty=0.5,
        ),
        DecodeConfig(
            name="prob_z_mode_catp08_beam",
            zscore=True,
            probabilistic=True,
            llr_weight=1.0,
            mode_filter=True,
            category_prior=True,
            category_penalty=0.8,
            use_beam=True,
            beam_width=12,
            lm_weight=0.30,
        ),
        DecodeConfig(
            name="prob_z_mode_catp08_adapt",
            zscore=True,
            probabilistic=True,
            llr_weight=1.0,
            mode_filter=True,
            category_prior=True,
            category_penalty=0.8,
            adaptive_stop=True,
            min_flash_fraction=0.55,
            conf_margin_z=1.15,
        ),
    ]
    ranker = [
        DecodeConfig(name="ranker_raw", use_ranker=True),
        DecodeConfig(name="ranker_z_mode", zscore=True, mode_filter=True, use_ranker=True),
        DecodeConfig(
            name="ranker_z_mode_beam",
            zscore=True,
            mode_filter=True,
            use_ranker=True,
            use_beam=True,
            beam_width=12,
            lm_weight=0.30,
        ),
    ]
    out = list(base)
    if include_experimental:
        out.extend(experimental)
    if not include_advanced:
        return out + (ranker if include_ranker else [])
    advanced = [
        DecodeConfig(
            name="raw_top1_hits_b10_catp05",
            top1_by_hits=True,
            hit_weight=1.0,
            category_prior=True,
            category_penalty=0.5,
        ),
        DecodeConfig(
            name="raw_top1_hits_b10_catp10",
            top1_by_hits=True,
            hit_weight=1.0,
            category_prior=True,
            category_penalty=1.0,
        ),
        DecodeConfig(
            name="z_top1_hits_b05_catp05",
            zscore=True,
            top1_by_hits=True,
            hit_weight=0.5,
            category_prior=True,
            category_penalty=0.5,
        ),
        DecodeConfig(
            name="z_flash_catp08",
            zscore=True,
            flash_norm=True,
            category_prior=True,
            category_penalty=0.8,
        ),
        DecodeConfig(
            name="z_top1_hits_b05_catp05_beam",
            zscore=True,
            top1_by_hits=True,
            hit_weight=0.5,
            category_prior=True,
            category_penalty=0.5,
            use_beam=True,
            beam_width=12,
            lm_weight=0.30,
        ),
    ]
    return out + advanced + (ranker if include_ranker else [])


def build_model_grid(fast: bool) -> List[ModelSpec]:
    """
    What: Builder `build_model_grid`.
    Does: Constructs derived objects used by fitting, scoring, or decoding.
    Why: Centralized builders keep configuration-to-implementation mapping consistent.
    """
    specs: List[ModelSpec] = []
    # Widened xDAWN sweep. Prior cap of 3 was arbitrary; with 2 channels the
    # effective cap is 2 but more channels (Cyton 8) benefit from 4-6 comps.
    xdawn_comps = [1, 2, 3] if fast else [1, 2, 3, 4, 5, 6]
    lda_shrink = [0.0, 0.05, 0.10, "auto"] if fast else [0.0, 0.02, 0.05, 0.10, 0.20, "auto"]

    for nx in xdawn_comps:
        for sh in lda_shrink:
            specs.append(
                ModelSpec(
                    name=f"xdawn{nx}_lda_sh{sh}",
                    feature_kind="xdawn",
                    n_xdawn=nx,
                    estimator="lda",
                    shrinkage=sh,
                )
            )
        specs.append(
            ModelSpec(
                name=f"xdawn{nx}_pca_lda",
                feature_kind="xdawn",
                n_xdawn=nx,
                projector="pca",
                estimator="lda",
                shrinkage="auto",
            )
        )
        specs.append(
            ModelSpec(
                name=f"xdawn{nx}_ica_logreg",
                feature_kind="xdawn",
                n_xdawn=nx,
                projector="ica",
                estimator="logreg",
                c_value=1.0,
            )
        )

    for ncsp in ([2] if fast else [2, 4]):
        specs.append(
            ModelSpec(
                name=f"fbcsp{ncsp}_logreg",
                feature_kind="fbcsp",
                n_csp=ncsp,
                estimator="logreg",
                c_value=1.5,
            )
        )
        specs.append(
            ModelSpec(
                name=f"hybrid_x2_csp{ncsp}_pca_lda",
                feature_kind="hybrid",
                n_xdawn=2,
                n_csp=ncsp,
                projector="pca",
                estimator="lda",
                shrinkage="auto",
            )
        )
    return specs


def objective_from_metrics(acc1: np.ndarray, acck: np.ndarray, sim: np.ndarray) -> InnerStats:
    """
    What: Scoring helper `objective_from_metrics`.
    Does: Computes objective/evidence values used to compare model/decoder choices.
    Why: Unified scoring logic ensures consistent ranking across folds.
    """
    mean1 = float(np.mean(acc1))
    meank = float(np.mean(acck))
    meansim = float(np.mean(sim))
    std1 = float(np.std(acc1))
    min1 = float(np.min(acc1))

    objective = (
        0.55 * mean1
        + 0.25 * meank
        + 0.20 * (meansim / 100.0)
        - 0.15 * std1
        + 0.10 * min1
    )
    return InnerStats(mean1=mean1, meank=meank, meansim=meansim, std1=std1, min1=min1, objective=objective)


def format_selection_model(selection: BestSelection) -> str:
    """
    What: Reporting helper `format_selection_model`.
    Does: Formats, prints, or persists evaluation outputs for inspection.
    Why: Stable reporting keeps experiments comparable over time.
    """
    if selection.model is not None:
        return selection.model.name
    models = selection.ensemble_models or []
    weights = selection.ensemble_weights
    if not models:
        return "ensemble"
    if weights is None or len(weights) != len(models):
        return "ensemble[" + " + ".join(m.name for m in models) + "]"
    parts = [f"{m.name}:{float(w):.2f}" for m, w in zip(models, weights)]
    return "ensemble[" + " + ".join(parts) + "]"


def select_best_ensemble_inner(
    spec_fold_outputs: Dict[str, List[Tuple[SessionData, np.ndarray, Optional[CharLanguageModel]]]],
    spec_lookup: Dict[str, ModelSpec],
    spec_effective: Dict[str, float],
    decode_cfgs: Sequence[DecodeConfig],
    top_k: int,
    single_char_only: bool,
) -> Optional[BestSelection]:
    """
    What: Training/selection helper `select_best_ensemble_inner`.
    Does: Fits model/calibration parameters or selects best candidates from metrics.
    Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
    """
    if len(spec_effective) < 2:
        return None

    ranked = sorted(spec_effective.items(), key=lambda kv: kv[1], reverse=True)
    top_specs = [
        name
        for name, _ in ranked[:6]
        if name in spec_fold_outputs and spec_lookup[name].projector != "ica"
    ]
    if len(top_specs) < 2:
        return None

    n_sess = len(spec_fold_outputs[top_specs[0]])
    best: Optional[BestSelection] = None
    best_eff = -np.inf

    for size in (2, 3):
        if len(top_specs) < size:
            continue
        for combo in combinations(top_specs, size):
            raw_w = np.array([max(float(spec_effective[name]), 0.05) for name in combo], dtype=float)
            raw_w /= float(np.sum(raw_w))
            combo_penalty = 0.05 * float(size - 1)

            for dec in decode_cfgs:
                acc1 = np.zeros(n_sess, dtype=float)
                acck = np.zeros(n_sess, dtype=float)
                sim = np.zeros(n_sess, dtype=float)

                for i in range(n_sess):
                    sess_i = spec_fold_outputs[combo[0]][i][0]
                    lm_i = spec_fold_outputs[combo[0]][i][2]
                    fold_scores = [spec_fold_outputs[name][i][1] for name in combo]
                    ens_scores = combine_calibrated_scores(fold_scores, raw_w)

                    ranker_fold: Optional[Pipeline] = None
                    if dec.use_ranker:
                        train_pairs: List[Tuple[SessionData, np.ndarray]] = []
                        for j in range(n_sess):
                            if j == i:
                                continue
                            sess_j = spec_fold_outputs[combo[0]][j][0]
                            scores_j = [spec_fold_outputs[name][j][1] for name in combo]
                            ens_j = combine_calibrated_scores(scores_j, raw_w)
                            train_pairs.append((sess_j, ens_j))
                        ranker_fold = fit_candidate_ranker(
                            train_pairs=train_pairs,
                            decode_cfg=dec,
                            single_char_only=single_char_only,
                        )

                    out = decode_cb_topk(
                        sess=sess_i,
                        scores=ens_scores,
                        k=top_k,
                        decode_cfg=dec,
                        single_char_only=single_char_only,
                        lm=lm_i,
                        ranker=ranker_fold,
                    )
                    acc1[i] = out.acc1
                    acck[i] = out.acc_topk
                    sim[i] = out.sim_pct

                stats = objective_from_metrics(acc1, acck, sim)
                eff = stats.objective - combo_penalty
                if best is None or eff > best_eff:
                    best = BestSelection(
                        model=None,
                        decode=dec,
                        stats=stats,
                        ensemble_models=[spec_lookup[name] for name in combo],
                        ensemble_weights=raw_w.copy(),
                    )
                    best_eff = eff

    return best


def select_best_inner(
    train_sessions: Sequence[SessionData],
    model_specs: Sequence[ModelSpec],
    decode_cfgs: Sequence[DecodeConfig],
    top_k: int,
    seed: int,
    single_char_only: bool,
    enable_ensemble: bool,
) -> BestSelection:
    """
    What: Training/selection helper `select_best_inner`.
    Does: Fits model/calibration parameters or selects best candidates from metrics.
    Why: Explicit training/selection helpers keep evaluation reproducible and auditable.
    """
    n_sess = len(train_sessions)
    if n_sess < 2:
        raise ValueError("Need at least 2 sessions for inner LOSO")

    best_single: Optional[BestSelection] = None
    best_single_eff = -np.inf
    spec_fold_outputs: Dict[str, List[Tuple[SessionData, np.ndarray, Optional[CharLanguageModel]]]] = {}
    spec_lookup: Dict[str, ModelSpec] = {}
    spec_effective: Dict[str, float] = {}

    for mi, spec in enumerate(model_specs):
        fold_outputs: List[Tuple[SessionData, np.ndarray, Optional[CharLanguageModel]]] = []
        spec_failed = False

        for hold in range(n_sess):
            idx_tr = [i for i in range(n_sess) if i != hold]
            tr_sess = [train_sessions[i] for i in idx_tr]
            va_sess = train_sessions[hold]
            lm_fold = build_char_lm(tr_sess, single_char_only=single_char_only)

            try:
                builder = make_builder(spec, FEATURE_WINDOWS)
                builder.fit(tr_sess)
                x_tr, y_tr = builder.transform_many(tr_sess)
                x_va = builder.transform(va_sess)

                model = make_estimator(spec, seed=seed + mi + hold)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", category=ConvergenceWarning)
                    model.fit(x_tr, y_tr)
                if spec.projector == "ica":
                    for w in caught:
                        if issubclass(w.category, ConvergenceWarning):
                            msg = str(w.message).lower()
                            if "fastica" in msg or "did not converge" in msg:
                                raise RuntimeError("FastICA non-convergence")
                tr_scores = compute_model_scores(model, x_tr)
                cal = fit_score_calibration(tr_scores, y_tr)
                va_scores = apply_score_calibration(compute_model_scores(model, x_va), cal)
            except Exception as exc:
                spec_failed = True
                if "non-convergence" not in str(exc).lower():
                    warnings.warn(f"Inner-CV: skipped spec {spec.name} on fold {hold} ({exc})")
                break

            fold_outputs.append((va_sess, va_scores, lm_fold))

        if spec_failed or len(fold_outputs) != n_sess:
            continue

        spec_fold_outputs[spec.name] = fold_outputs
        spec_lookup[spec.name] = spec
        spec_effective[spec.name] = -np.inf

        for dec in decode_cfgs:
            acc1 = np.zeros(n_sess, dtype=float)
            acck = np.zeros(n_sess, dtype=float)
            sim = np.zeros(n_sess, dtype=float)
            for i, (sess, scores, lm_fold) in enumerate(fold_outputs):
                ranker_fold: Optional[Pipeline] = None
                if dec.use_ranker:
                    train_pairs = [
                        (fold_outputs[j][0], fold_outputs[j][1])
                        for j in range(n_sess)
                        if j != i
                    ]
                    ranker_fold = fit_candidate_ranker(
                        train_pairs=train_pairs,
                        decode_cfg=dec,
                        single_char_only=single_char_only,
                    )
                out = decode_cb_topk(
                    sess=sess,
                    scores=scores,
                    k=top_k,
                    decode_cfg=dec,
                    single_char_only=single_char_only,
                    lm=lm_fold,
                    ranker=ranker_fold,
                )
                acc1[i] = out.acc1
                acck[i] = out.acc_topk
                sim[i] = out.sim_pct

            stats = objective_from_metrics(acc1, acck, sim)
            cand = BestSelection(model=spec, decode=dec, stats=stats)
            eff = cand.stats.objective - complexity_penalty(spec, dec)
            spec_effective[spec.name] = max(spec_effective[spec.name], eff)
            if best_single is None or eff > best_single_eff:
                best_single = cand
                best_single_eff = eff

    if best_single is None:
        raise RuntimeError("Inner selection failed: no valid model/decode candidate")

    if not enable_ensemble:
        return best_single

    best_ensemble = select_best_ensemble_inner(
        spec_fold_outputs=spec_fold_outputs,
        spec_lookup=spec_lookup,
        spec_effective=spec_effective,
        decode_cfgs=decode_cfgs,
        top_k=top_k,
        single_char_only=single_char_only,
    )
    if best_ensemble is None:
        return best_single

    ens_size = len(best_ensemble.ensemble_models or [])
    ens_eff = best_ensemble.stats.objective - 0.05 * float(max(ens_size - 1, 0))
    if ens_eff > best_single_eff + 0.020:
        return best_ensemble
    return best_single


def run_outer_fold(
    sessions: Sequence[SessionData],
    hold: int,
    model_specs: Sequence[ModelSpec],
    decode_cfgs: Sequence[DecodeConfig],
    top_k: int,
    seed: int,
    single_char_only: bool,
    enable_ensemble: bool,
    use_adv_calibration: bool,
    mode_name: str,
) -> Dict[str, object]:
    """
    What: Pipeline entry helper `run_outer_fold`.
    Does: Runs a full evaluation stage from data through decoding and metrics.
    Why: Central orchestration functions define the canonical experiment procedure.
    """
    global USE_ADV_CALIBRATION
    prev_cal = USE_ADV_CALIBRATION
    USE_ADV_CALIBRATION = use_adv_calibration
    try:
        test_sess = sessions[hold]
        tr_sess = [sessions[i] for i in range(len(sessions)) if i != hold]
        lm_outer = build_char_lm(tr_sess, single_char_only=single_char_only)

        best = select_best_inner(
            train_sessions=tr_sess,
            model_specs=model_specs,
            decode_cfgs=decode_cfgs,
            top_k=top_k,
            seed=seed + hold * 100,
            single_char_only=single_char_only,
            enable_ensemble=enable_ensemble,
        )
        te_scores: np.ndarray
        ranker_outer: Optional[Pipeline] = None
        model_label = format_selection_model(best)

        if best.model is not None:
            builder = make_builder(best.model, FEATURE_WINDOWS)
            builder.fit(tr_sess)
            x_tr, y_tr = builder.transform_many(tr_sess)
            x_te = builder.transform(test_sess)

            model = make_estimator(best.model, seed=seed + 900 + hold)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", category=ConvergenceWarning)
                model.fit(x_tr, y_tr)
            if best.model.projector == "ica":
                for w in caught:
                    if issubclass(w.category, ConvergenceWarning):
                        msg = str(w.message).lower()
                        if "fastica" in msg or "did not converge" in msg:
                            raise RuntimeError(f"Outer model failed due to ICA non-convergence: {best.model.name}")

            tr_scores = compute_model_scores(model, x_tr)
            cal = fit_score_calibration(tr_scores, y_tr)
            te_scores = apply_score_calibration(compute_model_scores(model, x_te), cal)

            if best.decode.use_ranker:
                train_pairs: List[Tuple[SessionData, np.ndarray]] = []
                for sess_tr in tr_sess:
                    x_s = builder.transform(sess_tr)
                    s_s = apply_score_calibration(compute_model_scores(model, x_s), cal)
                    train_pairs.append((sess_tr, s_s))
                ranker_outer = fit_candidate_ranker(
                    train_pairs=train_pairs,
                    decode_cfg=best.decode,
                    single_char_only=single_char_only,
                )
        else:
            ens_models = best.ensemble_models or []
            if not ens_models:
                raise RuntimeError("Selected ensemble has no models")
            raw_w = np.asarray(best.ensemble_weights, dtype=float) if best.ensemble_weights is not None else np.ones(len(ens_models), dtype=float)
            if raw_w.size != len(ens_models):
                raw_w = np.ones(len(ens_models), dtype=float)
            raw_w = np.maximum(raw_w, 0.0)
            if float(np.sum(raw_w)) <= 0:
                raw_w[:] = 1.0
            raw_w /= float(np.sum(raw_w))

            te_parts: List[np.ndarray] = []
            tr_parts: List[List[np.ndarray]] = [[] for _ in tr_sess]
            used_models: List[ModelSpec] = []
            used_weights: List[float] = []

            for ei, (spec, w0) in enumerate(zip(ens_models, raw_w)):
                builder = make_builder(spec, FEATURE_WINDOWS)
                builder.fit(tr_sess)
                x_tr, y_tr = builder.transform_many(tr_sess)
                x_te = builder.transform(test_sess)
                model = make_estimator(spec, seed=seed + 900 + hold * 100 + ei)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", category=ConvergenceWarning)
                    model.fit(x_tr, y_tr)
                if spec.projector == "ica":
                    bad = False
                    for w in caught:
                        if issubclass(w.category, ConvergenceWarning):
                            msg = str(w.message).lower()
                            if "fastica" in msg or "did not converge" in msg:
                                bad = True
                                break
                    if bad:
                        warnings.warn(f"Outer ensemble dropped ICA member due to non-convergence: {spec.name}")
                        continue

                tr_scores = compute_model_scores(model, x_tr)
                cal = fit_score_calibration(tr_scores, y_tr)
                te_parts.append(apply_score_calibration(compute_model_scores(model, x_te), cal))
                for si, sess_tr in enumerate(tr_sess):
                    x_s = builder.transform(sess_tr)
                    tr_parts[si].append(apply_score_calibration(compute_model_scores(model, x_s), cal))
                used_models.append(spec)
                used_weights.append(float(w0))

            if not te_parts:
                raise RuntimeError("Outer ensemble failed: no usable model members")

            w_use = np.asarray(used_weights, dtype=float)
            w_use = np.maximum(w_use, 0.0)
            if float(np.sum(w_use)) <= 0:
                w_use[:] = 1.0
            w_use /= float(np.sum(w_use))
            te_scores = combine_calibrated_scores(te_parts, w_use)

            model_label = "ensemble[" + " + ".join(
                f"{m.name}:{float(w):.2f}" for m, w in zip(used_models, w_use)
            ) + "]"

            if best.decode.use_ranker:
                train_pairs = []
                for sess_tr, part_scores in zip(tr_sess, tr_parts):
                    if not part_scores:
                        continue
                    s_ens = combine_calibrated_scores(part_scores, w_use)
                    train_pairs.append((sess_tr, s_ens))
                ranker_outer = fit_candidate_ranker(
                    train_pairs=train_pairs,
                    decode_cfg=best.decode,
                    single_char_only=single_char_only,
                )

        decoded = decode_cb_topk(
            test_sess,
            te_scores,
            top_k,
            best.decode,
            single_char_only=single_char_only,
            lm=lm_outer,
            ranker=ranker_outer,
        )
        raw_pred_chars = [str(ch) for ch in decoded.pred1]
        pred_chars = list(raw_pred_chars)
        pred_chars_after_local = list(raw_pred_chars)
        pred_chars_after_candidate = list(raw_pred_chars)
        char_refinement_applied = False
        candidate_refinement_applied = False
        raw_lm_score = score_text_with_char_lm(raw_pred_chars, lm_outer)
        ref_lm_score = score_text_with_char_lm(pred_chars, lm_outer)
        char_refine_debug: List[Dict[str, object]] = []
        char_llm_error = ""
        candidate_texts: List[str] = []
        local_llm_candidate_text = ""
        local_llm_error = ""
        if USE_CHAR_TOPK_REFINEMENT and decoded.pred_topk:
            try:
                refined_chars, char_refine_debug = refine_pred_from_topk_with_local_llm(decoded.pred_topk, lm=lm_outer)
                char_llm_error = str(llm_char_get_last_error() or "")
                llm_changed_any = any(
                    (not bool(step.get("llm_same_as_eeg", True)))
                    for step in char_refine_debug
                    if isinstance(step, dict)
                )
                if len(refined_chars) == len(pred_chars):
                    ref_lm_score = score_text_with_char_lm(refined_chars, lm_outer)

                    raw_non_alnum = sum(1 for ch in raw_pred_chars if (not ch.isalnum()) and ch != " ")
                    ref_non_alnum = sum(1 for ch in refined_chars if (not ch.isalnum()) and ch != " ")

                    # Accept local-LLM refinement only when it improves language
                    # plausibility and does not inject much noisier symbols.
                    if (
                        llm_changed_any
                        and (ref_lm_score >= raw_lm_score + 0.15)
                        and (ref_non_alnum <= raw_non_alnum + 1)
                    ):
                        pred_chars_after_local = list(refined_chars)
                        if ALLOW_LOCAL_PRELLM_MUTATION:
                            pred_chars = list(refined_chars)
                            char_refinement_applied = True
                            ref_lm_score = score_text_with_char_lm(pred_chars, lm_outer)

                candidate_texts = build_text_candidates_from_topk(
                    pred_topk=decoded.pred_topk,
                    base_text="".join(pred_chars),
                    refine_debug=char_refine_debug,
                    lm=lm_outer,
                    max_branch=5,
                    beam_width=256,
                    max_candidates=12,
                )

                if candidate_texts:
                    try:
                        local_llm_candidate_text = str(llm_char_choose_text(candidate_texts, history="".join(pred_chars)))
                    except Exception:
                        local_llm_candidate_text = str(candidate_texts[0])
                    if local_llm_candidate_text not in candidate_texts:
                        local_llm_candidate_text = str(candidate_texts[0])
                    local_llm_error = str(llm_char_get_last_error() or "")

                    cand_best = str(candidate_texts[0])
                    if len(cand_best) == len(pred_chars):
                        cand_chars = [str(ch) for ch in cand_best]
                        cand_lm_score = score_text_with_char_lm(cand_chars, lm_outer)
                        pred_lm_score = score_text_with_char_lm(pred_chars, lm_outer)
                        pred_non_alnum = sum(1 for ch in pred_chars if (not ch.isalnum()) and ch != " ")
                        cand_non_alnum = sum(1 for ch in cand_chars if (not ch.isalnum()) and ch != " ")
                        if (cand_lm_score >= pred_lm_score + 0.10) and (cand_non_alnum <= pred_non_alnum + 1):
                            pred_chars_after_candidate = list(cand_chars)
                            if ALLOW_LOCAL_PRELLM_MUTATION:
                                pred_chars = list(cand_chars)
                                candidate_refinement_applied = True
                                ref_lm_score = cand_lm_score

                    if local_llm_candidate_text and len(local_llm_candidate_text) == len(pred_chars):
                        cand_chars = [str(ch) for ch in local_llm_candidate_text]
                        cand_lm_score = score_text_with_char_lm(cand_chars, lm_outer)
                        pred_lm_score = score_text_with_char_lm(pred_chars, lm_outer)
                        pred_non_alnum = sum(1 for ch in pred_chars if (not ch.isalnum()) and ch != " ")
                        cand_non_alnum = sum(1 for ch in cand_chars if (not ch.isalnum()) and ch != " ")
                        if (cand_lm_score >= pred_lm_score + 0.08) and (cand_non_alnum <= pred_non_alnum + 1):
                            pred_chars_after_candidate = list(cand_chars)
                            if ALLOW_LOCAL_PRELLM_MUTATION:
                                pred_chars = list(cand_chars)
                                candidate_refinement_applied = True
                                ref_lm_score = cand_lm_score
            except Exception as exc:
                warnings.warn(f"Character LLM top-k refinement skipped on {test_sess.file}: {exc}")

        true_chars = [str(ch) for ch in decoded.true_chars]
        raw_pred_text = "".join(raw_pred_chars)
        pred_text = "".join(pred_chars)
        true_text = "".join(true_chars)

        acc1_eff = float(np.mean([p == t for p, t in zip(pred_chars, true_chars)])) if true_chars else 0.0
        sim_eff = text_similarity_percent(pred_text, true_text)

        llm_candidate_text = pred_text
        if candidate_texts:
            try:
                llm_candidate_text = str(llm_choose_candidate_text(local_llm_candidate_text or pred_text, candidate_texts))
            except Exception:
                llm_candidate_text = str(candidate_texts[0])
            if llm_candidate_text not in candidate_texts:
                llm_candidate_text = str(candidate_texts[0])

        strict_topk_output = os.getenv("CB_LLM_STRICT_TOPK_OUTPUT", "1").strip().lower() not in {"0", "false", "no"}
        llm_free_text = llm_correct_sentence(llm_candidate_text)
        llm_text = llm_candidate_text if strict_topk_output else llm_free_text
        llm_error = ""
        if llm_free_text == llm_candidate_text:
            llm_error = str(llm_get_last_error() or "")
        llm_sim_pct = text_similarity_percent(llm_text, true_text)
        llm_acc = 1.0 if llm_text == true_text else 0.0
        llm_free_sim_pct = text_similarity_percent(llm_free_text, true_text)
        llm_free_acc = 1.0 if llm_free_text == true_text else 0.0

        pre_llm_strength = (
            0.50 * acc1_eff + 0.30 * decoded.acc_topk + 0.20 * (sim_eff / 100.0)
        )
        return {
            "session": test_sess.file,
            "acc_1best": acc1_eff,
            f"acc_top{top_k}": decoded.acc_topk,
            "text_similarity_pct": sim_eff,
            "pre_llm_strength": pre_llm_strength,
            "model": model_label,
            "decode": best.decode.name,
            "inner_objective": best.stats.objective,
            "inner_mean1": best.stats.mean1,
            f"inner_meantop{top_k}": best.stats.meank,
            "inner_meansim_pct": best.stats.meansim,
            "raw_pred_text": raw_pred_text,
            "raw_acc_1best": decoded.acc1,
            "raw_text_similarity_pct": decoded.sim_pct,
            "char_refinement_applied": char_refinement_applied,
            "candidate_refinement_applied": candidate_refinement_applied,
            "local_prellm_mutation_enabled": ALLOW_LOCAL_PRELLM_MUTATION,
            "raw_lm_score": raw_lm_score,
            "ref_lm_score": ref_lm_score,
            "char_refine_debug": char_refine_debug,
            "char_llm_error": char_llm_error,
            "candidate_texts": candidate_texts,
            "pred_text_after_local": "".join(pred_chars_after_local),
            "pred_text_after_candidate": "".join(pred_chars_after_candidate),
            "pred_text": pred_text,
            "true_text": true_text,
            "local_llm_candidate_text": local_llm_candidate_text,
            "local_llm_error": local_llm_error,
            "llm_candidate_text": llm_candidate_text,
            "llm_text": llm_text,
            "llm_free_text": llm_free_text,
            "llm_error": llm_error,
            "llm_text_similarity_pct": llm_sim_pct,
            "llm_correction_accuracy": llm_acc,
            "llm_free_text_similarity_pct": llm_free_sim_pct,
            "llm_free_correction_accuracy": llm_free_acc,
            "llm_strict_topk_output": strict_topk_output,
            "mode": mode_name,
        }
    finally:
        USE_ADV_CALIBRATION = prev_cal


def print_outer_row(row: Dict[str, object], top_k: int) -> None:
    """
    What: Reporting helper `print_outer_row`.
    Does: Formats, prints, or persists evaluation outputs for inspection.
    Why: Stable reporting keeps experiments comparable over time.
    """
    def _fmt_char(ch: object) -> str:
        """
        What: Helper `_fmt_char`.
        Does: Executes one focused step in the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, debugging, and reuse.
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
    if "char_refinement_applied" in row:
        print(
            f"  char-topk-refine: applied={bool(row.get('char_refinement_applied', False))} | "
            f"candidate-refine={bool(row.get('candidate_refinement_applied', False))} | "
            f"mutate_prellm={bool(row.get('local_prellm_mutation_enabled', False))} | "
            f"lm(raw={float(row.get('raw_lm_score', 0.0)):.2f}, ref={float(row.get('ref_lm_score', 0.0)):.2f})"
        )
        if str(row.get("char_llm_error", "")):
            print(f"  char llm error:  {row.get('char_llm_error', '')}")
    char_debug = row.get("char_refine_debug", [])
    if isinstance(char_debug, list) and char_debug:
        print("  char-level debug (base/top-k/local-llm/final):")
        for step in char_debug:
            if not isinstance(step, dict):
                continue
            pos = int(step.get("pos", -1))
            base = _fmt_char(step.get("base", "?"))
            llm_pick = _fmt_char(step.get("llm_pick", "?"))
            final_pick = _fmt_char(step.get("final_pick", "?"))
            llm_same_as_eeg = bool(step.get("llm_same_as_eeg", False))
            topk = [_fmt_char(v) for v in step.get("topk", [])] if isinstance(step.get("topk", []), list) else []
            ranked = [_fmt_char(v) for v in step.get("llm_ranked", [])] if isinstance(step.get("llm_ranked", []), list) else []
            print(
                f"    [{pos + 1:02d}] base={base} | topk={topk} | llm_rank={ranked} | "
                f"same={llm_same_as_eeg} | llm_pick={llm_pick} | final={final_pick}"
            )
    candidates = row.get("candidate_texts", [])
    if isinstance(candidates, list) and candidates:
        shown = [str(c) for c in candidates[:8]]
        print(f"  text candidates: {shown}")
        print(f"  local candidate: {row.get('local_llm_candidate_text', '')}")
        if str(row.get("local_llm_error", "")):
            print(f"  local llm error: {row.get('local_llm_error', '')}")
        print(f"  llm candidate:  {row.get('llm_candidate_text', row['pred_text'])}")
    if str(row.get("raw_pred_text", row["pred_text"])) != str(row["pred_text"]):
        print(f"  raw predicted:  {row.get('raw_pred_text', row['pred_text'])}")
    if str(row.get("pred_text_after_local", row["pred_text"])) != str(row["pred_text"]):
        print(f"  local proposal: {row.get('pred_text_after_local', row['pred_text'])}")
    if str(row.get("pred_text_after_candidate", row["pred_text"])) != str(row["pred_text"]):
        print(f"  cand proposal:  {row.get('pred_text_after_candidate', row['pred_text'])}")
    print(f"  predicted text: {row['pred_text']}")
    print(f"  true text:      {row['true_text']}")
    print(f"  llm text:       {row.get('llm_text', row['pred_text'])}")
    if str(row.get("llm_free_text", row.get("llm_text", ""))) != str(row.get("llm_text", "")):
        print(f"  llm free text:  {row.get('llm_free_text', row.get('llm_text', row['pred_text']))}")
    if str(row.get("llm_error", "")):
        print(f"  llm error:      {row.get('llm_error', '')}")


def evaluate_outer_loso(
    sessions: Sequence[SessionData],
    model_specs: Sequence[ModelSpec],
    decode_cfgs: Sequence[DecodeConfig],
    top_k: int,
    seed: int,
    single_char_only: bool,
    enable_ensemble: bool,
    use_adv_calibration: bool,
    mode_name: str = "default",
) -> List[Dict[str, object]]:
    """
    What: Pipeline entry helper `evaluate_outer_loso`.
    Does: Runs a full evaluation stage from data through decoding and metrics.
    Why: Central orchestration functions define the canonical experiment procedure.
    """
    rows: List[Dict[str, object]] = []
    for hold in range(len(sessions)):
        row = run_outer_fold(
            sessions=sessions,
            hold=hold,
            model_specs=model_specs,
            decode_cfgs=decode_cfgs,
            top_k=top_k,
            seed=seed,
            single_char_only=single_char_only,
            enable_ensemble=enable_ensemble,
            use_adv_calibration=use_adv_calibration,
            mode_name=mode_name,
        )
        print_outer_row(row, top_k=top_k)
        rows.append(row)
    return rows


def choose_outer_row(
    baseline_row: Dict[str, object],
    upgraded_row: Dict[str, object],
    top_k: int,
    margin: float = 0.02,
) -> Dict[str, object]:
    """
    What: Helper `choose_outer_row`.
    Does: Executes one focused step in the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, debugging, and reuse.
    """
    b_obj = float(baseline_row["inner_objective"])
    u_obj = float(upgraded_row["inner_objective"])
    b1 = float(baseline_row["inner_mean1"])
    u1 = float(upgraded_row["inner_mean1"])
    bk = float(baseline_row[f"inner_meantop{top_k}"])
    uk = float(upgraded_row[f"inner_meantop{top_k}"])
    bs = float(baseline_row["inner_meansim_pct"])
    us = float(upgraded_row["inner_meansim_pct"])

    # Conservative selection: upgraded must clearly beat objective and avoid
    # materially degrading the other inner metrics, otherwise keep baseline.
    if (
        (u_obj >= b_obj + margin)
        and (u1 >= b1 - 0.01)
        and (uk >= bk - 0.01)
        and (us >= bs - 2.0)
    ):
        return upgraded_row
    return baseline_row


def save_rows_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    """
    What: Reporting helper `save_rows_csv`.
    Does: Formats, prints, or persists evaluation outputs for inspection.
    Why: Stable reporting keeps experiments comparable over time.
    """
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """
    What: CLI helper `parse_args`.
    Does: Parses and validates command-line options for reproducible runs.
    Why: A single parser keeps runtime behavior explicit and traceable.
    """
    p = argparse.ArgumentParser(description="Advanced CB P300 Python pipeline")
    p.add_argument("--data-folder", type=Path, default=Path.cwd())
    p.add_argument("--pattern", type=str, default="A_01_SE001_CB_Train*.edf")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fast", action="store_true", help="Use a smaller model grid")
    p.add_argument(
        "--full-grid",
        action="store_true",
        help="Use the exhaustive model grid (slower, may overfit on small session counts).",
    )
    p.add_argument(
        "--basic-decode",
        action="store_true",
        help="Use only base decode configs (faster but usually weaker pre-LLM metrics).",
    )
    p.add_argument(
        "--ranker-decode",
        action="store_true",
        help="Include candidate-ranker decode configs (experimental; may overfit on some folds).",
    )
    p.add_argument(
        "--latency-align",
        action="store_true",
        help="Force-enable unsupervised ERP latency-jitter alignment per session.",
    )
    p.add_argument(
        "--no-latency-align",
        action="store_true",
        help="Disable unsupervised ERP latency-jitter alignment.",
    )
    p.add_argument(
        "--artifact-reject",
        action="store_true",
        help="Force-enable robust trial artifact rejection before training/decoding.",
    )
    p.add_argument(
        "--no-artifact-reject",
        action="store_true",
        help="Disable robust trial artifact rejection.",
    )
    p.add_argument(
        "--experimental-decode",
        action="store_true",
        help="Force-enable probabilistic/adaptive decoder variants.",
    )
    p.add_argument(
        "--no-experimental-decode",
        action="store_true",
        help="Disable probabilistic/adaptive decoder variants.",
    )
    p.add_argument(
        "--advanced-calibration",
        action="store_true",
        help="Force-enable CV-selected score calibration (affine vs Platt).",
    )
    p.add_argument(
        "--no-advanced-calibration",
        action="store_true",
        help="Disable CV-selected score calibration.",
    )
    p.add_argument(
        "--no-ensemble",
        action="store_true",
        help="Disable score-level model ensembling in inner/outer selection.",
    )
    p.add_argument(
        "--no-auto-fallback",
        action="store_true",
        help="Disable per-fold baseline-vs-upgraded fallback chooser.",
    )
    p.add_argument(
        "--fallback-margin",
        type=float,
        default=0.02,
        help="Minimum inner-objective gain needed before upgraded mode is selected.",
    )
    p.add_argument("--max-models", type=int, default=0, help="Optional hard cap for model count")
    p.add_argument(
        "--allow-multichar-symbols",
        action="store_true",
        help="Allow decoding function-key labels like Save/email/Tab (off by default).",
    )
    p.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to save fold summary CSV. Omit to print results only.",
    )
    p.add_argument(
        "--target-fs",
        type=float,
        default=0.0,
        help=(
            "Optional target sampling rate (Hz). When > 0, training EDFs are "
            "resampled before epoch extraction so downstream artifacts match "
            "the live acquisition rate (Cyton = 250 Hz). Env var CB_TARGET_FS "
            "overrides unset default."
        ),
    )
    return p.parse_args()


def main() -> None:
    """
    What: Pipeline entry helper `main`.
    Does: Runs a full evaluation stage from data through decoding and metrics.
    Why: Central orchestration functions define the canonical experiment procedure.
    """
    global USE_ADV_CALIBRATION
    args = parse_args()
    np.random.seed(args.seed)
    use_latency_align = bool(args.latency_align or (not args.no_latency_align))
    use_artifact_reject = bool(args.artifact_reject or (not args.no_artifact_reject))
    use_experimental_decode = bool(args.experimental_decode or (not args.no_experimental_decode))
    use_advanced_calibration = bool(args.advanced_calibration or (not args.no_advanced_calibration))
    USE_ADV_CALIBRATION = use_advanced_calibration

    data_folder = args.data_folder.resolve()
    files = discover_edf_files(data_folder, args.pattern)
    if not files:
        raise SystemExit(f"No EDF files found in: {data_folder}")

    print(f"Found {len(files)} EDF files")

    _cli_target_fs = float(getattr(args, "target_fs", 0.0) or 0.0)
    _env_target_fs = float(os.getenv("CB_TARGET_FS", "0.0") or 0.0)
    target_fs_effective: Optional[float] = None
    if _cli_target_fs > 0.0:
        target_fs_effective = _cli_target_fs
    elif _env_target_fs > 0.0:
        target_fs_effective = _env_target_fs
    if target_fs_effective is not None:
        print(f"Resampling training EDFs to target_fs={target_fs_effective:.2f} Hz")

    def load_session_map(
        *,
        latency_align: bool,
        artifact_reject: bool,
        tag: str,
    ) -> Dict[str, SessionData]:
        """
        What: Loader `load_session_map`.
        Does: Reads external inputs and returns validated structures used by downstream stages.
        Why: Early validation prevents corrupted inputs from affecting model selection.
        """
        out: Dict[str, SessionData] = {}
        for fpath in files:
            print(f"Loading [{tag}] {fpath.name} ...")
            try:
                sess = extract_cb_one_file(
                    fpath,
                    use_eeg=DEFAULT_EEG,
                    feat_win=FEATURE_WINDOWS,
                    apply_latency_align=latency_align,
                    apply_artifact_reject=artifact_reject,
                    target_fs=target_fs_effective,
                )
                out[fpath.name] = sess
                print(
                    f"  valid trials={sess.y.size}, chars={len(sess.char_vars)}, fs={sess.fs:.2f}, "
                    f"lat_shift={sess.latency_shift_samp:+d} samp, art_removed={sess.removed_artifact_trials}"
                )
            except Exception as exc:
                warnings.warn(f"Skipping {fpath.name} [{tag}]: {exc}")
        return out

    upgrades_enabled = bool(
        use_experimental_decode or use_advanced_calibration or use_latency_align or use_artifact_reject
    )
    auto_fallback = (not args.no_auto_fallback) and upgrades_enabled
    print(
        "Upgrades active: "
        f"experimental_decode={use_experimental_decode}, "
        f"advanced_calibration={use_advanced_calibration}, "
        f"latency_align={use_latency_align}, "
        f"artifact_reject={use_artifact_reject}, "
        f"auto_fallback={auto_fallback}"
    )

    fast_mode = args.fast and (not args.full_grid)
    model_specs = build_model_grid(fast=fast_mode)
    if args.max_models > 0:
        model_specs = model_specs[: args.max_models]
    rows: List[Dict[str, object]]

    if auto_fallback:
        base_map = load_session_map(
            latency_align=False,
            artifact_reject=False,
            tag="baseline",
        )
        up_map = load_session_map(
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

        decode_cfgs_base = build_decode_configs(
            include_advanced=not args.basic_decode,
            include_ranker=args.ranker_decode,
            include_experimental=False,
        )
        decode_cfgs_up = build_decode_configs(
            include_advanced=not args.basic_decode,
            include_ranker=args.ranker_decode,
            include_experimental=use_experimental_decode,
        )
        print(
            f"Evaluating {len(model_specs)} model specs x "
            f"{len(decode_cfgs_base)} baseline decode configs and x "
            f"{len(decode_cfgs_up)} upgraded decode configs"
        )

        rows = []
        margin = max(float(args.fallback_margin), 0.0)
        for hold in range(len(common_files)):
            row_base = run_outer_fold(
                sessions=sessions_base,
                hold=hold,
                model_specs=model_specs,
                decode_cfgs=decode_cfgs_base,
                top_k=args.top_k,
                seed=args.seed,
                single_char_only=not args.allow_multichar_symbols,
                enable_ensemble=False,
                use_adv_calibration=False,
                mode_name="baseline",
            )
            row_up = run_outer_fold(
                sessions=sessions_up,
                hold=hold,
                model_specs=model_specs,
                decode_cfgs=decode_cfgs_up,
                top_k=args.top_k,
                seed=args.seed,
                single_char_only=not args.allow_multichar_symbols,
                enable_ensemble=(not args.no_ensemble) and use_experimental_decode,
                use_adv_calibration=use_advanced_calibration,
                mode_name="upgraded",
            )
            chosen = choose_outer_row(
                baseline_row=row_base,
                upgraded_row=row_up,
                top_k=args.top_k,
                margin=margin,
            )
            print_outer_row(chosen, top_k=args.top_k)
            print(
                "  chooser(inner objective): "
                f"baseline={float(row_base['inner_objective']):.3f}, "
                f"upgraded={float(row_up['inner_objective']):.3f}, "
                f"margin={margin:.3f} -> {chosen['mode']}"
            )
            rows.append(chosen)
    else:
        sess_map = load_session_map(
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

        decode_cfgs = build_decode_configs(
            include_advanced=not args.basic_decode,
            include_ranker=args.ranker_decode,
            include_experimental=use_experimental_decode,
        )
        print(f"Evaluating {len(model_specs)} model specs x {len(decode_cfgs)} decode configs")
        rows = evaluate_outer_loso(
            sessions=sessions,
            model_specs=model_specs,
            decode_cfgs=decode_cfgs,
            top_k=args.top_k,
            seed=args.seed,
            single_char_only=not args.allow_multichar_symbols,
            enable_ensemble=(not args.no_ensemble) and use_experimental_decode,
            use_adv_calibration=use_advanced_calibration,
            mode_name="upgraded" if use_experimental_decode else "baseline",
        )

    mean_1 = float(np.mean([r["acc_1best"] for r in rows]))
    mean_k = float(np.mean([r[f"acc_top{args.top_k}"] for r in rows]))
    mean_sim = float(np.mean([r["text_similarity_pct"] for r in rows]))
    mean_strength = float(np.mean([r["pre_llm_strength"] for r in rows]))
    mean_llm_acc = float(np.mean([r.get("llm_correction_accuracy", 0.0) for r in rows]))
    mean_llm_sim = float(np.mean([r.get("llm_text_similarity_pct", r["text_similarity_pct"]) for r in rows]))

    print("\n=== SUMMARY ===")
    print(f"Mean 1-best accuracy   : {mean_1:.3f}")
    print(f"Mean Top-{args.top_k} accuracy : {mean_k:.3f}")
    print(f"Mean text similarity   : {mean_sim:.2f}%")
    print(f"Mean pre-LLM strength  : {mean_strength:.3f}")
    print(f"Mean LLM accuracy      : {mean_llm_acc:.3f}")
    print(f"Mean LLM similarity    : {mean_llm_sim:.2f}%")

    print("\n=== FOLD RESULTS ===")
    for r in rows:
        print(
            f"{r['session']} | 1-best={float(r['acc_1best']):.3f} | "
            f"Top-{args.top_k}={float(r[f'acc_top{args.top_k}']):.3f} | "
            f"Sim={float(r['text_similarity_pct']):.2f}% | "
            f"Pre-LLM={float(r['pre_llm_strength']):.3f} | "
            f"LLM-Acc={float(r.get('llm_correction_accuracy', 0.0)):.3f} | "
            f"LLM-Sim={float(r.get('llm_text_similarity_pct', r['text_similarity_pct'])):.2f}% | "
            f"model={r['model']} | decode={r['decode']}"
        )
        print(f"  predicted text: {r['pred_text']}")
        print(f"  true text:      {r['true_text']}")
        print(f"  llm text:       {r.get('llm_text', r['pred_text'])}")

    if args.output_csv is not None:
        out_csv = args.output_csv
        if not out_csv.is_absolute():
            out_csv = data_folder / out_csv
        save_rows_csv(out_csv, rows)
        print(f"Saved fold summary to: {out_csv}")


if __name__ == "__main__":
    main()
