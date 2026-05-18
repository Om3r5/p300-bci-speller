#!/usr/bin/env python3
"""Train a reusable model artefact for offline-derived live decoding.

What this script does
---------------------
Fits an xDAWN spatial-filter + LDA pipeline on a set of recorded EDF
files and writes the trained artefact to a pickle file. The pickle
contains everything the live runner needs to score new EEG epochs
without re-fitting from scratch: the xDAWN component matrices, the
fitted classifier, the per-feature scaling, and the channel set the
model was trained on.

Why it exists
-------------
The live runner needs a pre-trained base model so it can start decoding
immediately after a short on-line calibration block, rather than
running a multi-minute offline fit on the user's machine at session
start. Decoupling training (slow, done once on the workstation) from
deployment (fast, done at every session) keeps the live experience
responsive while preserving full reproducibility of the training pass.

How it fits in the pipeline
---------------------------
Standalone entry point with a CLI surface (eeg-channels, output path,
upgrade flags, etc.) that is consumed by the dedicated refit wrappers
(``cb_refit_for_pilot.py``, ``cb_refit_for_studyf.py``). Imports core
pipeline primitives from ``cb_decode_core`` and the centralised
configuration from ``cb_config``.

Usage
-----
Run via one of the refit wrappers, or invoke directly with
``python3 cb_train_dataset_model.py --eeg-channels ... --output ...``
for a custom training pass.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import pickle
import random
import re
import sys
import time
from typing import Dict, List, Sequence, Tuple
import warnings

# PyCharm click-run bootstrap: guarantee this script's folder is importable
# even when the IDE's working-directory / project-root differs.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning

# Shared pipeline primitives. Previously lived in Python_Pipeline.py.
import cb_decode_core as pp
# Pickle-compat shim so legacy artifacts saved with module path
# Python_Pipeline.* still load cleanly if this trainer ever warm-starts
# from an older base model. Harmless when no old artifact is read.
import sys as _sys
_sys.modules.setdefault("Python_Pipeline", pp)
_sys.modules.setdefault("bigP3BCI.StudyA_A01_SE001_CB_Train.Python_Pipeline", pp)

LIVE_MODEL_ARTIFACT_VERSION = 2


# Small, diverse expert set used when full inner-search is disabled. This keeps
# training practical while giving live/demo calibration enough model diversity.
DEFAULT_EXPERT_CANDIDATE_PAIRS: Tuple[Tuple[str, str], ...] = (
    # Keep the bank conservative by default: raw decode with stable LDA variants.
    ("xdawn1_lda_sh0.1", "raw_top1_hits_b10_mode"),
    ("xdawn2_lda_sh0.1", "raw_top1_hits_b10_mode"),
    ("xdawn1_lda_sh0.0", "raw_top1_hits_b10_mode"),
    ("xdawn2_lda_sh0.0", "raw_top1_hits_b10_mode"),
    # Extra stable alternatives.
    ("xdawn1_lda_shauto", "raw_top1_hits_b10_mode"),
    ("xdawn2_lda_shauto", "raw_top1_hits_b10_mode"),
)

# Training-selection objective defaults aligned to intended deployment behavior:
# prioritize Top-K confidence for LLM correction while keeping Top-1 reasonably high.
DEFAULT_SEL_W_TOP1 = 0.32
DEFAULT_SEL_W_TOPK = 0.60
DEFAULT_SEL_W_SIM = 0.08
DEFAULT_SEL_TARGET_TOPK = 0.80
DEFAULT_SEL_MIN_TOP1 = 0.60
DEFAULT_SEL_TOPK_SHORTFALL_PEN = 1.35
DEFAULT_SEL_TOP1_SHORTFALL_PEN = 0.25


def parse_train_eeg_channels(csv_text: str) -> Tuple[str, ...]:
    """
    What: Parser `parse_train_eeg_channels`.
    Does: Converts comma-separated EDF channel names into a clean tuple.
    Why: Explicit channel parsing keeps training reproducible across runs.
    """
    raw_text = str(csv_text or "").strip()
    if raw_text.upper() in {"ALL", "AUTO", "*"}:
        return tuple()
    toks = [str(x).strip() for x in raw_text.split(",")]
    out = [t for t in toks if t]
    if not out:
        return ("EEG_Cz", "EEG_Pz")
    return tuple(out)


def _subject_key_from_filename(name: str) -> str:
    """
    What: Parser `_subject_key_from_filename`.
    Does: Extracts a stable subject identifier (e.g. `A_01`) from an EDF filename.
    Why: Subject-specific experts require a deterministic key for routing test files.
    """
    base = Path(str(name)).name
    m = re.search(r"(A_\d+)_SE\d+", base, flags=re.IGNORECASE)
    if m:
        return str(m.group(1)).upper()
    toks = str(base).split("_")
    if len(toks) >= 2 and toks[0].upper() == "A" and toks[1].isdigit():
        return f"A_{int(toks[1]):02d}"
    return ""


def _train_model_bundle(
    *,
    sessions: Sequence[pp.SessionData],
    model_specs: Sequence[pp.ModelSpec],
    decode_cfgs: Sequence[pp.DecodeConfig],
    top_k: int,
    seed: int,
) -> Dict[str, object]:
    """
    What: Training helper `_train_model_bundle`.
    Does: Selects best model/decode on provided sessions, then fits builder/estimator/calibration.
    Why: Reusable bundle training avoids duplicating the same training sequence.
    """
    best = pp.select_best_inner(
        train_sessions=sessions,
        model_specs=model_specs,
        decode_cfgs=decode_cfgs,
        top_k=int(top_k),
        seed=int(seed),
        single_char_only=True,
        enable_ensemble=False,
    )
    if best.model is None:
        raise RuntimeError("Best selection did not return a single model")

    feat_windows = np.asarray([[0.20, 0.30], [0.30, 0.40], [0.40, 0.50]], dtype=float)
    builder = pp.make_builder(best.model, feat_windows)
    builder.fit(sessions)
    x_all, y_all = builder.transform_many(sessions)
    estimator = pp.make_estimator(best.model, seed=int(seed) + 917)
    estimator.fit(x_all, y_all)
    train_scores = pp.compute_model_scores(estimator, x_all)
    score_cal = pp.fit_score_calibration(train_scores, y_all)
    train_scores_cal = pp.apply_score_calibration(train_scores, score_cal)
    y_hat = (train_scores_cal > 0.0).astype(int)
    train_acc = float(np.mean(y_hat == y_all.astype(int))) if y_all.size else 0.0

    return {
        "model_spec": asdict(best.model),
        "decode_name": str(best.decode.name),
        "inner_objective": float(best.stats.objective),
        "builder": builder,
        "estimator": estimator,
        "score_calibration": score_cal,
        "train_trial_acc": float(train_acc),
        "n_sessions": int(len(sessions)),
        "train_files": [str(s.file) for s in sessions],
    }


def _selection_objective(
    *,
    mean1: float,
    meank: float,
    meansim: float,
    std1: float,
    min1: float,
    w_top1: float,
    w_topk: float,
    w_sim: float,
    target_topk: float,
    topk_shortfall_penalty: float,
    min_top1: float,
    top1_shortfall_penalty: float,
) -> float:
    """
    What: Scorer `_selection_objective`.
    Does: Computes a Top-K-targeted model/decode objective with a Top-1 floor.
    Why: Artifact training should optimize the same compromise expected at runtime.
    """
    obj = float(w_topk) * float(meank) + float(w_top1) * float(mean1) + float(w_sim) * (float(meansim) / 100.0)
    # Keep fold stability in the score so high-variance candidates are discouraged.
    obj += 0.05 * float(min1) - 0.05 * float(std1)
    topk_shortfall = max(0.0, float(target_topk) - float(meank))
    top1_shortfall = max(0.0, float(min_top1) - float(mean1))
    obj -= float(topk_shortfall_penalty) * (topk_shortfall ** 2)
    obj -= float(top1_shortfall_penalty) * top1_shortfall
    if float(meank) >= float(target_topk) and float(mean1) >= float(min_top1):
        obj += 0.05
    return float(obj)


def _fold_target_metrics(
    *,
    acc1: np.ndarray,
    acck: np.ndarray,
    sim: np.ndarray,
    w_top1: float,
    w_topk: float,
    w_sim: float,
    target_topk: float,
    topk_shortfall_penalty: float,
    min_top1: float,
    top1_shortfall_penalty: float,
) -> Dict[str, float]:
    """
    What: Scorer `_fold_target_metrics`.
    Does: Computes per-fold target attainment metrics and objective components.
    Why: Selection should reward candidates that hit Top-1/Top-K targets consistently per fold.
    """
    a1 = np.asarray(acc1, dtype=float).reshape(-1)
    ak = np.asarray(acck, dtype=float).reshape(-1)
    ss = np.asarray(sim, dtype=float).reshape(-1)
    if a1.size == 0:
        return {
            "selection_objective": float("-inf"),
            "hit_both_rate": 0.0,
            "hit_both_count": 0.0,
            "topk_shortfall_mean": 1.0,
            "top1_shortfall_mean": 1.0,
            "topk_shortfall_max": 1.0,
            "top1_shortfall_max": 1.0,
        }
    topk_shortfall = np.maximum(0.0, float(target_topk) - ak)
    top1_shortfall = np.maximum(0.0, float(min_top1) - a1)
    fold_obj = (
        float(w_topk) * ak
        + float(w_top1) * a1
        + float(w_sim) * (ss / 100.0)
        - float(topk_shortfall_penalty) * (topk_shortfall ** 2)
        - float(top1_shortfall_penalty) * top1_shortfall
    )
    hit_both = (ak >= float(target_topk)) & (a1 >= float(min_top1))
    hit_rate = float(np.mean(hit_both))
    # Add direct incentive to maximize folds meeting both targets.
    sel_obj = float(np.mean(fold_obj)) + 0.20 * hit_rate
    return {
        "selection_objective": float(sel_obj),
        "hit_both_rate": float(hit_rate),
        "hit_both_count": float(np.sum(hit_both)),
        "topk_shortfall_mean": float(np.mean(topk_shortfall)),
        "top1_shortfall_mean": float(np.mean(top1_shortfall)),
        "topk_shortfall_max": float(np.max(topk_shortfall)),
        "top1_shortfall_max": float(np.max(top1_shortfall)),
    }


def _rank_candidate_pairs_loso(
    *,
    sessions: Sequence[pp.SessionData],
    model_specs: Sequence[pp.ModelSpec],
    decode_cfgs: Sequence[pp.DecodeConfig],
    candidate_pairs: Sequence[Tuple[str, str]],
    top_k: int,
    seed: int,
    w_top1: float,
    w_topk: float,
    w_sim: float,
    target_topk: float,
    topk_shortfall_penalty: float,
    min_top1: float,
    top1_shortfall_penalty: float,
) -> List[Dict[str, object]]:
    """
    What: Ranker `_rank_candidate_pairs_loso`.
    Does: Evaluates candidate (model, decode) pairs with LOSO and returns them ranked by per-fold target attainment.
    Why: A ranked list enables adaptive expert banks rather than a single one-size-fits-all pair.
    """
    n_sess = int(len(sessions))
    if n_sess < 2:
        raise RuntimeError("Need at least 2 sessions for LOSO selection")
    spec_lookup = {str(s.name): s for s in model_specs}
    decode_lookup = {str(d.name): d for d in decode_cfgs}

    cleaned_pairs: List[Tuple[str, str]] = []
    seen = set()
    for sn, dn in candidate_pairs:
        key = (str(sn), str(dn))
        if key in seen:
            continue
        if str(sn) not in spec_lookup or str(dn) not in decode_lookup:
            continue
        seen.add(key)
        cleaned_pairs.append(key)
    if not cleaned_pairs:
        for spec in model_specs:
            for dec in decode_cfgs:
                cleaned_pairs.append((str(spec.name), str(dec.name)))
    if not cleaned_pairs:
        raise RuntimeError("No valid model/decode candidates available")

    feat_windows = np.asarray([[0.20, 0.30], [0.30, 0.40], [0.40, 0.50]], dtype=float)
    spec_fold_outputs: Dict[str, List[Tuple[pp.SessionData, np.ndarray]]] = {}
    for mi, spec_name in enumerate(sorted({p[0] for p in cleaned_pairs})):
        spec = spec_lookup.get(str(spec_name), None)
        if spec is None:
            continue
        fold_outputs: List[Tuple[pp.SessionData, np.ndarray]] = []
        spec_failed = False
        for hold in range(n_sess):
            idx_tr = [i for i in range(n_sess) if i != hold]
            tr_sess = [sessions[i] for i in idx_tr]
            va_sess = sessions[hold]
            try:
                builder = pp.make_builder(spec, feat_windows)
                builder.fit(tr_sess)
                x_tr, y_tr = builder.transform_many(tr_sess)
                x_va = builder.transform(va_sess)
                model = pp.make_estimator(spec, seed=int(seed) + 97 * mi + hold)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", category=ConvergenceWarning)
                    model.fit(x_tr, y_tr)
                if spec.projector == "ica":
                    for w in caught:
                        if issubclass(w.category, ConvergenceWarning):
                            msg = str(w.message).lower()
                            if "fastica" in msg or "did not converge" in msg:
                                raise RuntimeError("FastICA non-convergence")
                tr_scores = pp.compute_model_scores(model, x_tr)
                cal = pp.fit_score_calibration(tr_scores, y_tr)
                va_scores = pp.apply_score_calibration(pp.compute_model_scores(model, x_va), cal)
            except Exception:
                spec_failed = True
                break
            fold_outputs.append((va_sess, np.asarray(va_scores, dtype=float)))
        if not spec_failed and len(fold_outputs) == n_sess:
            spec_fold_outputs[str(spec_name)] = fold_outputs

    ranked: List[Dict[str, object]] = []
    for spec_name, decode_name in cleaned_pairs:
        fold_outputs = spec_fold_outputs.get(str(spec_name), None)
        spec = spec_lookup.get(str(spec_name), None)
        dec = decode_lookup.get(str(decode_name), None)
        if fold_outputs is None or spec is None or dec is None:
            continue
        acc1 = np.zeros(n_sess, dtype=float)
        acck = np.zeros(n_sess, dtype=float)
        sim = np.zeros(n_sess, dtype=float)
        failed = False
        for i, (sess, scores) in enumerate(fold_outputs):
            ranker_fold = None
            if bool(dec.use_ranker):
                train_pairs = [(fold_outputs[j][0], fold_outputs[j][1]) for j in range(n_sess) if j != i]
                ranker_fold = pp.fit_candidate_ranker(
                    train_pairs=train_pairs,
                    decode_cfg=dec,
                    single_char_only=True,
                )
            try:
                out = pp.decode_cb_topk(
                    sess=sess,
                    scores=scores,
                    k=int(max(1, top_k)),
                    decode_cfg=dec,
                    single_char_only=True,
                    lm=None,
                    ranker=ranker_fold,
                )
            except Exception:
                failed = True
                break
            acc1[i] = float(out.acc1)
            acck[i] = float(out.acc_topk)
            sim[i] = float(out.sim_pct)
        if failed:
            continue
        stats = pp.objective_from_metrics(acc1, acck, sim)
        fold_metrics = _fold_target_metrics(
            acc1=acc1,
            acck=acck,
            sim=sim,
            w_top1=float(w_top1),
            w_topk=float(w_topk),
            w_sim=float(w_sim),
            target_topk=float(target_topk),
            topk_shortfall_penalty=float(topk_shortfall_penalty),
            min_top1=float(min_top1),
            top1_shortfall_penalty=float(top1_shortfall_penalty),
        )
        # Keep a small stability prior from aggregate stats without overriding fold targets.
        sel_obj = float(fold_metrics["selection_objective"]) + 0.03 * float(stats.min1) - 0.02 * float(stats.std1)
        eff = float(sel_obj) - float(pp.complexity_penalty(spec, dec))
        ranked.append(
            {
                "model": spec,
                "decode": dec,
                "stats": stats,
                "selection_objective": float(sel_obj),
                "effective_objective": float(eff),
                "hit_both_rate": float(fold_metrics["hit_both_rate"]),
                "hit_both_count": float(fold_metrics["hit_both_count"]),
                "topk_shortfall_mean": float(fold_metrics["topk_shortfall_mean"]),
                "top1_shortfall_mean": float(fold_metrics["top1_shortfall_mean"]),
                "topk_shortfall_max": float(fold_metrics["topk_shortfall_max"]),
                "top1_shortfall_max": float(fold_metrics["top1_shortfall_max"]),
            }
        )
    if not ranked:
        raise RuntimeError("Targeted LOSO selection failed: no valid candidate pair")
    ranked.sort(
        key=lambda c: (
            -float(c["hit_both_rate"]),
            float(c["topk_shortfall_mean"]),
            float(c["top1_shortfall_mean"]),
            float(c["topk_shortfall_max"]),
            float(c["top1_shortfall_max"]),
            -float(c["effective_objective"]),
        )
    )
    return ranked


def _select_best_pair_loso(
    *,
    sessions: Sequence[pp.SessionData],
    model_specs: Sequence[pp.ModelSpec],
    decode_cfgs: Sequence[pp.DecodeConfig],
    candidate_pairs: Sequence[Tuple[str, str]],
    top_k: int,
    seed: int,
    w_top1: float,
    w_topk: float,
    w_sim: float,
    target_topk: float,
    topk_shortfall_penalty: float,
    min_top1: float,
    top1_shortfall_penalty: float,
) -> Dict[str, object]:
    """
    What: Selector `_select_best_pair_loso`.
    Does: Returns the best-ranked pair from LOSO candidate ranking.
    Why: Keep call-sites simple while using per-fold target-driven ranking.
    """
    ranked = _rank_candidate_pairs_loso(
        sessions=sessions,
        model_specs=model_specs,
        decode_cfgs=decode_cfgs,
        candidate_pairs=candidate_pairs,
        top_k=top_k,
        seed=seed,
        w_top1=w_top1,
        w_topk=w_topk,
        w_sim=w_sim,
        target_topk=target_topk,
        topk_shortfall_penalty=topk_shortfall_penalty,
        min_top1=min_top1,
        top1_shortfall_penalty=top1_shortfall_penalty,
    )
    return ranked[0]


def _train_model_bundle_targeted(
    *,
    sessions: Sequence[pp.SessionData],
    model_specs: Sequence[pp.ModelSpec],
    decode_cfgs: Sequence[pp.DecodeConfig],
    candidate_pairs: Sequence[Tuple[str, str]],
    top_k: int,
    seed: int,
    w_top1: float,
    w_topk: float,
    w_sim: float,
    target_topk: float,
    topk_shortfall_penalty: float,
    min_top1: float,
    top1_shortfall_penalty: float,
) -> Dict[str, object]:
    """
    What: Training helper `_train_model_bundle_targeted`.
    Does: Selects best candidate pair by targeted LOSO objective, then fits on full sessions.
    Why: The saved artifact should reflect the same Top-K/Top-1 compromise used in deployment.
    """
    ranked = _rank_candidate_pairs_loso(
        sessions=sessions,
        model_specs=model_specs,
        decode_cfgs=decode_cfgs,
        candidate_pairs=candidate_pairs,
        top_k=int(top_k),
        seed=int(seed),
        w_top1=float(w_top1),
        w_topk=float(w_topk),
        w_sim=float(w_sim),
        target_topk=float(target_topk),
        topk_shortfall_penalty=float(topk_shortfall_penalty),
        min_top1=float(min_top1),
        top1_shortfall_penalty=float(top1_shortfall_penalty),
    )
    best = ranked[0]

    spec = best["model"]
    dec = best["decode"]
    stats = best["stats"]
    feat_windows = np.asarray([[0.20, 0.30], [0.30, 0.40], [0.40, 0.50]], dtype=float)
    builder = pp.make_builder(spec, feat_windows)
    builder.fit(sessions)
    x_all, y_all = builder.transform_many(sessions)
    estimator = pp.make_estimator(spec, seed=int(seed) + 917)
    estimator.fit(x_all, y_all)
    train_scores = pp.compute_model_scores(estimator, x_all)
    score_cal = pp.fit_score_calibration(train_scores, y_all)
    train_scores_cal = pp.apply_score_calibration(train_scores, score_cal)
    y_hat = (train_scores_cal > 0.0).astype(int)
    train_acc = float(np.mean(y_hat == y_all.astype(int))) if y_all.size else 0.0
    ranked_summary: List[Dict[str, object]] = []
    for cand in ranked:
        cm = cand["model"]
        cd = cand["decode"]
        ranked_summary.append(
            {
                "model_name": str(cm.name),
                "decode_name": str(cd.name),
                "selection_objective": float(cand["selection_objective"]),
                "effective_objective": float(cand["effective_objective"]),
                "hit_both_rate": float(cand["hit_both_rate"]),
                "topk_shortfall_mean": float(cand["topk_shortfall_mean"]),
                "top1_shortfall_mean": float(cand["top1_shortfall_mean"]),
            }
        )
    return {
        "model_spec": asdict(spec),
        "decode_name": str(dec.name),
        "inner_objective": float(best["selection_objective"]),
        "inner_objective_effective": float(best["effective_objective"]),
        "inner_mean1": float(stats.mean1),
        "inner_meank": float(stats.meank),
        "inner_meansim": float(stats.meansim),
        "inner_hit_rate": float(best.get("hit_both_rate", 0.0)),
        "ranked_candidates": ranked_summary,
        "builder": builder,
        "estimator": estimator,
        "score_calibration": score_cal,
        "train_trial_acc": float(train_acc),
        "n_sessions": int(len(sessions)),
        "train_files": [str(s.file) for s in sessions],
    }


def _fit_model_bundle_from_spec(
    *,
    sessions: Sequence[pp.SessionData],
    spec: pp.ModelSpec,
    decode_name: str,
    seed: int,
) -> Dict[str, object]:
    """
    What: Training helper `_fit_model_bundle_from_spec`.
    Does: Fits one fixed model-spec (no inner search) on provided sessions.
    Why: Fast per-subject refits make subject experts practical on large datasets.
    """
    feat_windows = np.asarray([[0.20, 0.30], [0.30, 0.40], [0.40, 0.50]], dtype=float)
    builder = pp.make_builder(spec, feat_windows)
    builder.fit(sessions)
    x_all, y_all = builder.transform_many(sessions)
    estimator = pp.make_estimator(spec, seed=int(seed) + 917)
    estimator.fit(x_all, y_all)
    train_scores = pp.compute_model_scores(estimator, x_all)
    score_cal = pp.fit_score_calibration(train_scores, y_all)
    train_scores_cal = pp.apply_score_calibration(train_scores, score_cal)
    y_hat = (train_scores_cal > 0.0).astype(int)
    train_acc = float(np.mean(y_hat == y_all.astype(int))) if y_all.size else 0.0

    return {
        "model_spec": asdict(spec),
        "decode_name": str(decode_name),
        "inner_objective": float("nan"),
        "builder": builder,
        "estimator": estimator,
        "score_calibration": score_cal,
        "train_trial_acc": float(train_acc),
        "n_sessions": int(len(sessions)),
        "train_files": [str(s.file) for s in sessions],
    }


def _bundle_model_name(bundle: Dict[str, object]) -> str:
    """
    What: Helper `_bundle_model_name`.
    Does: Extracts the model name from a training bundle.
    Why: Name extraction is reused across bank-building and logging.
    """
    try:
        spec = dict(bundle.get("model_spec", {}))
    except Exception:
        spec = {}
    return str(spec.get("name", "unknown"))


def _build_candidate_pairs(
    *,
    model_specs: Sequence[pp.ModelSpec],
    decode_cfgs: Sequence[pp.DecodeConfig],
    primary_spec_name: str,
    primary_decode_name: str,
    max_experts: int,
) -> List[Tuple[str, str]]:
    """
    What: Helper `_build_candidate_pairs`.
    Does: Builds a unique ordered list of model/decode pairs for expert training.
    Why: A deterministic candidate list keeps artifacts reproducible and compatible.
    """
    max_n = max(1, int(max_experts))
    spec_names = {str(s.name) for s in model_specs}
    decode_names = {str(d.name) for d in decode_cfgs}

    out: List[Tuple[str, str]] = []
    seen = set()

    def add_pair(spec_name: str, decode_name: str) -> None:
        key = (str(spec_name), str(decode_name))
        if key in seen:
            return
        if str(spec_name) not in spec_names:
            return
        if str(decode_name) not in decode_names:
            return
        seen.add(key)
        out.append(key)

    add_pair(str(primary_spec_name), str(primary_decode_name))
    for spec_name, decode_name in DEFAULT_EXPERT_CANDIDATE_PAIRS:
        add_pair(spec_name, decode_name)
        if len(out) >= max_n:
            return out[:max_n]

    # Fill any remaining slots using deterministic fallbacks.
    fallback_decode = str(primary_decode_name) if str(primary_decode_name) in decode_names else "raw_top1_hits_b10_mode"
    for spec_name in sorted(spec_names):
        add_pair(spec_name, fallback_decode)
        if len(out) >= max_n:
            break
    return out[:max_n]


def _build_expert_entry(
    *,
    bundle: Dict[str, object],
    label: str,
    subject_key: str,
    feat_windows: np.ndarray,
    epoch_tmin_s: float,
    epoch_tmax_s: float,
    expected_channels: int,
) -> Dict[str, object]:
    """
    What: Builder `_build_expert_entry`.
    Does: Normalizes a bundle into the runtime expert format used by demo/live loaders.
    Why: Shared layout allows one artifact format for both demo and live pipelines.
    """
    return {
        "label": str(label),
        "subject_key": str(subject_key),
        "model_spec": dict(bundle.get("model_spec", {})),
        "model_name": _bundle_model_name(bundle),
        "decode_name": str(bundle.get("decode_name", "raw_top1_hits_b10_mode")),
        "inner_objective": float(bundle.get("inner_objective", float("nan"))),
        "train_trial_acc": float(bundle.get("train_trial_acc", 0.0)),
        "builder": bundle.get("builder", None),
        "estimator": bundle.get("estimator", None),
        "score_calibration": bundle.get("score_calibration", None),
        "feat_windows": np.asarray(feat_windows, dtype=float),
        "epoch_tmin_s": float(epoch_tmin_s),
        "epoch_tmax_s": float(epoch_tmax_s),
        "expected_channels": int(max(1, expected_channels)),
    }


def train_and_save_base_model(
    *,
    data_folder: Path,
    pattern: str,
    output_path: Path,
    seed: int,
    top_k: int,
    full_grid: bool,
    eeg_channels: Sequence[str],
    apply_latency_align: bool,
    apply_artifact_reject: bool,
    target_fs: float,
    train_subject_models: bool,
    subject_full_select: bool,
    global_full_select: bool,
    global_spec_name: str,
    global_decode_name: str,
    global_experts: int,
    subject_experts: int,
    sel_w_top1: float,
    sel_w_topk: float,
    sel_w_sim: float,
    sel_target_topk: float,
    sel_topk_shortfall_penalty: float,
    sel_min_top1: float,
    sel_top1_shortfall_penalty: float,
) -> Dict[str, object]:
    """
    What: Training entry `train_and_save_base_model`.
    Does: Trains a dataset model (builder + estimator + score calibration) and saves an artifact.
    Why: Live decoding should use a stable pretrained model rather than re-training in the live GUI.
    """
    files = pp.discover_edf_files(data_folder, pattern)
    if not files:
        raise RuntimeError(f"No EDF files found in {data_folder} with pattern '{pattern}'")

    eeg_list = [str(ch).strip() for ch in eeg_channels if str(ch).strip()]
    if not eeg_list:
        inferred = pp.discover_eeg_channels_from_edf(files[0])
        if not inferred:
            raise RuntimeError(f"Could not auto-detect EEG channels from {files[0].name}")
        eeg_list = [str(ch) for ch in inferred]
        print(
            f"[train] auto EEG mode: using {len(eeg_list)} channels from {files[0].name}",
            flush=True,
        )
    eeg_channels_resolved: Tuple[str, ...] = tuple(eeg_list)

    feat_windows = np.asarray([[0.20, 0.30], [0.30, 0.40], [0.40, 0.50]], dtype=float)
    target_fs_eff = float(target_fs) if float(target_fs) > 0.0 else None
    if target_fs_eff is not None:
        print(f"[train] resampling EDFs to target_fs={target_fs_eff:.2f} Hz", flush=True)
    sessions: List[pp.SessionData] = []
    for fpath in files:
        sess = pp.extract_cb_one_file(
            fpath,
            use_eeg=eeg_channels_resolved,
            feat_win=feat_windows,
            apply_latency_align=bool(apply_latency_align),
            apply_artifact_reject=bool(apply_artifact_reject),
            target_fs=target_fs_eff,
        )
        sessions.append(sess)
        print(
            f"[train] loaded {fpath.name}: trials={sess.y.size}, fs={sess.fs:.2f}, "
            f"lat_shift={sess.latency_shift_samp:+d}, art_removed={sess.removed_artifact_trials}",
            flush=True,
        )
    if len(sessions) < 2:
        raise RuntimeError("Need at least 2 valid sessions to train a base model")

    model_specs = pp.build_model_grid(fast=(not bool(full_grid)))
    decode_cfgs = pp.build_decode_configs(
        include_advanced=True,
        include_ranker=False,
        include_experimental=True,
    )
    if bool(global_full_select):
        global_pairs = [(str(s.name), str(d.name)) for s in model_specs for d in decode_cfgs]
        print(
            f"[train] selecting global best model (full): {len(global_pairs)} pair candidates",
            flush=True,
        )
    else:
        global_pairs = _build_candidate_pairs(
            model_specs=model_specs,
            decode_cfgs=decode_cfgs,
            primary_spec_name=str(global_spec_name),
            primary_decode_name=str(global_decode_name),
            max_experts=max(8, int(global_experts)),
        )
        print(
            f"[train] selecting global best model (targeted fast): {len(global_pairs)} pair candidates",
            flush=True,
        )
    global_bundle = _train_model_bundle_targeted(
        sessions=sessions,
        model_specs=model_specs,
        decode_cfgs=decode_cfgs,
        candidate_pairs=global_pairs,
        top_k=int(top_k),
        seed=int(seed),
        w_top1=float(sel_w_top1),
        w_topk=float(sel_w_topk),
        w_sim=float(sel_w_sim),
        target_topk=float(sel_target_topk),
        topk_shortfall_penalty=float(sel_topk_shortfall_penalty),
        min_top1=float(sel_min_top1),
        top1_shortfall_penalty=float(sel_top1_shortfall_penalty),
    )
    gspec = dict(global_bundle.get("model_spec", {}))
    gname = str(gspec.get("name", "unknown"))
    gdecode = str(global_bundle.get("decode_name", "raw_top1_hits_b10_mode"))
    gacc = float(global_bundle.get("train_trial_acc", 0.0))
    gobj = float(global_bundle.get("inner_objective", float("nan")))
    gk = float(global_bundle.get("inner_meank", float("nan")))
    g1 = float(global_bundle.get("inner_mean1", float("nan")))
    ghr = float(global_bundle.get("inner_hit_rate", float("nan")))
    print(
        f"[train] global model={gname} decode={gdecode} train_acc={gacc:.3f} "
        f"sel_obj={gobj:.3f} sel_top1={g1:.3f} sel_topk={gk:.3f} fold_hit={ghr:.3f}",
        flush=True,
    )
    subject_models: Dict[str, Dict[str, object]] = {}
    subject_expert_bank: Dict[str, List[Dict[str, object]]] = {}

    spec_lookup = {str(s.name): s for s in model_specs}
    decode_cfg_names = {str(d.name) for d in decode_cfgs}
    ranked_global = list(global_bundle.get("ranked_candidates", []))
    global_pairs: List[Tuple[str, str]] = []
    for row in ranked_global:
        try:
            global_pairs.append((str(row.get("model_name", "")), str(row.get("decode_name", ""))))
        except Exception:
            continue
    if not global_pairs:
        global_pairs = _build_candidate_pairs(
            model_specs=model_specs,
            decode_cfgs=decode_cfgs,
            primary_spec_name=str(gname),
            primary_decode_name=str(gdecode),
            max_experts=max(1, int(global_experts)),
        )
    else:
        global_pairs = global_pairs[: max(1, int(global_experts))]

    global_expert_entries: List[Dict[str, object]] = []
    global_bundle_by_pair: Dict[Tuple[str, str], Dict[str, object]] = {
        (str(gname), str(gdecode)): global_bundle
    }
    for gi, (spec_name, decode_name) in enumerate(global_pairs, start=1):
        pair = (str(spec_name), str(decode_name))
        bundle = global_bundle_by_pair.get(pair, None)
        if bundle is None:
            spec_obj = spec_lookup.get(str(spec_name), None)
            if spec_obj is None:
                continue
            try:
                bundle = _fit_model_bundle_from_spec(
                    sessions=sessions,
                    spec=spec_obj,
                    decode_name=str(decode_name),
                    seed=int(seed) + 5000 + gi * 31,
                )
                global_bundle_by_pair[pair] = bundle
                print(
                    f"[train] global expert#{gi}: model={spec_name} decode={decode_name} "
                    f"train_acc={float(bundle.get('train_trial_acc', 0.0)):.3f}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[train] global expert#{gi} failed ({spec_name}/{decode_name}): {exc}", flush=True)
                continue
        label = "global" if gi == 1 else f"global#{gi}"
        global_expert_entries.append(
            _build_expert_entry(
                bundle=bundle,
                label=label,
                subject_key="",
                feat_windows=feat_windows,
                epoch_tmin_s=-0.20,
                epoch_tmax_s=0.50,
                expected_channels=len(eeg_channels_resolved),
            )
        )
    if not global_expert_entries:
        global_expert_entries.append(
            _build_expert_entry(
                bundle=global_bundle,
                label="global",
                subject_key="",
                feat_windows=feat_windows,
                epoch_tmin_s=-0.20,
                epoch_tmax_s=0.50,
                expected_channels=len(eeg_channels_resolved),
            )
        )

    if bool(train_subject_models):
        by_subject: Dict[str, List[pp.SessionData]] = {}
        for sess in sessions:
            key = _subject_key_from_filename(str(sess.file))
            if key:
                by_subject.setdefault(key, []).append(sess)
        print(f"[train] subject groups discovered: {len(by_subject)}", flush=True)
        for si, (subj, sub_sessions) in enumerate(sorted(by_subject.items()), start=1):
            if len(sub_sessions) < 2:
                print(f"[train] skip {subj}: only {len(sub_sessions)} session(s)", flush=True)
                continue
            try:
                if bool(subject_full_select):
                    subject_pairs = [(str(s.name), str(d.name)) for s in model_specs for d in decode_cfgs]
                else:
                    subject_pairs = _build_candidate_pairs(
                        model_specs=model_specs,
                        decode_cfgs=decode_cfgs,
                        primary_spec_name=str(gname),
                        primary_decode_name=str(gdecode),
                        max_experts=max(6, int(subject_experts)),
                    )
                primary_bundle = _train_model_bundle_targeted(
                    sessions=sub_sessions,
                    model_specs=model_specs,
                    decode_cfgs=decode_cfgs,
                    candidate_pairs=subject_pairs,
                    top_k=int(top_k),
                    seed=int(seed) + 1000 + si * 17,
                    w_top1=float(sel_w_top1),
                    w_topk=float(sel_w_topk),
                    w_sim=float(sel_w_sim),
                    target_topk=float(sel_target_topk),
                    topk_shortfall_penalty=float(sel_topk_shortfall_penalty),
                    min_top1=float(sel_min_top1),
                    top1_shortfall_penalty=float(sel_top1_shortfall_penalty),
                )
                subject_models[str(subj)] = primary_bundle
                spec = dict(primary_bundle.get("model_spec", {}))
                print(
                    f"[train] subject {subj}: model={spec.get('name', 'unknown')} "
                    f"decode={primary_bundle.get('decode_name', '')} "
                    f"train_acc={float(primary_bundle.get('train_trial_acc', 0.0)):.3f} "
                    f"sel_top1={float(primary_bundle.get('inner_mean1', float('nan'))):.3f} "
                    f"sel_topk={float(primary_bundle.get('inner_meank', float('nan'))):.3f} "
                    f"fold_hit={float(primary_bundle.get('inner_hit_rate', float('nan'))):.3f}",
                    flush=True,
                )

                ranked_subject = list(primary_bundle.get("ranked_candidates", []))
                pairs: List[Tuple[str, str]] = []
                for row in ranked_subject:
                    try:
                        pairs.append((str(row.get("model_name", "")), str(row.get("decode_name", ""))))
                    except Exception:
                        continue
                if not pairs:
                    pairs = _build_candidate_pairs(
                        model_specs=model_specs,
                        decode_cfgs=decode_cfgs,
                        primary_spec_name=str(spec.get("name", gname)),
                        primary_decode_name=str(primary_bundle.get("decode_name", gdecode)),
                        max_experts=max(1, int(subject_experts)),
                    )
                else:
                    pairs = pairs[: max(1, int(subject_experts))]
                bundles_for_subject: List[Dict[str, object]] = []
                by_pair: Dict[Tuple[str, str], Dict[str, object]] = {
                    (str(spec.get("name", gname)), str(primary_bundle.get("decode_name", gdecode))): primary_bundle
                }
                for ei, (spec_name, decode_name) in enumerate(pairs, start=1):
                    pair = (str(spec_name), str(decode_name))
                    bundle = by_pair.get(pair, None)
                    if bundle is None:
                        spec_obj = spec_lookup.get(str(spec_name), None)
                        if spec_obj is None or str(decode_name) not in decode_cfg_names:
                            continue
                        try:
                            bundle = _fit_model_bundle_from_spec(
                                sessions=sub_sessions,
                                spec=spec_obj,
                                decode_name=str(decode_name),
                                seed=int(seed) + 2000 + si * 73 + ei * 11,
                            )
                            by_pair[pair] = bundle
                        except Exception as exc:
                            print(
                                f"[train] subject {subj} expert#{ei} failed ({spec_name}/{decode_name}): {exc}",
                                flush=True,
                            )
                            continue
                    label = f"subject:{subj}" if ei == 1 else f"subject:{subj}#{ei}"
                    bundles_for_subject.append(
                        _build_expert_entry(
                            bundle=bundle,
                            label=label,
                            subject_key=str(subj),
                            feat_windows=feat_windows,
                            epoch_tmin_s=-0.20,
                            epoch_tmax_s=0.50,
                            expected_channels=len(eeg_channels_resolved),
                        )
                    )
                if bundles_for_subject:
                    subject_expert_bank[str(subj)] = bundles_for_subject
                    print(
                        f"[train] subject {subj}: experts={len(bundles_for_subject)}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[train] subject {subj} failed: {exc}", flush=True)

    expert_total = int(len(global_expert_entries) + sum(len(v) for v in subject_expert_bank.values()))

    artifact: Dict[str, object] = {
        "artifact_version": int(LIVE_MODEL_ARTIFACT_VERSION),
        "created_unix_s": float(time.time()),
        "sklearn_version": str(sklearn.__version__),
        "numpy_version": str(np.__version__),
        "builder_class": type(global_bundle["builder"]).__name__,
        "estimator_class": type(global_bundle["estimator"]).__name__,
        "data_folder": str(data_folder),
        "pattern": str(pattern),
        "n_sessions": int(len(sessions)),
        "train_files": [str(s.file) for s in sessions],
        "n_trials": int(np.sum([s.y.size for s in sessions])),
        "n_target": int(np.sum([int(np.sum(s.y.astype(int))) for s in sessions])),
        "n_nontarget": int(np.sum([int(s.y.size - np.sum(s.y.astype(int))) for s in sessions])),
        "train_trial_acc": float(global_bundle["train_trial_acc"]),
        "eeg_channel_names": [str(ch) for ch in eeg_channels_resolved],
        "feature_windows_s": feat_windows.tolist(),
        "epoch_tmin_s": -0.20,
        "epoch_tmax_s": 0.50,
        "sampling_rate_hint_hz": float(np.median([s.fs for s in sessions])),
        "model_spec": dict(global_bundle["model_spec"]),
        "decode_name": str(global_bundle["decode_name"]),
        "inner_objective": float(global_bundle["inner_objective"]),
        "builder": global_bundle["builder"],
        "estimator": global_bundle["estimator"],
        "score_calibration": global_bundle["score_calibration"],
        "global_experts": global_expert_entries,
        "global_expert_count": int(len(global_expert_entries)),
        "subject_models": subject_models,
        "subject_model_count": int(len(subject_models)),
        "subject_expert_bank": subject_expert_bank,
        "subject_expert_count": int(sum(len(v) for v in subject_expert_bank.values())),
        "expert_bank_count": int(expert_total),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(artifact, f)
    print(
        f"[train] saved base model to {output_path} | train_trials={artifact['n_trials']} | "
        f"trial_acc={float(artifact['train_trial_acc']):.3f} | "
        f"subject_models={int(artifact.get('subject_model_count', 0))} | "
        f"experts={int(artifact.get('expert_bank_count', 0))}",
        flush=True,
    )
    return artifact


def parse_args() -> argparse.Namespace:
    """
    What: Entry helper `parse_args`.
    Does: Parses CLI options for dataset model training.
    Why: A dedicated CLI enables reproducible one-shot training outside live runtime.
    """
    default_data_folder = str(Path(__file__).resolve().parent / "EDF")
    p = argparse.ArgumentParser(description="Train dataset model artifact for CB live pipeline")
    p.add_argument(
        "--data-folder",
        type=str,
        default=default_data_folder,
        help=(
            "Folder containing EDF files. "
            "Default: ./EDF next to this script."
        ),
    )
    p.add_argument(
        "--pattern",
        type=str,
        default="**/*.edf",
        help="Glob pattern for EDF discovery relative to --data-folder.",
    )
    p.add_argument(
        "--eeg-channels",
        type=str,
        default="EEG_Cz,EEG_Pz",
        help="Comma-separated EDF EEG channel names. Use ALL to auto-detect all EEG electrodes.",
    )
    p.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parent / "cb_live_base_model.pkl"),
        help="Output artifact path (*.pkl).",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--top-k", type=int, default=5, help="Top-K used for model/decode selection.")
    p.add_argument(
        "--full-grid",
        action="store_true",
        help="Use full model grid (slower). Default is fast grid.",
    )
    p.add_argument(
        "--latency-align",
        action="store_true",
        help="Enable latency alignment during EDF preprocessing.",
    )
    p.add_argument(
        "--artifact-reject",
        action="store_true",
        help="Enable artifact-trial rejection during EDF preprocessing.",
    )
    p.add_argument(
        "--target-fs",
        type=float,
        default=0.0,
        help=(
            "Optional target sampling rate (Hz) for training EDFs. When > 0, "
            "each EDF is resampled before epoch extraction so the baked "
            "artifact matches the live acquisition rate (e.g. Cyton = 250 Hz). "
            "Env var CB_TARGET_FS is used when this flag is 0."
        ),
    )
    p.add_argument(
        "--no-subject-models",
        action="store_true",
        help="Disable per-subject expert models in artifact (global model only).",
    )
    p.add_argument(
        "--subject-full-select",
        action="store_true",
        help="Run full inner model/decode selection for each subject expert (much slower).",
    )
    p.add_argument(
        "--global-full-select",
        action="store_true",
        help="Run full inner model/decode selection for global model (much slower).",
    )
    p.add_argument(
        "--global-spec-name",
        type=str,
        default="xdawn1_lda_sh0.1",
        help="Fixed global model spec name when --global-full-select is not set.",
    )
    p.add_argument(
        "--global-decode-name",
        type=str,
        default="raw_top1_hits_b10_mode",
        help="Fixed global decode name when --global-full-select is not set.",
    )
    p.add_argument(
        "--global-experts",
        type=int,
        default=4,
        help="Number of global experts to store in the artifact bank.",
    )
    p.add_argument(
        "--subject-experts",
        type=int,
        default=4,
        help="Number of experts per subject to store in the artifact bank.",
    )
    p.add_argument(
        "--sel-w-top1",
        type=float,
        default=float(DEFAULT_SEL_W_TOP1),
        help="Selection objective weight for Top-1 accuracy.",
    )
    p.add_argument(
        "--sel-w-topk",
        type=float,
        default=float(DEFAULT_SEL_W_TOPK),
        help="Selection objective weight for Top-K accuracy.",
    )
    p.add_argument(
        "--sel-w-sim",
        type=float,
        default=float(DEFAULT_SEL_W_SIM),
        help="Selection objective weight for text similarity.",
    )
    p.add_argument(
        "--sel-target-topk",
        type=float,
        default=float(DEFAULT_SEL_TARGET_TOPK),
        help="Top-K target used by selection objective (soft constraint).",
    )
    p.add_argument(
        "--sel-topk-shortfall-penalty",
        type=float,
        default=float(DEFAULT_SEL_TOPK_SHORTFALL_PEN),
        help="Penalty for missing Top-K target during selection.",
    )
    p.add_argument(
        "--sel-min-top1",
        type=float,
        default=float(DEFAULT_SEL_MIN_TOP1),
        help="Top-1 floor used by selection objective (soft constraint).",
    )
    p.add_argument(
        "--sel-top1-shortfall-penalty",
        type=float,
        default=float(DEFAULT_SEL_TOP1_SHORTFALL_PEN),
        help="Penalty for missing Top-1 floor during selection.",
    )
    return p.parse_args()


def main() -> int:
    """
    What: Entry-point `main`.
    Does: Runs dataset training and persists an artifact for live use.
    Why: This keeps offline training lifecycle independent from live GUI execution.
    """
    args = parse_args()
    data_folder = Path(str(args.data_folder)).expanduser().resolve()
    output_path = Path(str(args.output)).expanduser().resolve()
    eeg_channels = parse_train_eeg_channels(str(args.eeg_channels))

    if not data_folder.exists() or not data_folder.is_dir():
        raise RuntimeError(
            f"Data folder does not exist: {data_folder}. "
            "Expected EDF files under the local 'EDF' folder or pass --data-folder."
        )

    # Reproducibility: seed every RNG we can before any training happens.
    # Individual estimators also receive `seed` via offsets, but Python/NumPy
    # RNGs are used in places sklearn does not control (e.g. FastICA inits).
    _seed = int(args.seed)
    np.random.seed(_seed)
    random.seed(_seed)
    try:
        import torch  # optional
        torch.manual_seed(_seed)
    except Exception:
        pass

    # Back up an existing artifact rather than silently overwriting.
    if output_path.exists():
        backup = output_path.with_suffix(output_path.suffix + ".bak")
        try:
            if backup.exists():
                backup.unlink()
            output_path.rename(backup)
            print(f"[train] backed up previous artifact -> {backup}", flush=True)
        except Exception as exc:
            warnings.warn(f"Could not back up {output_path}: {exc}")

    print(
        f"[train] data_folder={data_folder} pattern={args.pattern} channels={list(eeg_channels)} "
        f"full_grid={bool(args.full_grid)} top_k={int(args.top_k)} "
        f"latency_align={bool(args.latency_align)} artifact_reject={bool(args.artifact_reject)} "
        f"subject_models={not bool(args.no_subject_models)} "
        f"subject_full_select={bool(args.subject_full_select)} "
        f"global_full_select={bool(args.global_full_select)} "
        f"global_spec={str(args.global_spec_name)} "
        f"global_decode={str(args.global_decode_name)} "
        f"global_experts={max(1, int(args.global_experts))} "
        f"subject_experts={max(1, int(args.subject_experts))} "
        f"sel_w=[{float(args.sel_w_top1):.2f},{float(args.sel_w_topk):.2f},{float(args.sel_w_sim):.2f}] "
        f"sel_target_topk={float(args.sel_target_topk):.2f} "
        f"sel_min_top1={float(args.sel_min_top1):.2f}",
        flush=True,
    )
    # Effective target sampling rate: CLI > env > 0 (disabled).
    _target_fs_cli = float(getattr(args, "target_fs", 0.0) or 0.0)
    _target_fs_env = float(__import__("os").getenv("CB_TARGET_FS", "0.0") or 0.0)
    _target_fs = _target_fs_cli if _target_fs_cli > 0.0 else _target_fs_env
    train_and_save_base_model(
        data_folder=data_folder,
        pattern=str(args.pattern),
        output_path=output_path,
        seed=int(args.seed),
        top_k=max(1, int(args.top_k)),
        full_grid=bool(args.full_grid),
        eeg_channels=eeg_channels,
        apply_latency_align=bool(args.latency_align),
        apply_artifact_reject=bool(args.artifact_reject),
        target_fs=float(_target_fs),
        train_subject_models=not bool(args.no_subject_models),
        subject_full_select=bool(args.subject_full_select),
        global_full_select=bool(args.global_full_select),
        global_spec_name=str(args.global_spec_name),
        global_decode_name=str(args.global_decode_name),
        global_experts=max(1, int(args.global_experts)),
        subject_experts=max(1, int(args.subject_experts)),
        sel_w_top1=float(args.sel_w_top1),
        sel_w_topk=float(args.sel_w_topk),
        sel_w_sim=float(args.sel_w_sim),
        sel_target_topk=float(args.sel_target_topk),
        sel_topk_shortfall_penalty=float(args.sel_topk_shortfall_penalty),
        sel_min_top1=float(args.sel_min_top1),
        sel_top1_shortfall_penalty=float(args.sel_top1_shortfall_penalty),
    )
    print(f"[train] complete -> {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
