"""Word-level next-token predictor for the speller's word-completion row.

What this module does
---------------------
Given a typed character history (e.g. ``"HELLO WOR"``), returns a
ranked list of word candidates that could complete the current
in-progress token (``"WORLD"``, ``"WORRY"``, ``"WORK"``, ...). Each
candidate is scored by character-N-gram log-probability so the
ranking is directly comparable across dictionary-lookup and
free-form beam-search paths.

Two consumers
-------------
1. **Live speller UI** — populates the bottom row of the character
   matrix with 6–8 predicted words, letting the user select a whole
   word in one flash sequence instead of typing each remaining
   character.
2. **Offline word-row ablation variant** — simulates the effect of
   word-row selection on effective ITR by replaying recorded sessions
   and counting a "word-hit event" (worth N character events) whenever
   the predictor's top-N contains the target's remaining word suffix.

Design principles
-----------------
* **Additive, not overriding.** This module is an additive consumer of
  the N-gram language model. It does *not* override the EEG top-K. The
  cross-validated ablation showed that naive LM rescoring of EEG
  candidates is net-negative; the word-row is instead a parallel
  selection mechanism (predictive-flashing-style), so the LM prior is
  used to *propose new options* rather than reorder existing ones.
* **Comparable scoring.** All candidates are scored by the same
  character-N-gram log-probability function, so dictionary-lookup hits
  and free-form beam-search continuations live on the same scale.
* **Graceful degradation.** If the N-gram LM cannot be loaded (no
  cache, no wordlist, no fallback), the predictor returns an empty
  list rather than raising — callers treat that as "no predictions
  available" and fall back to normal per-character selection.

How it fits in the pipeline
---------------------------
Imports the cached N-gram from ``cb_char_ngram_lm``. Imported by the
offline ablation harness (``cb_evaluate_offline``) for the word_row
variant and by the live runner for the on-screen word row.

Key entry point: :func:`predict_words`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Configuration (env-overridable to support quick CLI sweeps)
# ---------------------------------------------------------------------------
DEFAULT_TOP_N: int = int(os.getenv("CB_WORD_TOP_N", "6"))
DEFAULT_MIN_WORD_LEN: int = int(os.getenv("CB_WORD_MIN_LEN", "2"))
DEFAULT_MAX_WORD_LEN: int = int(os.getenv("CB_WORD_MAX_LEN", "12"))
DEFAULT_BEAM_WIDTH: int = int(os.getenv("CB_WORD_BEAM_WIDTH", "24"))
DEFAULT_DICT_SCAN_CAP: int = int(os.getenv("CB_WORD_DICT_SCAN_CAP", "200"))
# Additive log-score bonus for candidates the dictionary validated. The
# N-gram LM's free-form beam search routinely surfaces plausible-sounding
# non-words (e.g. "BECAUTION" beating "BECAUSE" on continuation log-prob
# alone), because a char-level model cannot encode morphological word
# boundaries. A small dictionary bonus corrects the most egregious cases
# without fully overriding the LM: LM-only candidates can still win if
# their log-prob is more than ``CB_WORD_DICT_BONUS`` nats better than the
# nearest dictionary hit. Tuned conservatively — raise it if you see
# dict hits consistently outranked by obvious non-words.
DEFAULT_DICT_BONUS: float = float(os.getenv("CB_WORD_DICT_BONUS", "1.5"))

# Only upper-case ASCII letters are legal word characters for the CB speller.
# Digits are intentionally excluded: digit sequences (like "514") are not
# "words" in the autocomplete sense and are better handled by per-character
# EEG selection.
_ALPHA_RE = re.compile(r"^[A-Z]+$")


@dataclass(frozen=True)
class WordCandidate:
    """A single word-completion candidate.

    ``word`` is uppercase ASCII and does NOT include the current prefix's
    already-typed characters — it IS the full word (prefix + continuation).
    ``log_score`` is the sum of per-character log-probabilities under the
    N-gram LM, conditioned on the pre-prefix context. Higher is better.
    ``source`` indicates how the candidate was found:

    - ``"dict"``: the word appears in the training wordlist and its LM
      score was computed from the dictionary path only.
    - ``"ngram"``: the word was constructed by free-form LM beam search
      and was NOT in the dictionary.
    - ``"both"``: found on both paths; the best of the two scores wins.
    """

    word: str
    log_score: float
    source: str = "ngram"


@dataclass
class _PredictorCaches:
    """Module-level caches so repeated calls amortise dict loading."""

    wordlist_sorted: Optional[List[str]] = None
    wordlist_source: str = ""
    lm_loaded: bool = False
    lm_error: str = ""
    prefix_index: Dict[str, List[str]] = field(default_factory=dict)


_CACHES = _PredictorCaches()


# ---------------------------------------------------------------------------
# History parsing
# ---------------------------------------------------------------------------
def _split_history(history: str) -> Tuple[str, str]:
    """Return ``(context, prefix)`` where ``prefix`` is the current token.

    The prefix is whatever comes after the last space character in
    ``history`` (uppercased, alpha-only). If the history is empty or ends
    in whitespace, the prefix is the empty string and we are predicting
    the *first* character of a new word.

    Any non-alpha trailing characters (digits, punctuation) zero-out the
    prefix: the predictor only speaks uppercase English. Callers that
    type digits should fall back to per-character EEG selection anyway.
    """
    if not history:
        return "", ""
    s = str(history).upper()
    # Split on any whitespace, keep the remainder as in-progress prefix.
    parts = s.rsplit(" ", 1)
    if len(parts) == 1:
        context = ""
        prefix = parts[0]
    else:
        context, prefix = parts[0] + " ", parts[1]
    # Drop prefix if it contains any non-alpha character; the predictor
    # cannot meaningfully extend a mixed alphanumeric prefix.
    if prefix and not _ALPHA_RE.match(prefix):
        return history, ""
    return context, prefix


# ---------------------------------------------------------------------------
# Wordlist loading (shared with cb_char_ngram_lm)
# ---------------------------------------------------------------------------
def _ensure_wordlist() -> List[str]:
    """Load and sort the training wordlist, cached across calls.

    Reuses :func:`cb_char_ngram_lm._load_wordlist` so the predictor and
    the LM always see the same vocabulary. Returns an empty list on
    any load failure.
    """
    if _CACHES.wordlist_sorted is not None:
        return _CACHES.wordlist_sorted
    try:
        from cb_char_ngram_lm import _load_wordlist
    except ImportError:
        _CACHES.wordlist_sorted = []
        _CACHES.wordlist_source = "import_failed"
        return []
    try:
        words, source = _load_wordlist()
    except OSError:
        _CACHES.wordlist_sorted = []
        _CACHES.wordlist_source = "load_failed"
        return []
    # Deduplicate, uppercase, alpha-only, length gate.
    seen: Dict[str, None] = {}
    for w in words:
        u = str(w).strip().upper()
        if not _ALPHA_RE.match(u):
            continue
        if DEFAULT_MIN_WORD_LEN <= len(u) <= DEFAULT_MAX_WORD_LEN:
            seen.setdefault(u, None)
    _CACHES.wordlist_sorted = sorted(seen.keys())
    _CACHES.wordlist_source = source
    return _CACHES.wordlist_sorted


def _prefix_slice(prefix: str, cap: int = DEFAULT_DICT_SCAN_CAP) -> List[str]:
    """Return up to ``cap`` dictionary words starting with ``prefix``.

    Uses bisect on the sorted wordlist so the cost is O(log n) to locate
    the window, then a linear scan while the prefix matches. Results are
    memoised by prefix so repeated queries within one speller session
    are effectively free.
    """
    prefix_u = str(prefix).upper()
    cached = _CACHES.prefix_index.get(prefix_u)
    if cached is not None:
        return cached[:cap]
    words = _ensure_wordlist()
    if not words:
        _CACHES.prefix_index[prefix_u] = []
        return []
    if not prefix_u:
        # Empty prefix: return the most common words by length-prior
        # (short words are slightly favoured, but we defer true ordering
        # to LM scoring downstream).
        top = words[: cap * 4]
        _CACHES.prefix_index[prefix_u] = top
        return top[:cap]
    # Binary search for the window of matching words.
    import bisect

    lo = bisect.bisect_left(words, prefix_u)
    hits: List[str] = []
    for i in range(lo, len(words)):
        w = words[i]
        if not w.startswith(prefix_u):
            break
        hits.append(w)
        if len(hits) >= cap * 4:
            break
    _CACHES.prefix_index[prefix_u] = hits
    return hits[:cap]


# ---------------------------------------------------------------------------
# LM loading
# ---------------------------------------------------------------------------
def _get_lm():
    """Lazy-load the default N-gram LM. Returns ``None`` on any failure."""
    try:
        from cb_char_ngram_lm import default_lm
    except ImportError as exc:
        _CACHES.lm_error = f"import: {exc}"
        return None
    try:
        lm = default_lm()
    except (OSError, ValueError, RuntimeError) as exc:
        _CACHES.lm_error = f"load: {exc}"
        return None
    _CACHES.lm_loaded = True
    return lm


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def _score_word_given_prefix(
    lm,
    prefix_context: str,
    word: str,
) -> float:
    """``log P(completion | prefix_context)`` + terminator bonus.

    Score is the sum of per-character log-probs for the characters that
    EXTEND the already-typed prefix, plus the log-prob of the word
    boundary (space) immediately after the full word. The log-prob of
    the already-typed prefix itself is excluded — it is constant across
    candidates and would only add numerical noise.

    ``prefix_context`` is the LM context to condition on at character 0
    of the completion, i.e. the full typed history up to and including
    the current in-progress token characters.
    """
    if not word:
        return -math.inf
    ctx = prefix_context
    total = 0.0
    # Score each character of the full word beyond what's already in ctx.
    # We assume ctx ends at the boundary of the in-progress prefix. To get
    # there, we score the continuation only (caller passes the prefix as
    # part of ctx).
    # Here we expect ctx to already equal prefix_context (i.e. what was
    # typed). The word is the FULL word including prefix, so we compute
    # the log-prob of word[len(prefix_so_far):] but the caller's prefix
    # is embedded in ctx. Handling:
    #   caller passes ctx = <full history up to and including the prefix>
    #   and word = full target word, but we only have ctx excluding any
    #   "future" chars. So iterate over all remaining chars.
    # To stay robust to caller misuse, we detect the overlap and only
    # score the uncovered suffix.
    ctx_tail = ctx[-len(word):] if len(ctx) >= len(word) else ctx
    # Find longest prefix of ``word`` that matches the tail of ``ctx``.
    overlap = 0
    for k in range(min(len(word), len(ctx)), 0, -1):
        if ctx.endswith(word[:k]):
            overlap = k
            break
    cursor = ctx  # we'll extend this as we score
    for i in range(overlap, len(word)):
        ch = word[i]
        lp_map = lm.log_prob_next(cursor, candidates=[ch])
        total += float(lp_map.get(ch, math.log(1e-12)))
        cursor = cursor + ch
    # Terminator bonus: how likely is a space after this full word?
    lp_map = lm.log_prob_next(cursor, candidates=[" "])
    total += float(lp_map.get(" ", math.log(1e-12)))
    return total


def _beam_search_completions(
    lm,
    prefix_context: str,
    prefix_so_far: str,
    *,
    beam_width: int,
    max_length: int,
    min_length: int,
) -> List[Tuple[str, float]]:
    """LM-only beam search that extends ``prefix_so_far`` character by character.

    At each step each beam is extended by every letter in ``A-Z`` plus a
    space terminator. Letters produce new open beams; spaces finalise
    the beam as a completed word candidate. Beams are pruned to
    ``beam_width`` by cumulative log-probability.
    """
    if max_length <= len(prefix_so_far):
        return []
    # (word_so_far, cumulative_log_score, cursor_for_lm)
    beams: List[Tuple[str, float, str]] = [(prefix_so_far, 0.0, prefix_context)]
    completed: List[Tuple[str, float]] = []
    letters = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    query = letters + [" "]

    for _step in range(max_length - len(prefix_so_far) + 1):
        if not beams:
            break
        new_beams: List[Tuple[str, float, str]] = []
        for word_so_far, score, cursor in beams:
            lp_map = lm.log_prob_next(cursor, candidates=query)
            for ch in query:
                lp = float(lp_map.get(ch, math.log(1e-12)))
                new_score = score + lp
                if ch == " ":
                    if len(word_so_far) >= min_length:
                        completed.append((word_so_far, new_score))
                    # Don't extend past a space terminator.
                    continue
                if len(word_so_far) + 1 > max_length:
                    continue
                new_beams.append((word_so_far + ch, new_score, cursor + ch))
        new_beams.sort(key=lambda t: t[1], reverse=True)
        beams = new_beams[:beam_width]

    # Also allow an implicit "end of message" terminator for the top-beam
    # word at max length, so we don't starve very long prefixes.
    for word_so_far, score, _cursor in beams:
        if len(word_so_far) >= min_length:
            completed.append((word_so_far, score))

    return completed


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def predict_words(
    history: str,
    top_n: int = DEFAULT_TOP_N,
    *,
    min_length: int = DEFAULT_MIN_WORD_LEN,
    max_length: int = DEFAULT_MAX_WORD_LEN,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    include_prefix_only: bool = False,
) -> List[WordCandidate]:
    """Return up to ``top_n`` ranked word completions for the current token.

    :param history: everything typed so far, optionally with spaces.
    :param top_n: maximum number of candidates to return.
    :param min_length: drop candidates shorter than this (default 2).
    :param max_length: beam search depth cap.
    :param beam_width: LM beam search width.
    :param include_prefix_only: if True, a bare ``prefix`` (the word typed
        so far) counts as a valid candidate even if the LM has not
        finalised it. Useful for the word-row UI to show the user what
        they've typed alongside the completions.

    :returns: list of :class:`WordCandidate`, sorted by descending score.
        Empty list if the LM cannot be loaded and no dictionary words
        match — signal to the caller to fall back to per-character
        selection.
    """
    context, prefix = _split_history(history)
    lm = _get_lm()

    # Accumulators keyed by word; keep the best score seen per word.
    best: Dict[str, Tuple[float, str]] = {}

    # -- Dictionary path -------------------------------------------------
    dict_hits = _prefix_slice(prefix)
    if lm is not None and dict_hits:
        for word in dict_hits:
            if len(word) < min_length or len(word) > max_length:
                continue
            s = _score_word_given_prefix(lm, context + prefix, word)
            prev = best.get(word)
            if prev is None or s > prev[0]:
                best[word] = (s, "dict")

    # -- LM beam-search path ---------------------------------------------
    if lm is not None:
        for word, score in _beam_search_completions(
            lm,
            context + prefix,
            prefix,
            beam_width=beam_width,
            max_length=max_length,
            min_length=min_length,
        ):
            prev = best.get(word)
            if prev is None:
                best[word] = (score, "ngram")
            elif score > prev[0]:
                best[word] = (score, "both" if prev[1] == "dict" else "ngram")
            else:
                # prev is better; mark source as 'both' if we hit from both paths.
                if prev[1] == "dict":
                    best[word] = (prev[0], "both")

    # -- Optional: include the raw prefix as its own candidate -----------
    if include_prefix_only and prefix and prefix not in best and len(prefix) >= min_length:
        # Score the prefix as an already-complete word (no extension).
        if lm is not None:
            lp_map = lm.log_prob_next(context + prefix, candidates=[" "])
            s = float(lp_map.get(" ", math.log(1e-12)))
        else:
            s = math.log(1e-9)
        best[prefix] = (s, "prefix")

    if not best:
        # Final fallback: no LM, no dict → at least return dict_hits raw
        # if we somehow have any (we shouldn't, since the LM block above
        # is the only path that populated ``best``).
        for word in dict_hits[:top_n]:
            best[word] = (0.0, "dict")

    # Filter ngram-only short words: for candidates <= 3 chars the LM
    # beam tends to finalise fragments (e.g. "TH", "ER", "IC") that read
    # as plausible digraphs but are not useful completions. Require dict
    # validation for anything that short so 2- and 3-letter results are
    # restricted to real function words ("AN", "IS", "OF", "THE").
    filtered: Dict[str, Tuple[float, str]] = {}
    for word, (score, src) in best.items():
        if len(word) <= 3 and src == "ngram":
            continue
        filtered[word] = (score, src)
    best = filtered

    # Apply dictionary-validation bonus. Candidates found in the wordlist
    # (source = "dict" or "both") get an additive log-score boost so the
    # LM beam cannot routinely surface plausible-sounding non-words ahead
    # of valid words with similar continuation probabilities.
    def _bonus(source: str) -> float:
        if source in ("dict", "both", "prefix"):
            return DEFAULT_DICT_BONUS
        return 0.0

    ranked = sorted(
        best.items(),
        key=lambda kv: kv[1][0] + _bonus(kv[1][1]),
        reverse=True,
    )
    return [
        WordCandidate(word=w, log_score=float(s + _bonus(src)), source=src)
        for w, (s, src) in ranked[:top_n]
    ]


def get_debug_state() -> Dict[str, object]:
    """Introspection helper — returns the predictor's internal cache state."""
    return {
        "wordlist_loaded": _CACHES.wordlist_sorted is not None,
        "wordlist_count": (
            len(_CACHES.wordlist_sorted) if _CACHES.wordlist_sorted else 0
        ),
        "wordlist_source": _CACHES.wordlist_source,
        "lm_loaded": _CACHES.lm_loaded,
        "lm_error": _CACHES.lm_error,
        "prefix_index_size": len(_CACHES.prefix_index),
    }


__all__ = [
    "WordCandidate",
    "predict_words",
    "get_debug_state",
    "DEFAULT_TOP_N",
    "DEFAULT_MIN_WORD_LEN",
    "DEFAULT_MAX_WORD_LEN",
    "DEFAULT_BEAM_WIDTH",
]
