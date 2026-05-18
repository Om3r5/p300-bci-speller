"""Character N-gram language model for P300 speller re-ranking.

This module replaces the Ollama chat-LLM approach with a proper character-level
statistical language model in the style of smartphone keyboard autocorrect:

    score(c | prefix) = alpha * log P_EEG(c) + (1 - alpha) * log P_LM(c | prefix)

where P_LM is an interpolated Witten-Bell character N-gram trained on an English
wordlist plus synthetic digit and alphanumeric sequences. The cached fitted
model is persisted to ``cb_char_ngram_lm.pkl`` next to this file.

Why this design rather than a chat LLM:
 - Chat LLMs are trained for paragraph-scale fluency and ignore EEG confidence,
   so they up-weight contextually plausible characters even when the decoder
   has weak evidence for them. That hurts overall accuracy.
 - A character N-gram has exactly the inductive bias of a phone keyboard: it
   predicts the *next glyph* from the last few glyphs, which is the right
   prior for character-by-character speller output.

The module is dependency-free (stdlib only) and safe to import anywhere.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
import math
import os
import pickle
import random


# -----------------------------------------------------------------------------
# Paths / defaults
# -----------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_ORDER = int(os.getenv("CB_CHAR_LM_ORDER", "5"))
DEFAULT_CACHE_PATH = _THIS_DIR / "cb_char_ngram_lm.pkl"
DEFAULT_WORDLIST_PATH = _THIS_DIR / "english_words.txt"
SYSTEM_WORDLIST_PATH = Path("/usr/share/dict/words")


# -----------------------------------------------------------------------------
# CharNgramLM
# -----------------------------------------------------------------------------
class CharNgramLM:
    """
    What: Interpolated character N-gram language model with Witten-Bell smoothing.
    Does: Estimates ``P(next_char | prefix)`` from counts over contexts of
          length 0..order-1, mixing higher-order and lower-order estimates so
          unseen or rare contexts fall back gracefully to the unigram / uniform
          base distribution.
    Why: The P300 speller emits one character at a time, and a smartphone-style
         character N-gram is the correct prior for that output — it provides
         localized continuity without invoking sentence-level reasoning the
         EEG decoder is not conditioned on.
    """

    VERSION: int = 1

    def __init__(self, order: int = DEFAULT_ORDER) -> None:
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order: int = int(order)
        # counts[n] maps a context string of length n to a Counter of next chars.
        self.counts: List[Dict[str, Counter]] = [
            defaultdict(Counter) for _ in range(self.order)
        ]
        self.alphabet: Counter = Counter()
        # Label of the training wordlist source, e.g. "system:/usr/share/dict/words"
        # or "embedded_fallback". Stored in the pickle so downstream loaders can
        # detect that a better source is now available and rebuild.
        self.source: str = "unknown"

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, texts: Iterable[str]) -> "CharNgramLM":
        """Accumulate character N-gram counts from an iterable of strings.

        Each input string is padded on the left with ``(order - 1)`` space
        characters so the model learns start-of-string behaviour, and the
        unigram table is filled from the same pass to provide a backoff base.
        """
        pad = " " * (self.order - 1)
        for text in texts:
            s = str(text)
            if not s:
                continue
            padded = pad + s
            for i in range(self.order - 1, len(padded)):
                nxt = padded[i]
                self.alphabet[nxt] += 1
                for n in range(self.order):
                    ctx = padded[i - n:i] if n > 0 else ""
                    self.counts[n][ctx][nxt] += 1
        return self

    # ------------------------------------------------------------------
    # Probability
    # ------------------------------------------------------------------
    def _uniform_base(self, char: str) -> float:
        """Uniform-over-alphabet base distribution with a floor for OOV chars.

        The floor keeps ``log P`` finite for any character, including those
        that never appeared in training (e.g. punctuation typed into the
        speller that was excluded from the wordlist).
        """
        V = max(len(self.alphabet), 1)
        if char in self.alphabet:
            return 1.0 / V
        # OOV floor: much smaller than any seen char but still non-zero.
        return 1e-8 / V

    def _p_witten_bell(self, ctx: str, char: str) -> float:
        """Interpolated Witten-Bell probability of ``char`` given ``ctx``.

        Iterates from shortest context to longest, at each step blending the
        maximum-likelihood estimate for that context with the previously
        accumulated lower-order estimate, weighted by
        ``lambda = count(ctx) / (count(ctx) + N1+(ctx))``.
        """
        p = self._uniform_base(char)
        for n in range(0, min(len(ctx) + 1, self.order)):
            sub = ctx[len(ctx) - n:] if n > 0 else ""
            table = self.counts[n].get(sub)
            if not table:
                continue
            count_ctx = sum(table.values())
            n1plus = len(table)
            denom = count_ctx + n1plus
            if denom <= 0:
                continue
            lam = count_ctx / denom
            p_ml = table.get(char, 0) / count_ctx if count_ctx else 0.0
            p = lam * p_ml + (1.0 - lam) * p
        return max(p, 1e-12)

    def log_prob_next(
        self,
        prefix: str,
        candidates: Optional[Sequence[str]] = None,
    ) -> Dict[str, float]:
        """Return ``log P(c | prefix)`` for each requested candidate.

        If ``candidates`` is None the full trained alphabet is scored. Only
        the trailing ``order - 1`` characters of ``prefix`` are consulted,
        matching the model's Markov assumption.
        """
        ctx = str(prefix)
        if self.order > 1:
            ctx = ctx[-(self.order - 1):]
        else:
            ctx = ""
        cands = (
            list(candidates)
            if candidates is not None
            else list(self.alphabet.keys())
        )
        return {c: math.log(self._p_witten_bell(ctx, str(c))) for c in cands}

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: Union[str, Path]) -> None:
        """Pickle counts, alphabet, and training-source tag to ``path``."""
        data = {
            "version": self.VERSION,
            "order": self.order,
            "counts": [dict(d) for d in self.counts],
            "alphabet": dict(self.alphabet),
            "source": self.source,
        }
        with open(path, "wb") as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CharNgramLM":
        """Load a previously pickled model. Incompatible versions raise."""
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        if not isinstance(data, dict) or "order" not in data or "counts" not in data:
            raise ValueError(f"Unrecognized CharNgramLM cache at {path}")
        version = int(data.get("version", 0))
        if version != cls.VERSION:
            raise ValueError(
                f"CharNgramLM cache version mismatch at {path}: "
                f"found v{version}, expected v{cls.VERSION}"
            )
        obj = cls(order=int(data["order"]))
        counts: List[Dict[str, Counter]] = []
        for d in data["counts"]:
            dd: Dict[str, Counter] = defaultdict(Counter)
            for k, v in d.items():
                dd[k] = v if isinstance(v, Counter) else Counter(v)
            counts.append(dd)
        obj.counts = counts
        obj.alphabet = Counter(data["alphabet"])
        obj.source = str(data.get("source", "unknown"))
        return obj


# -----------------------------------------------------------------------------
# Default corpus construction
# -----------------------------------------------------------------------------
_EMBEDDED_FALLBACK_WORDS: Tuple[str, ...] = (
    # A compact but character-statistics-rich fallback for environments that
    # lack both a workspace wordlist and /usr/share/dict/words. This is not a
    # coverage list — it exists only to give the N-gram realistic English
    # character bigram/trigram/tetragram frequencies when no dictionary file
    # is reachable (e.g. headless CI). High-frequency function words,
    # pronouns, common verbs, and a broad sample of nouns/adjectives.
    "THE", "OF", "AND", "TO", "IN", "A", "IS", "THAT", "FOR", "IT",
    "AS", "WAS", "WITH", "BE", "BY", "ON", "NOT", "HE", "I", "THIS",
    "ARE", "OR", "HIS", "FROM", "AT", "WHICH", "BUT", "HAVE", "AN", "HAD",
    "THEY", "YOU", "WERE", "THEIR", "ONE", "ALL", "WE", "CAN", "HER", "HAS",
    "THERE", "BEEN", "IF", "MORE", "WHEN", "WILL", "WOULD", "WHO", "SO", "NO",
    "OUT", "UP", "SAID", "WHAT", "DO", "ABOUT", "INTO", "THAN", "ITS", "SOME",
    "COULD", "TIME", "THESE", "TWO", "MAY", "THEN", "OTHER", "ONLY", "ANY", "MY",
    "NEW", "YEAR", "OVER", "LIKE", "ALSO", "BACK", "AFTER", "FIRST", "WELL", "WAY",
    "EVEN", "WANT", "BECAUSE", "SHOULD", "THROUGH", "BEING", "MADE", "BEFORE", "MUCH", "WHERE",
    "MOST", "THOSE", "PEOPLE", "WORK", "LIFE", "DAY", "GET", "USE", "MAN", "FIND",
    "HERE", "THING", "GIVE", "MANY", "WELL", "WORLD", "STILL", "BETWEEN", "NAME", "HOME",
    "NIGHT", "POINT", "HAND", "EYE", "HEAD", "HOUSE", "WORD", "BOOK", "WATER", "ROOM",
    "MOTHER", "FATHER", "CHILD", "FAMILY", "FRIEND", "STORY", "MONEY", "STATE", "COUNTRY", "CITY",
    "SIDE", "KIND", "FACE", "FACT", "CASE", "PART", "PLACE", "GROUP", "PROBLEM", "COMPANY",
    "SYSTEM", "PROGRAM", "QUESTION", "GOVERNMENT", "NUMBER", "COURSE", "WEEK", "MONTH", "POWER", "AREA",
    "RIGHT", "LEFT", "LIGHT", "EARLY", "LONG", "LITTLE", "OLD", "HIGH", "SMALL", "LARGE",
    "YOUNG", "GOOD", "GREAT", "LAST", "NEXT", "OWN", "SAME", "LATE", "EARLY", "REAL",
    "THINK", "KNOW", "TAKE", "SEE", "COME", "LOOK", "WANT", "FEEL", "TRY", "LEAVE",
    "CALL", "TELL", "SEEM", "MOVE", "LIVE", "BELIEVE", "BRING", "HAPPEN", "WRITE", "PROVIDE",
    "MEAN", "KEEP", "HOLD", "TURN", "START", "SHOW", "HEAR", "PLAY", "RUN", "READ",
    "SPEAK", "WALK", "WIN", "OFFER", "REMEMBER", "CONSIDER", "APPEAR", "BUY", "WAIT", "SERVE",
    "DIE", "SEND", "EXPECT", "BUILD", "STAY", "FALL", "CUT", "REACH", "KILL", "REMAIN",
    "PUBLIC", "HUMAN", "LOCAL", "SOCIAL", "NATIONAL", "POLITICAL", "ECONOMIC", "PERSONAL", "COMMON", "NATURAL",
    "SIMPLE", "FULL", "STRONG", "EASY", "HARD", "AVAILABLE", "IMPORTANT", "POSSIBLE", "DIFFERENT", "NECESSARY",
    "BIG", "HOT", "COLD", "BLACK", "WHITE", "RED", "BLUE", "GREEN", "YELLOW", "BROWN",
    "ABLE", "CLEAR", "CERTAIN", "DEEP", "FREE", "HEAVY", "HAPPY", "SAD", "NICE", "BEST",
    "APPLE", "BANANA", "CHERRY", "GRAPE", "LEMON", "ORANGE", "PEACH", "PEAR", "PLUM", "MANGO",
    "CAT", "DOG", "FISH", "BIRD", "HORSE", "COW", "SHEEP", "MOUSE", "TIGER", "LION",
    "TREE", "FLOWER", "GRASS", "LEAF", "PLANT", "FOREST", "RIVER", "OCEAN", "LAKE", "MOUNTAIN",
    "MORNING", "EVENING", "SUMMER", "WINTER", "SPRING", "AUTUMN", "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY",
    "FRIDAY", "SATURDAY", "SUNDAY", "JANUARY", "FEBRUARY", "MARCH", "APRIL", "JUNE", "JULY", "AUGUST",
    "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER", "NORTH", "SOUTH", "EAST", "WEST", "CENTER", "STATE",
    "ABOUT", "AGAIN", "AGAINST", "ALMOST", "ALREADY", "ALTHOUGH", "ALWAYS", "AMONG", "ANOTHER", "ANYONE",
    "AROUND", "BECAME", "BEGAN", "BEGIN", "BEHIND", "BELOW", "BESIDE", "BETTER", "BEYOND", "BOTH",
    "CANNOT", "DURING", "ENOUGH", "EVERY", "EXCEPT", "FAMILY", "FATHER", "FINALLY", "FOLLOW", "FURTHER",
    "GENERAL", "GENERATE", "GREATER", "GROWN", "HAPPEN", "HIMSELF", "HERSELF", "INSTEAD", "LATER", "LEARN",
    "LITTLE", "MANAGE", "MATTER", "MOMENT", "NEARLY", "NEVER", "NOTHING", "NUMBER", "OFTEN", "OTHER",
    "PERHAPS", "PERSON", "PICTURE", "POSSIBLE", "PRESENT", "PROCESS", "QUICKLY", "RATHER", "REALLY", "REMEMBER",
    "SEVERAL", "SIMPLE", "SINGLE", "SOMEONE", "SOMETHING", "SOMETIMES", "SPECIAL", "STUDENT", "STUDY", "SUDDENLY",
    "TEACHER", "TODAY", "TOGETHER", "TOWARD", "TRULY", "UNDER", "UNTIL", "USUALLY", "VARIOUS", "WATER",
    "WITHIN", "WITHOUT", "YOURSELF", "YOUTH", "HELLO", "WELCOME", "THANK", "PLEASE", "SORRY", "FRIEND",
    "QUICK", "BROWN", "FOX", "JUMPS", "OVER", "LAZY", "DOG", "PACK", "BOX", "WITH",
    "FIVE", "DOZEN", "LIQUOR", "JUGS", "ZEBRAS", "QUILT", "EXAMINE", "OBJECT", "MAGIC", "WINDOW",
    "COMPUTER", "SOFTWARE", "INTERNET", "NETWORK", "KEYBOARD", "SCREEN", "LANGUAGE", "MACHINE", "SYSTEM", "DATA",
    "SCIENCE", "STUDY", "RESEARCH", "ANALYSIS", "PROJECT", "EXPERIMENT", "SIGNAL", "PATTERN", "MODEL", "RESULT",
    "NUMBER", "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT",
    "NINE", "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN", "TWENTY", "THIRTY",
    "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY", "HUNDRED", "THOUSAND", "MILLION", "BILLION",
)


def _load_wordlist() -> Tuple[List[str], str]:
    """Collect uppercase ASCII words from the workspace or system wordlist.

    Search order: ``english_words.txt`` next to this file, the macOS/Linux
    ``/usr/share/dict/words`` system list, and finally the embedded fallback
    list. Returns the words together with a string describing the source so
    the pre-fit CLI can log where its training data came from.
    """
    from typing import Tuple as _Tuple  # local: keep module-level Tuple import tidy
    _ = _Tuple  # silence unused import warnings in strict linters
    sources: List[Tuple[Path, str]] = [
        (DEFAULT_WORDLIST_PATH, f"workspace:{DEFAULT_WORDLIST_PATH.name}"),
        (SYSTEM_WORDLIST_PATH, "system:/usr/share/dict/words"),
    ]
    for path, label in sources:
        try:
            if not path.is_file():
                continue
            words: List[str] = []
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                w = line.strip().upper()
                if not (2 <= len(w) <= 16):
                    continue
                if not all("A" <= c <= "Z" for c in w):
                    continue
                words.append(w)
            if words:
                return words, label
        except OSError:
            continue
    return list(_EMBEDDED_FALLBACK_WORDS), "embedded_fallback"


def _collect_training_corpus() -> Tuple[List[str], str]:
    """Assemble the training corpus for the default LM.

    The corpus is three streams interleaved:
      1. English words joined in small chunks with spaces so the model learns
         space-boundary transitions (e.g. the letter after a word-initial space
         distribution).
      2. Synthetic purely-numeric strings to cover codes like "5149736" that
         appear in the speller test phrases.
      3. Synthetic mixed alphanumeric strings as a soft prior for any mixed
         uppercase-plus-digit sequences.

    Returns the corpus strings together with a short source label that the
    pre-fit CLI prints so the user can confirm which wordlist was picked up.
    """
    words, source = _load_wordlist()
    corpus: List[str] = []

    # Stream 1: word chunks joined with spaces.
    if words:
        rng = random.Random(42)
        rng.shuffle(words)
        buf: List[str] = []
        for w in words:
            buf.append(w)
            if len(buf) >= 8:
                corpus.append(" ".join(buf))
                buf = []
        if buf:
            corpus.append(" ".join(buf))

    # Stream 2: pure-digit strings.
    rng2 = random.Random(7)
    for _ in range(2000):
        k = rng2.randint(3, 9)
        corpus.append("".join(str(rng2.randint(0, 9)) for _ in range(k)))

    # Stream 3: short alphanumeric strings (biased to letters).
    alpha_digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 4 + "0123456789"
    for _ in range(500):
        k = rng2.randint(3, 9)
        corpus.append("".join(rng2.choice(alpha_digits) for _ in range(k)))

    return corpus, source


# -----------------------------------------------------------------------------
# Cached default loader
# -----------------------------------------------------------------------------
_DEFAULT_LM: Optional[CharNgramLM] = None


def _cache_path() -> Path:
    """Resolve the on-disk path for the pickled default model."""
    return Path(os.getenv("CB_CHAR_LM_CACHE", str(DEFAULT_CACHE_PATH)))


def build_default_lm(cache: bool = True) -> Tuple[CharNgramLM, str]:
    """Fit a fresh default LM and optionally persist it to disk.

    Returns ``(lm, source_label)`` where ``source_label`` indicates which
    wordlist fed the corpus (``workspace:...``, ``system:...``, or
    ``embedded_fallback``).
    """
    corpus, source = _collect_training_corpus()
    lm = CharNgramLM(order=DEFAULT_ORDER)
    lm.fit(corpus)
    lm.source = source
    if cache:
        try:
            lm.save(_cache_path())
        except OSError:
            # Cache failure is non-fatal; the caller still gets a working LM.
            pass
    return lm, source


def _best_available_source() -> str:
    """Return the label of the best wordlist source reachable on this host.

    This is used to decide whether a cached pickle was trained from the same
    (or better) source we could read right now, so e.g. a sandbox-fit pickle
    that used the embedded fallback will be rebuilt automatically on a host
    where ``/usr/share/dict/words`` is available.
    """
    if DEFAULT_WORDLIST_PATH.is_file():
        return f"workspace:{DEFAULT_WORDLIST_PATH.name}"
    if SYSTEM_WORDLIST_PATH.is_file():
        return "system:/usr/share/dict/words"
    return "embedded_fallback"


def _source_tier(source: str) -> int:
    """Ordered quality tier of a wordlist source (higher = better)."""
    if source.startswith("workspace:"):
        return 3
    if source.startswith("system:"):
        return 2
    if source == "embedded_fallback":
        return 1
    return 0


def default_lm(force_rebuild: bool = False) -> CharNgramLM:
    """Return the process-wide default LM, loading from cache if possible.

    On first call this reads ``cb_char_ngram_lm.pkl`` if present, or fits a
    fresh model from the wordlist and caches it. If the cached model was
    trained from a lower-tier source than what is currently reachable on
    this host (e.g. the pkl was shipped with the repo using the embedded
    fallback, and the user is on macOS with ``/usr/share/dict/words``
    available), it is rebuilt automatically so the user always gets the
    best available LM.

    Pass ``force_rebuild=True`` to ignore the cache and refit.
    """
    global _DEFAULT_LM
    if not force_rebuild and _DEFAULT_LM is not None:
        return _DEFAULT_LM
    path = _cache_path()
    best_avail = _best_available_source()
    if not force_rebuild and path.is_file():
        try:
            cached = CharNgramLM.load(path)
            if _source_tier(cached.source) >= _source_tier(best_avail):
                _DEFAULT_LM = cached
                return _DEFAULT_LM
        except (ValueError, OSError, pickle.UnpicklingError, EOFError):
            # Fall through to rebuild if the cache is broken or outdated.
            pass
    lm, _source = build_default_lm(cache=True)
    _DEFAULT_LM = lm
    return _DEFAULT_LM


__all__ = [
    "CharNgramLM",
    "DEFAULT_ORDER",
    "DEFAULT_CACHE_PATH",
    "build_default_lm",
    "default_lm",
]


if __name__ == "__main__":
    # Running this file directly (re)builds and caches the default model so
    # the first pipeline run does not pay the fit cost.
    lm, source = build_default_lm(cache=True)
    saved = _cache_path()
    print(
        f"[cb_char_ngram_lm] fit order={lm.order} alphabet={len(lm.alphabet)} "
        f"source={source} -> {saved}"
    )
