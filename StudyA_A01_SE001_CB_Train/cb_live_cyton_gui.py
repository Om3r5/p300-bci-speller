"""Live P300 checkerboard speller for the OpenBCI Cyton (8-channel) board.

What this script does
---------------------
Streams live EEG from an OpenBCI Cyton via BrainFlow, drives the
checkerboard flash schedule, computes a per-flash P300 score in real
time using a pre-trained pickle artefact, accumulates per-character
posteriors, and emits one character per selection via the
``P300SpellerGUI`` UI from ``cb_interface_gui``. Optionally runs the
frontal-channel EOG blink detector from ``cb_eog_blink`` in parallel
to provide a "delete last character" trigger.

Why it exists
-------------
This is the production live runner — the script the user clicks Run
on at session start to operate the speller with a real headset. It is
the only entry point that combines (a) BrainFlow acquisition, (b) the
shared decode primitives, (c) the trained pickle artefact, (d) the
Qt-based speller UI, and (e) optional hybrid-input modalities.

How it fits in the pipeline
---------------------------
* Acquires raw EEG via BrainFlow's Cyton driver.
* Loads a pre-trained artefact (typically produced by
  ``cb_refit_for_pilot.py`` or ``cb_refit_for_studyf.py``) and feeds
  every flash window through the matching feature extractor and
  classifier defined in ``cb_decode_core``.
* Renders the character matrix and live-typing widget via
  ``cb_interface_gui.P300SpellerGUI``.
* Optionally instantiates ``cb_eog_blink.BlinkDetector`` for the
  backspace pathway.
* Calls the sentence-LLM corrector from ``cb_llm_sentence`` at the
  end of a message for post-decode lexical clean-up.

Limitations
-----------
* Online prototype only — not a medical device, not validated for
  clinical use, and not certified for any safety-critical application.
* Requires BrainFlow: ``pip install brainflow``.

Usage
-----
Click Run on this file in PyCharm. The opening dialog lets the user
pick the artefact file, channel map, and optional blink-detection
configuration before the acquisition thread starts.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
import math
import pickle
from pathlib import Path
import threading
import time
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

# PyCharm click-run bootstrap: guarantee this script's folder is importable
# even when the IDE's working-directory / project-root differs.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos
from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from cb_interface_gui import (
    DEFAULT_CHAR_LABELS,
    P300SpellerGUI,
    is_user_facing_symbol,
)
# Shared pipeline primitives. Previously lived in Python_Pipeline.py.
import cb_decode_core as pp
# A1 hybrid-input: EOG blink detector for backspace control. Optional —
# only instantiated when LiveCytonConfig.enable_blink_detector=True so that
# the import is required only for users running the hybrid configuration.
try:
    from cb_eog_blink import BlinkDetector, BlinkDetectorConfig
    _BLINK_DETECTOR_AVAILABLE = True
except Exception:  # pragma: no cover — defensive
    BlinkDetector = None  # type: ignore[assignment]
    BlinkDetectorConfig = None  # type: ignore[assignment]
    _BLINK_DETECTOR_AVAILABLE = False
# Pickle-compat shim so legacy base-model artifacts (saved with module path
# Python_Pipeline.*) still load through cb_decode_core. Must be installed
# before any pickle.load call.
import sys as _sys
_sys.modules.setdefault("Python_Pipeline", pp)
_sys.modules.setdefault("bigP3BCI.StudyA_A01_SE001_CB_Train.Python_Pipeline", pp)

# Optional char-LLM (Ollama) used only at word-commit boundaries when
# ``CB_LIVE_ENABLE_CHAR_LLM=1``. Failures are logged but never block typing.
try:
    from cb_llm_char import choose_text_from_candidates as _llm_char_choose_text
    from cb_llm_char import get_last_error as _llm_char_last_error
except Exception:  # pragma: no cover - optional
    def _llm_char_choose_text(candidates, history=""):  # type: ignore[no-redef]
        return str(candidates[0]) if candidates else ""

    def _llm_char_last_error() -> str:  # type: ignore[no-redef]
        return ""

try:
    from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
except Exception as exc:  # pragma: no cover - runtime dependency guard
    BoardIds = None  # type: ignore[assignment]
    BoardShim = None  # type: ignore[assignment]
    BrainFlowInputParams = None  # type: ignore[assignment]
    _BRAINFLOW_IMPORT_ERROR = str(exc)
else:
    _BRAINFLOW_IMPORT_ERROR = ""


WORDLIST_ENV = "CB_WORDLIST_PATH"

# ---------------------------------------------------------------------------
# Env-tuned live knobs (added in the live-adaptation upgrade pass).
# ---------------------------------------------------------------------------
# Posterior-max early stopping: stop flashing as soon as the best Bayesian
# posterior exceeds this threshold (and the minimum rounds have been flashed).
# Set to 0 to disable and fall back to the calibration threshold logic.
_LIVE_EARLY_STOP_PROB = float(os.getenv("CB_EARLY_STOP_PROB", "0.9"))
# Enable the optional char-LLM refinement hook at word commit boundaries.
_LIVE_ENABLE_CHAR_LLM = os.getenv("CB_LIVE_ENABLE_CHAR_LLM", "0").strip().lower() in {
    "1", "true", "yes", "on"
}
# How often to run a background Platt refit during typing (in committed chars).
_LIVE_ROLLING_PLATT_EVERY = int(os.getenv("CB_LIVE_ROLLING_PLATT_EVERY", "20"))
# Rolling drift window size in seconds for per-channel mean subtraction.
_LIVE_DRIFT_WINDOW_S = float(os.getenv("CB_LIVE_DRIFT_WINDOW_S", "60"))
# If avg top posterior falls below this for K recent chars, warn the user.
_LIVE_POSTERIOR_FLOOR = float(os.getenv("CB_LIVE_POSTERIOR_FLOOR", "0.55"))
_LIVE_POSTERIOR_FLOOR_WINDOW = int(os.getenv("CB_LIVE_POSTERIOR_FLOOR_WINDOW", "8"))

# ---------------------------------------------------------------------------
# Hard-coded runtime defaults for your setup (applied in main()).
# ---------------------------------------------------------------------------
HARDCODED_CONNECTION_MODE = "serial"
HARDCODED_SERIAL_PORT = "/dev/cu.usbserial-DP05IJKB"
HARDCODED_FLASH_MODE = "camera"
HARDCODED_CAMERA_INDEX = 0
HARDCODED_CAMERA_FPS = 15.0
# 2-channel pilot artefact, refit by cb_refit_for_pilot.py on Cz+Pz only —
# matches the 10-20 cap's electrode set (POz and Oz are absent on the cap).
HARDCODED_MODEL_ARTIFACT_PATH = "cb_live_base_model_pilot.pkl"
# Pilot electrode map: Fp1, Fp2 for blink (channels 1, 2); Cz, Pz for speller
# (channels 7, 8 — the standard wiring on this user's Cyton). If you swap
# Cz/Pz to other Cyton pins to work around a hardware issue, override here
# OR via the startup dialog — strict_electrode_map=True requires this map
# to be non-empty.
HARDCODED_ELECTRODE_MAP = "Fp1:1,Fp2:2,Cz:7,Pz:8"


def _discover_bluetooth_serial_port() -> str:
    """
    What: Discovery helper `_discover_bluetooth_serial_port`.
    Does: Scans local `/dev` serial nodes and returns a likely Bluetooth/OpenBCI serial endpoint.
    Why: Auto-discovery reduces manual setup friction when users do not know the exact port name.
    """
    dev = Path("/dev")
    if not dev.exists():
        return ""
    candidates: List[str] = []
    for pat in ("cu.*", "tty.*"):
        try:
            for p in dev.glob(pat):
                candidates.append(str(p))
        except Exception:
            continue
    if not candidates:
        return ""

    ranked = sorted(candidates)
    keys = ("openbci", "bluetooth", "rfcomm", "ble", "ganglion")
    preferred = [p for p in ranked if any(k in p.lower() for k in keys)]
    if preferred:
        return preferred[0]
    return ""


def _build_brainflow_params(cfg: "LiveCytonConfig") -> BrainFlowInputParams:
    """
    What: Builder `_build_brainflow_params`.
    Does: Converts connection settings into a BrainFlowInputParams instance.
    Why: Centralizing connection parameter construction keeps probe/runtime behavior identical.
    """
    if BrainFlowInputParams is None:
        raise RuntimeError("BrainFlowInputParams is unavailable (BrainFlow import failed).")

    params = BrainFlowInputParams()
    mode = str(getattr(cfg, "connection_mode", "serial")).strip().lower()
    serial = str(getattr(cfg, "serial_port", "") or "").strip()
    mac = str(getattr(cfg, "mac_address", "") or "").strip()

    # In auto mode, prefer explicit serial first, then BLE MAC, then scanned serial device.
    if mode == "auto":
        if serial:
            params.serial_port = serial
            return params
        if mac:
            params.mac_address = mac
            return params
        guessed = _discover_bluetooth_serial_port()
        if guessed:
            params.serial_port = guessed
            return params
        raise RuntimeError(
            "No connection target found for auto mode. Set --serial-port, --mac-address, "
            "or use --connection-mode serial/bluetooth explicitly."
        )

    if mode == "serial":
        if not serial:
            raise RuntimeError("Serial mode requires --serial-port (or CB_CYTON_PORT).")
        params.serial_port = serial
        return params

    if mode == "bluetooth":
        if mac:
            params.mac_address = mac
        if serial:
            # Some systems expose Bluetooth as a virtual serial port.
            params.serial_port = serial
        else:
            guessed = _discover_bluetooth_serial_port()
            if guessed:
                params.serial_port = guessed
        if not getattr(params, "mac_address", "") and not getattr(params, "serial_port", ""):
            raise RuntimeError(
                "Bluetooth mode requires --mac-address, or a Bluetooth serial device must be discoverable."
            )
        return params

    raise RuntimeError(f"Unsupported connection mode: {mode}")


def _parse_electrode_map(electrode_map_csv: str) -> Dict[str, int]:
    """
    What: Parser helper `_parse_electrode_map`.
    Does: Parses `name:channel` pairs (e.g. `Cz:7,Pz:8,A1:6,Fz:5`) into a normalized mapping.
    Why: A parsed map lets the live scorer apply role-aware channel logic consistently.
    """
    out: Dict[str, int] = {}
    raw = str(electrode_map_csv or "").strip()
    if not raw:
        return out
    for chunk in raw.split(","):
        part = str(chunk).strip()
        if not part or ":" not in part:
            continue
        left, right = part.split(":", 1)
        name = str(left).strip().upper()
        val = str(right).strip()
        if name not in {"CZ", "PZ", "A1", "FZ"}:
            continue
        try:
            out[name] = int(val)
        except Exception:
            continue
    return out


def _auto_electrode_map_from_board(board_eeg_channels: Sequence[int]) -> Dict[str, int]:
    """
    What: Auto-map helper `_auto_electrode_map_from_board`.
    Does: Assigns Cyton EEG channel IDs to `Cz/Pz/A1/Fz` roles using board-detected order.
    Why: When no manual map is provided, deterministic role assignment enables immediate startup.
    """
    ch = [int(c) for c in board_eeg_channels]
    out: Dict[str, int] = {}
    if len(ch) >= 1:
        out["CZ"] = ch[0]
    if len(ch) >= 2:
        out["PZ"] = ch[1]
    if len(ch) >= 3:
        out["A1"] = ch[2]
    if len(ch) >= 4:
        out["FZ"] = ch[3]
    return out


def _load_dictionary_words(explicit_path: str = "") -> List[str]:
    """
    What: Loader `_load_dictionary_words`.
    Does: Reads external inputs and returns validated in-memory structures for downstream stages.
    Why: Early validation keeps bad data from propagating into training and decoding.
    """
    words: List[str] = []
    seen = set()

    custom = explicit_path.strip() or os.getenv(WORDLIST_ENV, "").strip()
    paths: List[Path] = [Path(custom)] if custom else []
    paths.extend(
        [
            Path("/usr/share/dict/words"),
            Path("/usr/dict/words"),
            Path(__file__).resolve().parent / "english_words.txt",
        ]
    )

    for pth in paths:
        try:
            if not pth.exists() or not pth.is_file():
                continue
            for line in pth.read_text(encoding="utf-8", errors="ignore").splitlines():
                w = line.strip().upper()
                if not w.isalpha() or len(w) < 2 or len(w) > 24:
                    continue
                if w in seen:
                    continue
                seen.add(w)
                words.append(w)
            if words:
                break
        except Exception:
            continue

    if not words:
        checked = ", ".join(str(p) for p in paths)
        raise RuntimeError(
            "Dictionary load failed: no valid word list found. "
            f"Set {WORDLIST_ENV} or --dictionary-path. Checked: {checked}"
        )

    words.sort(key=lambda s: (len(s), s))
    return words


def _normalize_alpha_token(text: str) -> str:
    """
    What: Normalizer `_normalize_alpha_token`.
    Does: Transforms raw values into a stable representation expected by later steps.
    Why: Stable normalization reduces sensitivity to session-to-session variance.
    """
    raw = str(text).upper().strip()
    if not raw:
        return ""
    token = raw.split()[-1]
    return "".join(ch for ch in token if "A" <= ch <= "Z")


def _levenshtein(a: str, b: str) -> int:
    """
    What: Helper `_levenshtein`.
    Does: Thin alias for `pp.levenshtein_distance` so the live GUI doesn't
          drift from the reference pipeline's edit-distance semantics. Kept
          as a wrapper (rather than an inline call-site swap) so the local
          helper name stays stable for anyone grepping for it.
    Why:  Having two implementations of the same metric is exactly the kind
          of silent drift that a shared decode core should eliminate.
    """
    return int(pp.levenshtein_distance(str(a), str(b)))


def _safe_mean(x: np.ndarray) -> float:
    """
    What: Helper `_safe_mean`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    if x.size == 0:
        return 0.0
    val = float(np.mean(np.asarray(x, dtype=float)))
    if not np.isfinite(val):
        return 0.0
    return val


def _token_to_char(token: str) -> str:
    """
    What: Helper `_token_to_char`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    tok = str(token)
    if tok == "Sp":
        return " "
    if tok == "Prd":
        return "."
    if tok == "Ret":
        return "\n"
    if len(tok) == 1:
        return tok
    return ""


def _extract_sentence_words(typed_text: str) -> List[str]:
    """
    What: Extractor `_extract_sentence_words`.
    Does: Pulls a focused subset of signals or metadata from broader inputs.
    Why: Separating extraction keeps feature/label alignment explicit and testable.
    """
    words: List[str] = []
    cur: List[str] = []
    for ch in str(typed_text):
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            words.append("".join(cur))
            cur = []
    if cur:
        words.append("".join(cur))
    return words


@dataclass(frozen=True)
class LiveCytonConfig:
    """
    What: Configuration container `LiveCytonConfig`.
    Does: Stores tunable parameters for data loading, model fitting, and runtime behavior.
    Why: Central configuration avoids hard-coded values and keeps experiments reproducible.
    """
    serial_port: str
    board_id: int
    use_dataset_model: bool = True
    model_artifact_path: str = ""
    connection_mode: str = "bluetooth"  # serial | bluetooth | auto
    mac_address: str = ""
    eeg_channels_csv: str = ""  # optional comma-separated BrainFlow EEG channel ids
    electrode_map_csv: str = ""  # optional Cz/Pz/A1/Fz map, e.g. "Cz:7,Pz:8,A1:6,Fz:5"
    dictionary_path: str = ""
    warmup_s: float = 2.0
    rounds_per_char: int = 2
    flash_on_ms: int = 115
    inter_flash_ms: int = 0
    response_wait_ms: int = 405
    baseline_ms: int = 120
    p300_start_ms: int = 240
    p300_end_ms: int = 520
    max_chars: int = 0
    calibration_enabled: bool = True
    calibration_targets: int = 10
    calibration_rounds: int = 2
    calibration_focus_ms: int = 900
    calibration_nt_quantile: float = 0.90
    decision_threshold: float = 0.95
    min_groups_per_char: int = 5
    flash_group_size: int = 7
    probability_smoothing: float = 0.85
    selection_mode: str = "symbol_word"  # symbol_only | symbol_word
    word_flash_ratio: float = 0.35
    word_commit_threshold: float = 0.20
    word_commit_margin: float = 0.08
    auto_space_after_word: bool = True
    adaptive_pool: bool = True
    min_pool_size: int = 18
    exploration_symbols: int = 6
    random_seed: int = 42
    space_cooldown_s: float = 0.45
    strict_electrode_map: bool = True
    mains_hz: float = 50.0
    flash_notch_enabled: bool = True
    filter_band_low_hz: float = 1.0
    filter_band_high_hz: float = 30.0

    # ----- A1 (aspirational) hybrid input: EOG blink detection ------------
    # Blink detection runs on a designated frontal channel pair (Fp1/Fp2)
    # alongside the speller decoder. A confirmed blink triggers a backspace
    # ("delete last character") action — a recoverable secondary control
    # that satisfies outline objective A1 (hybrid input integration).
    enable_blink_detector: bool = False
    blink_channel_indices_csv: str = ""  # e.g. "1,2" for Cyton ch 1+2 (Fp1/Fp2)
    blink_threshold_uv: float = 80.0
    blink_debounce_s: float = 0.40
    blink_action: str = "backspace"      # backspace | none (placeholder for future)

    # ----- Raw EEG stream recording (F4 evidence + post-hoc analysis) -----
    # When enabled, BrainFlow saves the full raw board data stream (all EEG
    # channels + markers + accelerometer + timestamp) to a CSV file as the
    # session runs. This file is the canonical evidence record for the
    # §6.10 live pilot section and supports any post-hoc replay or analysis.
    enable_eeg_recording: bool = True
    eeg_recording_dir: str = "pilot_recordings"  # relative to this script's folder


class CytonLiveWorker(QObject):
    """
    What: Background worker `CytonLiveWorker`.
    Does: Runs long compute or device I/O operations away from the GUI thread.
    Why: Threaded workers keep the interface responsive during training and decoding.
    """
    status = pyqtSignal(str)
    typed = pyqtSignal(str)
    sentence = pyqtSignal(str)
    word_predictions = pyqtSignal(object)
    flash = pyqtSignal(object)
    focus = pyqtSignal(object)
    eeg_stream = pyqtSignal(object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()
    # A1 hybrid input: emitted whenever the blink detector confirms a blink.
    # The controller binds this to a backspace-on-typed-text action.
    blink_detected = pyqtSignal()

    def __init__(self, cfg: LiveCytonConfig, char_labels: Sequence[str]) -> None:
        """
        What: Initializer for `CytonLiveWorker`.
        Does: Sets up runtime state, configuration, and signal wiring used by later methods.
        Why: Predictable initialization avoids hidden state bugs during long-running sessions.
        """
        super().__init__()
        self.cfg = cfg
        self.char_labels = [str(c) for c in char_labels]
        self._stop_evt = threading.Event()
        self._rng = np.random.default_rng(int(cfg.random_seed))

        # ----- A1 hybrid input: blink-detection state ---------------------
        # The detector itself is created on first use (after the board is
        # connected and self._fs is known). The polling thread reads ~100ms
        # buffers from BrainFlow at 10 Hz, runs the bandpass + envelope
        # threshold, and emits self.blink_detected on every confirmed blink.
        self._blink_detector: Optional["BlinkDetector"] = None
        self._blink_thread: Optional[threading.Thread] = None
        self._blink_channel_indices: List[int] = []
        self._blink_total = 0  # diagnostic counter

        # ----- Raw EEG recording state ------------------------------------
        # Set by _connect_board() to the absolute path of the streamer CSV
        # if recording is enabled, or None otherwise. Useful for the §6.10
        # debrief output and post-hoc replay analysis.
        self._eeg_recording_path: Optional[str] = None

        self._board = None
        self._fs = 250.0
        self._eeg_channels: List[int] = []
        self._signal_channels: List[int] = []
        self._reference_channel: Optional[int] = None
        self._ground_channel: Optional[int] = None
        self._marker_channel: Optional[int] = None
        self._eeg_channel_ids_desc: str = ""
        self._electrode_role_desc: str = ""
        # Human-readable names for the live *signal* channels (e.g. ["Cz","Pz"]).
        # Populated during _connect_board() and used by the artifact loader to
        # verify the trained model's channel order matches the device layout.
        self._signal_channel_names: List[str] = []

        self._typed_text = ""
        self._sentence_words: List[str] = []
        self._candidate_cache: Dict[str, List[str]] = {}
        self._decoded_chars = 0
        self._calib_bias = 0.0
        self._calib_scale = 1.0
        self._calib_threshold = 0.0
        self._calib_target_mu = 1.0
        self._calib_target_sd = 1.0
        self._calib_nontarget_mu = 0.0
        self._calib_nontarget_sd = 1.0
        self._calibrated = False
        self._marker_token = 10000
        # Diagnostic: count of scored events where the injected marker could not
        # be located in the BrainFlow buffer. High values indicate timing/clock
        # drift or buffer-wrap issues and degrade trial quality (those trials
        # contribute a NaN sentinel and are suppressed by downstream logic).
        self._marker_miss_count = 0
        self._marker_total_count = 0

        # ----- Live adaptation: Platt refit + rolling drift state ---------
        # Platt scaling learned on calibration scores (added on top of the
        # existing affine (bias, scale) in score-space). When unfit, identity.
        self._live_platt_a = 1.0
        self._live_platt_b = 0.0
        self._live_platt_fit = False
        # Rolling score history used for continuous Platt refit during typing.
        self._rolling_scores: List[float] = []
        self._rolling_labels: List[int] = []  # 1 = matched dictionary, 0 = forced guess
        self._rolling_max_len = 200
        self._chars_since_platt_refit = 0
        # Last N committed-top posteriors; used for a soft calibration warn.
        self._recent_top_probs: List[float] = []
        # Per-position top-k char probabilities for the word currently being
        # typed, indexed by the integer position within the word. Used when
        # the char-LLM boundary hook is enabled.
        self._word_char_topk: List[List[Tuple[str, float]]] = []
        # Per-channel rolling mean/var for drift monitoring (online). These
        # are updated from the pre-stim baseline window of every epoch that
        # the live pipeline extracts (Welford's algorithm), so they converge
        # on the resting-state variance without adding a separate buffer
        # loop. `_drift_baseline_var` snapshots the variance at the end of
        # calibration and is the reference the impedance flag checks against.
        self._drift_mean: Optional[np.ndarray] = None
        self._drift_var: Optional[np.ndarray] = None
        self._drift_n: int = 0
        self._drift_baseline_var: Optional[np.ndarray] = None
        self._drift_baseline_n: int = 0
        # Multiplier of baseline variance that triggers an impedance WARN.
        # Default 4x gives a reasonable margin without spamming warnings.
        self._drift_warn_ratio: float = float(os.getenv("CB_DRIFT_WARN_RATIO", "4.0"))
        self._drift_last_warn_ts: float = 0.0
        # Target-sequence we're typing at session start (optional, for
        # rolling-Platt supervision when typing is driven by a prescribed word).
        self._target_sequence: str = ""

        self._words = _load_dictionary_words(cfg.dictionary_path)
        self._word_set = set(self._words)
        self._dict_by_first: Dict[str, List[str]] = {}
        for w in self._words:
            if w:
                self._dict_by_first.setdefault(w[0], []).append(w)

        # Optional dataset-trained artifact used for live trial-level scoring.
        self._dataset_model_enabled = bool(cfg.use_dataset_model)
        self._dataset_model_loaded = False
        self._dataset_model_path = str(cfg.model_artifact_path or "")
        self._dataset_builder: Optional[object] = None
        self._dataset_estimator: Optional[object] = None
        self._dataset_score_cal: Optional[object] = None
        self._dataset_experts: List[Dict[str, object]] = []
        self._dataset_active_expert_label: str = "global"
        self._dataset_active_expert_name: str = "global"
        self._dataset_feat_windows = np.asarray([[0.20, 0.30], [0.30, 0.40], [0.40, 0.50]], dtype=float)
        self._dataset_epoch_tmin_s = -0.20
        self._dataset_epoch_tmax_s = 0.50
        self._dataset_expected_channels = 2

        self._label_to_index: Dict[str, int] = {}
        for i, tok in enumerate(self.char_labels):
            if tok and tok not in self._label_to_index:
                self._label_to_index[tok] = int(i)

        self._flash_indices = self._build_flash_indices()
        self._output_indices = self._build_output_indices()
        self._active_indices = list(self._output_indices)

    def stop(self) -> None:
        """
        What: Stop hook.
        Does: Requests graceful shutdown of timers, threads, and hardware streams.
        Why: Clean shutdown prevents resource leaks and stale device sessions.
        """
        self._stop_evt.set()

    # ------------------------------------------------------------------
    # A1 hybrid input — EOG blink detector lifecycle
    # ------------------------------------------------------------------
    def _start_blink_detector(self) -> None:
        """Initialise the EOG blink detector and launch its polling thread.

        What: Lifecycle hook for the A1 hybrid-input blink detector.
        Does: Parses the configured frontal channel indices, instantiates a
              `BlinkDetector` with user-tuned threshold/debounce, and spawns
              a daemon thread that polls BrainFlow's rolling buffer every
              100 ms. Confirmed blinks are signalled via `self.blink_detected`.
        Why:  Outline objective A1 requires hybrid input as a secondary
              control layer. Running the detector on a separate poll loop
              keeps it decoupled from the trial-driven speller decoder so
              that latency is bounded by the chunk size, not the flash cycle.
        """
        if not bool(getattr(self.cfg, "enable_blink_detector", False)):
            return
        if not _BLINK_DETECTOR_AVAILABLE or BlinkDetector is None:
            self.status.emit("WARN: blink detector requested but cb_eog_blink unavailable")
            return
        # Parse channel CSV (e.g. "1,2") into integer Cyton channel indices.
        raw = str(getattr(self.cfg, "blink_channel_indices_csv", "") or "").strip()
        idx_list: List[int] = []
        if raw:
            for tok in raw.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                try:
                    idx_list.append(int(tok))
                except Exception:
                    continue
        if not idx_list:
            self.status.emit("WARN: enable_blink_detector=True but no blink channels configured")
            return
        self._blink_channel_indices = idx_list
        try:
            cfg = BlinkDetectorConfig(
                fs=float(self._fs),
                threshold_uv=float(getattr(self.cfg, "blink_threshold_uv", 80.0)),
                debounce_s=float(getattr(self.cfg, "blink_debounce_s", 0.40)),
            )
            self._blink_detector = BlinkDetector(cfg)
        except Exception as e:
            self.status.emit(f"WARN: blink detector init failed: {e}")
            self._blink_detector = None
            return
        # Daemon poll thread.
        self._blink_thread = threading.Thread(
            target=self._blink_poll_loop,
            name="cb_blink_poll",
            daemon=True,
        )
        self._blink_thread.start()
        self.status.emit(
            f"Blink detector active on channels {idx_list} "
            f"(thr={cfg.threshold_uv:.1f}uV, debounce={cfg.debounce_s:.2f}s)"
        )

    def _blink_poll_loop(self) -> None:
        """Background polling loop for blink detection.

        What: Runs in a daemon thread for the lifetime of the live session.
        Does: Every ~100 ms, reads the most recent N samples from BrainFlow
              on the configured frontal channels, feeds them to the detector,
              and emits `self.blink_detected` on each confirmed blink.
        Why:  Decoupling from the speller's trial loop keeps blink latency
              ~100 ms regardless of selection cadence.
        """
        det = self._blink_detector
        if det is None or not self._blink_channel_indices:
            return
        chunk_s = 0.10
        chunk_n = max(8, int(round(self._fs * chunk_s)))
        while not self._stop_evt.is_set():
            try:
                if self._board is None:
                    self._stop_evt.wait(chunk_s)
                    continue
                data = np.asarray(
                    self._board.get_current_board_data(chunk_n), dtype=float
                )
                if data is None or data.ndim != 2 or data.shape[1] < 4:
                    self._stop_evt.wait(chunk_s)
                    continue
                # Slice the configured EOG channel rows.
                rows = []
                for ch in self._blink_channel_indices:
                    if 0 <= int(ch) < data.shape[0]:
                        rows.append(data[int(ch), :])
                if not rows:
                    self._stop_evt.wait(chunk_s)
                    continue
                eog_chunk = np.asarray(rows, dtype=float)
                fired = det.update(eog_chunk)
                if fired:
                    self._blink_total += 1
                    self.blink_detected.emit()
            except Exception:
                # Defensive: never let a transient BrainFlow / numpy error
                # kill the poll loop. Log once per N misses if needed.
                pass
            self._stop_evt.wait(chunk_s)

    def _build_flash_indices(self) -> List[int]:
        """
        What: Builder `_build_flash_indices`.
        Does: Constructs derived structures used by decoding, flashing, or UI playback.
        Why: Centralized construction keeps repeated logic consistent across folds and runs.
        """
        # Use the full checkerboard symbol set so one cycle can cover all 72 dataset channels.
        out = [i for i, tok in enumerate(self.char_labels) if str(tok).strip() != ""]
        if not out:
            out = list(range(len(self.char_labels)))
        return out

    def _build_output_indices(self) -> List[int]:
        """
        What: Builder `_build_output_indices`.
        Does: Selects user-facing symbols allowed as final decoded character outputs.
        Why: Hidden control-key symbols can still flash for evidence but should not clutter produced text.
        """
        out = [i for i in self._flash_indices if is_user_facing_symbol(self.char_labels[i])]
        if not out:
            out = list(self._flash_indices)
        return out

    def _prefix_candidates(self, typed_text: str, k: int = 9) -> List[str]:
        """
        What: Helper `_prefix_candidates`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        p = _normalize_alpha_token(typed_text)
        cache_key = f"{p}|{k}"
        if cache_key in self._candidate_cache:
            return list(self._candidate_cache[cache_key])

        if not p:
            # Empty prefix means "cold start": show the shortest dictionary words first.
            out0 = self._words[:k]
            self._candidate_cache[cache_key] = list(out0)
            return out0

        out: List[str] = []
        seen = set()

        for w in self._words:
            if w.startswith(p) and w not in seen:
                seen.add(w)
                out.append(w)
                if len(out) >= k:
                    self._candidate_cache[cache_key] = list(out)
                    return out

        if len(out) < k:
            src = self._dict_by_first.get(p[0], [])
            max_dist = 1 if len(p) <= 3 else 2
            scored: List[Tuple[float, str]] = []
            for w in src:
                if w in seen:
                    continue
                d = _levenshtein(p, w[: len(p)])
                if d > max_dist:
                    continue
                # Prefer lower edit distance, then small length delta to keep completions plausible.
                scored.append((float(d) + 0.02 * abs(len(w) - len(p)), w))
            scored.sort(key=lambda it: (it[0], len(it[1]), it[1]))
            for _, w in scored:
                if w in seen:
                    continue
                out.append(w)
                seen.add(w)
                if len(out) >= k:
                    break

        self._candidate_cache[cache_key] = list(out[:k])
        return out[:k]

    def _build_flash_pool(self) -> List[int]:
        """
        What: Builder `_build_flash_pool`.
        Does: Constructs derived structures used by decoding, flashing, or UI playback.
        Why: Centralized construction keeps repeated logic consistent across folds and runs.
        """
        if not self.cfg.adaptive_pool:
            return list(self._flash_indices)

        prefix = _normalize_alpha_token(self._typed_text)
        if not prefix:
            return list(self._flash_indices)

        words = self._prefix_candidates(prefix, k=24)
        pos = len(prefix)
        # Build a next-letter shortlist from dictionary continuations of the current prefix.
        likely_next = {w[pos] for w in words if len(w) > pos and w[pos].isalpha()}

        pool: List[int] = []
        for ch in sorted(likely_next):
            idx = self._label_to_index.get(ch)
            if idx is not None:
                pool.append(int(idx))

        for tok in ("Sp", "Bs", "Ret", "Prd"):
            idx = self._label_to_index.get(tok)
            if idx is not None and idx not in pool:
                pool.append(int(idx))

        # Preserve the full symbol pool (72) and only prioritize likely indices at the front.
        tail = [i for i in self._flash_indices if i not in pool]
        self._rng.shuffle(tail)
        pool.extend(int(i) for i in tail)

        if not pool:
            pool = list(self._flash_indices)
        return pool

    def _likely_next_letter_indices(self) -> List[int]:
        """
        What: Helper `_likely_next_letter_indices`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        prefix = _normalize_alpha_token(self._typed_text)
        if not prefix:
            return []
        words = self._prefix_candidates(prefix, k=24)
        pos = len(prefix)
        chars = {w[pos] for w in words if len(w) > pos and w[pos].isalpha()}
        out: List[int] = []
        for ch in sorted(chars):
            idx = self._label_to_index.get(ch)
            if idx is not None:
                out.append(int(idx))
        return out

    def _flash_frequency_hz(self) -> float:
        """
        What: Helper `_flash_frequency_hz`.
        Does: Estimates GUI flash cadence in Hz for optional flash-frequency notch filtering.
        Why: Removing cadence-locked components reduces periodic stimulation interference in ERP decoding.
        """
        on_s = max(0.001, float(self.cfg.flash_on_ms) / 1000.0)
        off_s = max(0.0, float(self.cfg.inter_flash_ms) / 1000.0)
        return float(1.0 / max(on_s + off_s, 1e-3))

    @staticmethod
    def _gaussian_pdf(x: float, mu: float, sigma: float) -> float:
        """
        What: Helper `_gaussian_pdf`.
        Does: Returns Gaussian density value with numerical safeguards.
        Why: Trial-target posterior updates use target/non-target score likelihoods.
        """
        s = max(1e-6, float(sigma))
        z = (float(x) - float(mu)) / s
        return float(math.exp(-0.5 * z * z) / (s * math.sqrt(2.0 * math.pi)))

    def _apply_filter_cascade_1d(self, sig: np.ndarray) -> np.ndarray:
        """
        What: Causal filter cascade (notch -> harmonic notch -> flash notch -> bandpass).
        Does: Applies each stage with `sosfilt` and zi primed from the first sample.
        Why: A *causal* chain is required for live P300 decoding. Previous versions
             used `filtfilt` (forward+backward), which introduced edge transients at
             the buffer tail — precisely where the P300 response lives — and caused
             systematic train/live distribution mismatch. The baseline window before
             t=0 acts as filter warmup so the post-stimulus region is at steady state.
        """
        x = np.asarray(sig, dtype=float).reshape(-1)
        if x.size < 24:
            return x.copy()

        fs = float(self._fs)
        ny = 0.5 * fs

        def _notch_sos(center_hz: float, q: float = 35.0):
            c = float(center_hz)
            if c <= 0.0 or c >= ny - 0.5:
                return None
            try:
                b, a = iirnotch(w0=c, Q=float(q), fs=fs)
                return tf2sos(b, a)
            except Exception:
                return None

        sos_stack = []
        for c, q in (
            (float(self.cfg.mains_hz), 40.0),
            (float(self.cfg.mains_hz) * 2.0, 40.0),
        ):
            s = _notch_sos(c, q)
            if s is not None:
                sos_stack.append(s)
        if bool(self.cfg.flash_notch_enabled):
            s = _notch_sos(self._flash_frequency_hz(), q=30.0)
            if s is not None:
                sos_stack.append(s)

        lo = max(0.1, float(self.cfg.filter_band_low_hz))
        hi = min(float(self.cfg.filter_band_high_hz), ny - 0.5)
        if lo < hi:
            try:
                b_bp, a_bp = butter(3, [lo, hi], btype="bandpass", fs=fs)
                sos_stack.append(tf2sos(b_bp, a_bp))
            except Exception:
                pass

        out = np.asarray(x, dtype=float)
        if not sos_stack:
            return out

        try:
            for sos in sos_stack:
                # Prime zi from the current first sample so the filter starts at
                # steady state instead of from zero — minimizes startup transient.
                zi = sosfilt_zi(sos) * float(out[0])
                out, _ = sosfilt(sos, out, zi=zi)
            return np.asarray(out, dtype=float)
        except Exception:
            # Defensive fallback: if a filter stage fails, return the unfiltered
            # chunk rather than raising inside the acquisition loop.
            return np.asarray(x, dtype=float)

    def _connect_board(self) -> None:
        """
        What: Helper `_connect_board`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        if BoardShim is None or BrainFlowInputParams is None:
            raise RuntimeError(
                "BrainFlow is not installed. Install with: pip install brainflow\n"
                f"Import error: {_BRAINFLOW_IMPORT_ERROR}"
            )

        params = _build_brainflow_params(self.cfg)

        board = BoardShim(self.cfg.board_id, params)
        board.prepare_session()

        # Raw EEG recording for F4 evidence + post-hoc analysis. Wired BEFORE
        # start_stream() so the streamer captures the entire session including
        # the warm-up and calibration blocks. Disabled by setting
        # LiveCytonConfig.enable_eeg_recording=False.
        if bool(getattr(self.cfg, "enable_eeg_recording", False)):
            try:
                rec_dir_raw = str(getattr(self.cfg, "eeg_recording_dir", "") or "pilot_recordings")
                rec_dir = Path(rec_dir_raw)
                if not rec_dir.is_absolute():
                    rec_dir = Path(__file__).resolve().parent / rec_dir
                rec_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
                rec_path = rec_dir / f"pilot_session_{stamp}.csv"
                board.add_streamer(f"file://{rec_path}:w")
                self._eeg_recording_path = str(rec_path)
                self.status.emit(f"Recording raw EEG stream → {rec_path.name}")
            except Exception as e:  # pragma: no cover — defensive
                self.status.emit(f"WARN: EEG recording disabled (add_streamer failed: {e})")
                self._eeg_recording_path = None
        else:
            self._eeg_recording_path = None

        board.start_stream()

        self._board = board
        self._fs = float(BoardShim.get_sampling_rate(self.cfg.board_id))
        board_eeg_channels = list(BoardShim.get_eeg_channels(self.cfg.board_id))
        # Highest-priority override: explicit numeric EEG channel list.
        override_raw = str(getattr(self.cfg, "eeg_channels_csv", "") or "").strip()
        if override_raw:
            parsed: List[int] = []
            for tok in override_raw.split(","):
                t = str(tok).strip()
                if not t:
                    continue
                try:
                    parsed.append(int(t))
                except Exception:
                    continue
            parsed = [int(c) for c in parsed if int(c) in board_eeg_channels]
            if not parsed:
                raise RuntimeError(
                    f"EEG channel override '{override_raw}' did not match device channels {board_eeg_channels}"
                )
            self._eeg_channels = parsed
            self._signal_channels = list(parsed)
            self._reference_channel = None
            self._ground_channel = None
            self._electrode_role_desc = "roles=manual-eeg-list"
            # Without a role map we can't recover electrode names. Leaving this
            # empty causes the artifact loader to skip the name check (only
            # version + sampling rate will be validated).
            self._signal_channel_names = []
        else:
            role_map = _parse_electrode_map(str(getattr(self.cfg, "electrode_map_csv", "") or ""))
            strict_map = bool(getattr(self.cfg, "strict_electrode_map", True))
            if strict_map and not role_map:
                raise RuntimeError(
                    "Strict electrode mapping enabled but --electrode-map is missing. "
                    "Provide e.g. --electrode-map 'Cz:7,Pz:8,A1:6,Fz:5'."
                )
            if (not role_map) and (not strict_map):
                role_map = _auto_electrode_map_from_board(board_eeg_channels)
            role_map = {k: int(v) for k, v in role_map.items() if int(v) in board_eeg_channels}

            if strict_map:
                missing = [k for k in ("CZ", "PZ") if k not in role_map]
                if missing:
                    raise RuntimeError(
                        f"Electrode map missing required roles: {missing}. "
                        f"Detected EEG channels: {board_eeg_channels}"
                    )

            sig: List[int] = []
            sig_names: List[str] = []
            for name in ("CZ", "PZ"):
                c = role_map.get(name)
                if c is not None and c not in sig:
                    sig.append(int(c))
                    # Emit the canonical human name ("Cz","Pz") used at training.
                    sig_names.append(name.title())
            if not sig and not strict_map:
                sig = [int(c) for c in board_eeg_channels[:2]]
                sig_names = []  # names unknown in fallback auto-map
            if not sig:
                raise RuntimeError("No signal channels mapped for Cz/Pz; cannot continue.")

            ref = role_map.get("A1")
            gnd = role_map.get("FZ")
            if ref in sig:
                ref = None
            if gnd in sig:
                gnd = None

            # Pull only required channels from the board stream for scoring.
            keep = list(sig)
            if ref is not None and ref not in keep:
                keep.append(int(ref))
            self._eeg_channels = keep
            self._signal_channels = list(sig)
            self._signal_channel_names = list(sig_names)
            self._reference_channel = int(ref) if ref is not None else None
            self._ground_channel = int(gnd) if gnd is not None else None
            self._electrode_role_desc = (
                f"Cz={role_map.get('CZ', '?')} "
                f"Pz={role_map.get('PZ', '?')} "
                f"A1(ref)={role_map.get('A1', '?')} "
                f"Fz(gnd)={role_map.get('FZ', '?')}"
            )

        self._eeg_channel_ids_desc = ",".join(str(int(c)) for c in self._eeg_channels)
        try:
            self._marker_channel = int(BoardShim.get_marker_channel(self.cfg.board_id))
        except Exception:
            self._marker_channel = None
        if not self._eeg_channels:
            raise RuntimeError("No EEG channels reported by BoardShim for this board.")

    def _disconnect_board(self) -> None:
        """
        What: Helper `_disconnect_board`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        if self._board is None:
            return
        try:
            self._board.stop_stream()
        except Exception:
            pass
        try:
            self._board.release_session()
        except Exception:
            pass
        self._board = None

    def _resolve_model_artifact_path(self) -> Path:
        """
        What: Helper `_resolve_model_artifact_path`.
        Does: Resolves the dataset-model artifact path from config or the local default.
        Why: A single resolver keeps train/run commands aligned on one artifact location.
        """
        raw = str(self._dataset_model_path or "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
        return (Path(__file__).resolve().parent / "cb_live_base_model.pkl").resolve()

    def _load_dataset_model_artifact(self) -> None:
        """
        What: Loader `_load_dataset_model_artifact`.
        Does: Loads a pretrained dataset artifact (builder + estimator + score calibration) for live scoring.
        Why: Without explicit loading, live decoding cannot actually benefit from offline training.
        """
        self._dataset_model_loaded = False
        self._dataset_builder = None
        self._dataset_estimator = None
        self._dataset_score_cal = None
        self._dataset_experts = []
        self._dataset_active_expert_label = "global"
        self._dataset_active_expert_name = "global"

        if not bool(self._dataset_model_enabled):
            self.status.emit("Dataset model disabled; using amplitude scoring.")
            return

        artifact_path = self._resolve_model_artifact_path()
        if not artifact_path.exists():
            self.status.emit(
                f"Dataset model not found at {artifact_path}; using amplitude scoring."
            )
            return

        try:
            with artifact_path.open("rb") as f:
                art = pickle.load(f)
            if not isinstance(art, dict):
                raise RuntimeError("Invalid artifact payload (expected dict).")

            # --- Artifact schema / runtime-compat validation -------------------
            # These checks surface silent offline->live mismatches that would
            # otherwise corrupt scoring (wrong fs, wrong channel order, old
            # artifact format). Failing loudly here is far safer than silently
            # using a mis-trained model during a live subject session.
            CURRENT_SUPPORTED_ARTIFACT_VERSIONS = {2}
            try:
                art_version = int(art.get("artifact_version", -1))
            except Exception:
                art_version = -1
            if art_version not in CURRENT_SUPPORTED_ARTIFACT_VERSIONS:
                raise RuntimeError(
                    f"Unsupported model artifact_version={art_version}; "
                    f"supported={sorted(CURRENT_SUPPORTED_ARTIFACT_VERSIONS)}. "
                    f"Please retrain with the current trainer."
                )

            try:
                art_fs = float(art.get("sampling_rate_hint_hz", -1.0))
            except Exception:
                art_fs = -1.0
            if art_fs > 0 and abs(art_fs - float(self._fs)) > 1.0:
                raise RuntimeError(
                    f"Model was trained at fs={art_fs:g} Hz but live device fs={self._fs:g} Hz. "
                    f"Retrain at {self._fs:g} Hz or resample the live signal before "
                    f"transform; silent mismatch would invalidate feature windows."
                )

            art_ch_names = art.get("eeg_channel_names", None)
            live_ch_names = list(getattr(self, "_signal_channel_names", []) or [])
            if (
                isinstance(art_ch_names, (list, tuple))
                and art_ch_names
                and live_ch_names
            ):
                norm_art = [str(x).strip().upper() for x in art_ch_names]
                norm_live = [str(x).strip().upper() for x in live_ch_names]
                if norm_art != norm_live:
                    # This is a hard stop: xDAWN spatial filters are channel-
                    # order dependent and a mismatch yields silently-wrong
                    # projections. Warn clearly and refuse to load.
                    raise RuntimeError(
                        "Channel order mismatch between trained model and live "
                        f"device.\n  trained: {list(art_ch_names)}\n  live:    "
                        f"{live_ch_names}\nReorder/rename live channels or retrain."
                    )
            # -------------------------------------------------------------------

            builder = art.get("builder", None)
            estimator = art.get("estimator", None)
            score_cal = art.get("score_calibration", None)
            if builder is None or estimator is None or score_cal is None:
                raise RuntimeError("Artifact is missing builder/estimator/score_calibration.")

            feat_w = np.asarray(art.get("feature_windows_s", self._dataset_feat_windows.tolist()), dtype=float)
            if feat_w.ndim != 2 or feat_w.shape[1] != 2:
                raise RuntimeError("Artifact feature_windows_s has invalid shape.")

            tmin = float(art.get("epoch_tmin_s", -0.20))
            tmax = float(art.get("epoch_tmax_s", 0.50))
            if not np.isfinite(tmin) or not np.isfinite(tmax) or not (tmax > tmin):
                raise RuntimeError("Artifact epoch bounds are invalid.")

            train_ch = art.get("eeg_channel_names", [])
            try:
                exp_ch = int(len(list(train_ch))) if train_ch is not None else 0
            except Exception:
                exp_ch = 0
            if exp_ch <= 0:
                exp_ch = 2
            global_model_name = str(dict(art.get("model_spec", {})).get("name", "global"))
            global_decode_name = str(art.get("decode_name", ""))

            def add_expert_from_bundle(
                out: List[Dict[str, object]],
                bundle: Dict[str, object],
                default_label: str,
            ) -> None:
                if not isinstance(bundle, dict):
                    return
                b = bundle.get("builder", None)
                e = bundle.get("estimator", None)
                c = bundle.get("score_calibration", None)
                if b is None or e is None or c is None:
                    return
                model_name = str(dict(bundle.get("model_spec", {})).get("name", global_model_name))
                dec_name = str(bundle.get("decode_name", global_decode_name))
                label = str(bundle.get("label", default_label))
                local_fw = np.asarray(bundle.get("feat_windows", feat_w), dtype=float)
                if local_fw.ndim != 2 or local_fw.shape[1] != 2:
                    local_fw = feat_w
                local_tmin = float(bundle.get("epoch_tmin_s", tmin))
                local_tmax = float(bundle.get("epoch_tmax_s", tmax))
                if not np.isfinite(local_tmin) or not np.isfinite(local_tmax) or (local_tmax <= local_tmin):
                    local_tmin = tmin
                    local_tmax = tmax
                local_exp_ch = int(bundle.get("expected_channels", exp_ch))
                out.append(
                    {
                        "label": label,
                        "model_name": model_name,
                        "decode_name": dec_name,
                        "builder": b,
                        "estimator": e,
                        "score_calibration": c,
                        "feat_windows": local_fw,
                        "epoch_tmin_s": float(local_tmin),
                        "epoch_tmax_s": float(local_tmax),
                        "expected_channels": max(1, int(local_exp_ch)),
                    }
                )

            experts: List[Dict[str, object]] = []

            # New artifact format: explicit global expert bank.
            ge_raw = art.get("global_experts", [])
            if isinstance(ge_raw, list) and ge_raw:
                for i, bundle in enumerate(ge_raw, start=1):
                    add_expert_from_bundle(experts, bundle, "global" if i == 1 else f"global#{i}")
            if not experts:
                # Backward-compatible fallback: one global model at top level.
                add_expert_from_bundle(
                    experts,
                    {
                        "label": "global",
                        "model_spec": dict(art.get("model_spec", {})),
                        "decode_name": global_decode_name,
                        "builder": builder,
                        "estimator": estimator,
                        "score_calibration": score_cal,
                        "feat_windows": feat_w,
                        "epoch_tmin_s": tmin,
                        "epoch_tmax_s": tmax,
                        "expected_channels": exp_ch,
                    },
                    "global",
                )

            # New artifact format: per-subject expert lists.
            se_raw = art.get("subject_expert_bank", {})
            if isinstance(se_raw, dict) and se_raw:
                for subj_key in sorted(se_raw.keys()):
                    items = se_raw.get(subj_key, [])
                    if not isinstance(items, list):
                        continue
                    for i, bundle in enumerate(items, start=1):
                        add_expert_from_bundle(
                            experts,
                            bundle,
                            f"subject:{str(subj_key)}" if i == 1 else f"subject:{str(subj_key)}#{i}",
                        )
            else:
                # Backward-compatible fallback: one model per subject.
                subj_bank = art.get("subject_models", {})
                if isinstance(subj_bank, dict):
                    for subj_key in sorted(subj_bank.keys()):
                        add_expert_from_bundle(experts, subj_bank.get(subj_key, {}), f"subject:{str(subj_key)}")

            self._dataset_experts = experts
            self._activate_dataset_expert(experts[0], announce=False)
            self._dataset_model_loaded = True
            self.status.emit(
                "Dataset model loaded: "
                f"{artifact_path.name} (experts={len(self._dataset_experts)}, "
                f"active={self._dataset_active_expert_label}, "
                f"exp_ch={self._dataset_expected_channels}, "
                f"epoch=[{self._dataset_epoch_tmin_s:.3f},{self._dataset_epoch_tmax_s:.3f}]s)"
            )
        except Exception as exc:
            self._dataset_model_loaded = False
            self._dataset_builder = None
            self._dataset_estimator = None
            self._dataset_score_cal = None
            self._dataset_experts = []
            self._dataset_active_expert_label = "global"
            self._dataset_active_expert_name = "global"
            self.status.emit(f"Dataset model load failed ({exc}); using amplitude scoring.")

    def _activate_dataset_expert(self, expert: Dict[str, object], announce: bool = True) -> None:
        """
        What: Selector `_activate_dataset_expert`.
        Does: Switches active dataset-model components to one expert entry from the artifact bank.
        Why: Fast runtime selection enables personalization without retraining inside the live loop.
        """
        self._dataset_builder = expert.get("builder", None)
        self._dataset_estimator = expert.get("estimator", None)
        self._dataset_score_cal = expert.get("score_calibration", None)
        feat_w = np.asarray(expert.get("feat_windows", self._dataset_feat_windows), dtype=float)
        if feat_w.ndim == 2 and feat_w.shape[1] == 2:
            self._dataset_feat_windows = feat_w
        self._dataset_epoch_tmin_s = float(expert.get("epoch_tmin_s", self._dataset_epoch_tmin_s))
        self._dataset_epoch_tmax_s = float(expert.get("epoch_tmax_s", self._dataset_epoch_tmax_s))
        self._dataset_expected_channels = max(1, int(expert.get("expected_channels", self._dataset_expected_channels)))
        self._dataset_active_expert_label = str(expert.get("label", "global"))
        self._dataset_active_expert_name = str(expert.get("model_name", "global"))
        if announce:
            self.status.emit(
                "Active dataset expert: "
                f"{self._dataset_active_expert_label} ({self._dataset_active_expert_name})"
            )

    def _interruptible_sleep(self, duration_s: float) -> bool:
        """
        What: Cancellable sleep helper.
        Does: Blocks for ``duration_s`` seconds but returns immediately if the
              worker stop flag is set.
        Why: ``time.sleep`` blocks un-interruptibly, which makes "Stop" slow
             and can leak long paradigms beyond the user's intent. Using the
             threading.Event wait keeps the worker promptly cancellable.
        Returns:
            True if the wait completed normally; False if interrupted by stop.
        """
        d = max(0.0, float(duration_s))
        if d <= 0.0:
            return not self._stop_evt.is_set()
        # Event.wait returns True if the event was set, else False on timeout.
        # We return the *inverse* of that so True = "sleep finished normally".
        return not self._stop_evt.wait(d)

    def _sleep_until(self, deadline_monotonic_s: float) -> bool:
        """
        What: Monotonic-clock deadline sleeper.
        Does: Waits until ``time.monotonic() >= deadline_monotonic_s``, honouring
              the worker stop flag.
        Why: Wall-clock drift or scheduler jitter can accumulate over a long
             speller session; basing stimulus timing on a monotonic deadline
             relative to the event start keeps SOA closer to the nominal value
             than repeated ``time.sleep(short_interval)`` calls.
        Returns:
            True if the deadline was reached; False if interrupted by stop.
        """
        now = time.monotonic()
        remaining = float(deadline_monotonic_s) - now
        if remaining <= 0.0:
            return not self._stop_evt.is_set()
        return self._interruptible_sleep(remaining)

    def _pull_board_buffer_for_marker(
        self,
        marker: float,
        max_retries: int = 3,
        retry_wait_s: float = 0.04,
    ) -> Optional[Tuple[np.ndarray, int]]:
        """
        What: Marker-synchronised buffer fetch.
        Does: Pulls the rolling BrainFlow buffer and locates the last occurrence
              of ``marker``, retrying briefly if the marker has not yet appeared
              (BrainFlow ingest is asynchronous relative to ``insert_marker``).
        Why: The previous code did a single pull and silently returned 0.0 on
             miss, producing fake "neutral" evidence. Retrying + a NaN sentinel
             lets us distinguish real P300 nulls from lost marker trials, and
             the miss counter surfaces systemic timing problems.
        Returns:
            ``(board_data, marker_sample_idx)`` on success, ``None`` on miss.
        """
        if self._board is None or self._marker_channel is None:
            return None

        span_s = max(
            2.0,
            (self.cfg.p300_end_ms + self.cfg.response_wait_ms + 300) / 1000.0,
            float(abs(self._dataset_epoch_tmin_s)) + float(self._dataset_epoch_tmax_s) + 0.4,
        )
        n_samp = max(int(self._fs * span_s), 64)

        retries = max(1, int(max_retries))
        wait_s = max(0.0, float(retry_wait_s))
        last_data: Optional[np.ndarray] = None
        for attempt in range(retries):
            try:
                data = np.asarray(self._board.get_current_board_data(n_samp), dtype=float)
            except Exception:
                data = None  # type: ignore[assignment]
            if data is not None and data.ndim == 2 and data.shape[1] >= 16:
                last_data = data
                markers = data[self._marker_channel, :]
                hit = np.where(np.isclose(markers, marker, atol=0.05))[0]
                if hit.size > 0:
                    return (data, int(hit[-1]))
            # Give BrainFlow a moment to ingest late samples, but stay responsive
            # to stop requests.
            if self._stop_evt.is_set():
                break
            if wait_s > 0 and attempt < retries - 1:
                self._stop_evt.wait(wait_s)
        # Update miss diagnostics.
        try:
            self._marker_miss_count += 1
            if self._marker_total_count > 0 and (self._marker_miss_count % 10 == 1):
                miss_rate = float(self._marker_miss_count) / float(max(1, self._marker_total_count))
                self.status.emit(
                    f"WARN: marker sync miss #{self._marker_miss_count} "
                    f"({miss_rate * 100.0:.1f}% of {self._marker_total_count} events)"
                )
        except Exception:
            pass
        return None

    def _amplitude_score_from_buffer(self, data: np.ndarray, marker_idx: int) -> float:
        """
        What: Scoring helper `_amplitude_score_from_buffer`.
        Does: Computes baseline-corrected mean-amplitude score from Cz/Pz(+ref) in the current buffer.
        Why: This is the robust fallback path when a pretrained artifact is absent or incompatible.
        """
        b0 = int(marker_idx - (self.cfg.baseline_ms / 1000.0) * self._fs)
        b1 = int(marker_idx)
        r0 = int(marker_idx + (self.cfg.p300_start_ms / 1000.0) * self._fs)
        r1 = int(marker_idx + (self.cfg.p300_end_ms / 1000.0) * self._fs)

        if self._signal_channels:
            sig = np.mean(data[self._signal_channels, :], axis=0)
        else:
            sig = np.mean(data[self._eeg_channels, :], axis=0)
        if self._reference_channel is not None:
            eeg = sig - data[int(self._reference_channel), :]
        else:
            eeg = sig

        if b0 < 0 or r1 > eeg.size or b1 <= b0 or r1 <= r0:
            return 0.0

        eeg_f = self._apply_filter_cascade_1d(np.asarray(eeg, dtype=float))
        baseline = _safe_mean(eeg_f[b0:b1])
        response = _safe_mean(eeg_f[r0:r1])
        s0 = max(0, b0)
        s1 = min(eeg_f.size, r1)
        if s1 > s0:
            seg = np.asarray(eeg_f[s0:s1], dtype=float) - float(baseline)
            self.eeg_stream.emit(seg.tolist())
        return float(response - baseline)

    def _dataset_model_score_from_buffer(self, data: np.ndarray, marker_idx: int) -> Optional[float]:
        """
        What: Scoring helper `_dataset_model_score_from_buffer`.
        Does: Builds a one-trial SessionData epoch and scores it with the pretrained builder+estimator.
        Why: This is the core path that makes offline full-model training directly affect live decoding.
        """
        if not self._dataset_model_loaded:
            return None
        return self._score_with_model_components_from_buffer(
            data=data,
            marker_idx=marker_idx,
            builder=self._dataset_builder,
            estimator=self._dataset_estimator,
            score_cal=self._dataset_score_cal,
            feat_windows=self._dataset_feat_windows,
            epoch_tmin_s=self._dataset_epoch_tmin_s,
            epoch_tmax_s=self._dataset_epoch_tmax_s,
            expected_channels=self._dataset_expected_channels,
            emit_stream=True,
        )

    def _score_with_model_components_from_buffer(
        self,
        *,
        data: np.ndarray,
        marker_idx: int,
        builder: Optional[object],
        estimator: Optional[object],
        score_cal: Optional[object],
        feat_windows: np.ndarray,
        epoch_tmin_s: float,
        epoch_tmax_s: float,
        expected_channels: int,
        emit_stream: bool,
    ) -> Optional[float]:
        """
        What: Scoring helper `_score_with_model_components_from_buffer`.
        Does: Scores one event buffer using explicit model components (builder/estimator/calibration).
        Why: Calibration-time expert selection needs scoring against multiple candidate models.
        """
        if builder is None or estimator is None or score_cal is None:
            return None

        sig_ch = list(self._signal_channels) if self._signal_channels else list(self._eeg_channels)
        n_need = max(1, int(expected_channels))
        if len(sig_ch) < n_need:
            return None
        use_ch = sig_ch[:n_need]

        pre_s = int(round(abs(float(epoch_tmin_s)) * float(self._fs)))
        post_s = int(round(float(epoch_tmax_s) * float(self._fs)))
        i1 = int(marker_idx - pre_s)
        i2 = int(marker_idx + post_s)
        if i1 < 0 or i2 >= int(data.shape[1]) or i2 <= i1:
            return None

        ep = np.asarray(data[use_ch, i1 : i2 + 1], dtype=float).T  # [time, ch]
        if self._reference_channel is not None:
            ref = np.asarray(data[int(self._reference_channel), i1 : i2 + 1], dtype=float).reshape(-1, 1)
            ep = ep - ref
        for ci in range(ep.shape[1]):
            ep[:, ci] = self._apply_filter_cascade_1d(ep[:, ci])

        if pre_s > 1 and pre_s <= ep.shape[0]:
            # Update rolling per-channel drift stats from the pre-stim window
            # BEFORE baseline correction (want true sample mean/var, not the
            # centered version). Welford's algorithm keeps numerical accuracy
            # over long sessions without accumulating error.
            try:
                pre_block = np.asarray(ep[:pre_s, :], dtype=float)
                block_mean = np.mean(pre_block, axis=0)
                block_var = np.var(pre_block, axis=0)
                block_n = int(pre_block.shape[0])
                if self._drift_mean is None or self._drift_var is None or self._drift_n == 0:
                    self._drift_mean = block_mean.copy()
                    self._drift_var = block_var.copy()
                    self._drift_n = block_n
                else:
                    n_a = int(self._drift_n)
                    n_b = block_n
                    n_ab = n_a + n_b
                    delta = block_mean - self._drift_mean
                    new_mean = self._drift_mean + delta * (float(n_b) / float(n_ab))
                    # Parallel variance combination (Chan et al.).
                    m2_a = self._drift_var * float(n_a)
                    m2_b = block_var * float(n_b)
                    m2_ab = m2_a + m2_b + (delta ** 2) * (float(n_a) * float(n_b) / float(n_ab))
                    self._drift_mean = new_mean
                    self._drift_var = m2_ab / float(n_ab)
                    self._drift_n = n_ab
                # Once we've accumulated a baseline and are past calibration,
                # compare running variance against the snapshot taken at
                # calibration end. Any channel whose variance climbs above
                # _drift_warn_ratio x baseline triggers an impedance WARN,
                # throttled to one per ~10s so it does not flood the log.
                if (
                    self._drift_baseline_var is not None
                    and self._drift_baseline_n > 0
                    and self._drift_var is not None
                ):
                    base = np.maximum(self._drift_baseline_var, 1e-9)
                    cur = np.maximum(self._drift_var, 1e-9)
                    ratio = cur / base
                    bad = ratio > float(self._drift_warn_ratio)
                    if bool(np.any(bad)):
                        ts_now = time.time()
                        if ts_now - float(self._drift_last_warn_ts) > 10.0:
                            worst = int(np.argmax(ratio))
                            self.status.emit(
                                "Impedance WARN: ch"
                                f"{worst} variance {ratio[worst]:.1f}x baseline "
                                "(check electrode contact)"
                            )
                            self._drift_last_warn_ts = ts_now
            except Exception:
                # Drift tracking must never break the scoring path.
                pass
            ep = ep - np.mean(ep[:pre_s, :], axis=0, keepdims=True)

        te = np.arange(-pre_s, post_s + 1, dtype=float) / float(self._fs)
        feat_w = np.asarray(feat_windows, dtype=float)
        if feat_w.ndim != 2 or feat_w.shape[1] != 2:
            return None
        n_win = int(feat_w.shape[0])
        n_ch = int(ep.shape[1])
        x_erp = np.zeros((1, n_ch * n_win), dtype=float)
        col = 0
        for ci in range(n_ch):
            for wi in range(n_win):
                lo = float(feat_w[wi, 0])
                hi = float(feat_w[wi, 1])
                idx = (te >= lo) & (te <= hi)
                if np.any(idx):
                    x_erp[0, col] = float(np.mean(ep[idx, ci]))
                else:
                    x_erp[0, col] = 0.0
                col += 1

        live_sess = pp.SessionData(
            file="live_trial",
            fs=float(self._fs),
            x_erp=x_erp,
            y=np.array([False], dtype=bool),
            e=ep[:, None, :],  # [time, trials=1, channels]
            te=te,
            stim_on=np.array([0], dtype=int),
            curr_tgt_on=np.array([0.0], dtype=float),
            char_mat=np.zeros((1, 1), dtype=float),
            char_vars=["LIVE"],
            latency_shift_samp=0,
            removed_artifact_trials=0,
        )
        try:
            x_live = builder.transform(live_sess)  # type: ignore[union-attr]
            raw = pp.compute_model_scores(estimator, x_live)  # type: ignore[arg-type]
            cal = pp.apply_score_calibration(raw, score_cal)  # type: ignore[arg-type]
            if emit_stream:
                # Emit model-window stream for visibility; use channel-average epoch.
                self.eeg_stream.emit(np.mean(ep, axis=1).tolist())
            return float(np.asarray(cal, dtype=float).reshape(-1)[0])
        except Exception:
            return None

    def _score_event(
        self,
        kind: str,
        idx: int,
        words: Optional[Sequence[str]] = None,
        capture_target: Optional[bool] = None,
        capture_buffer: Optional[List[Dict[str, object]]] = None,
    ) -> float:
        """
        What: Scoring helper `_score_event`.
        Does: Computes decision evidence from model outputs or event windows.
        Why: Single scoring paths ensure consistent evidence scaling across modes.
        """
        if self._board is None:
            return 0.0

        k = str(kind).strip().lower()
        shown_words = [str(w) for w in (words or [])]
        if k == "word":
            self.flash.emit([])
            self.word_predictions.emit((shown_words, [int(idx)]))
        else:
            self.flash.emit([int(idx)])
            self.word_predictions.emit((shown_words, []))

        # Anchor all per-event deadlines to a single monotonic start time so
        # cumulative drift does not smear the trial boundary.
        self._marker_token += 1
        marker = float(self._marker_token)
        t_event_start = time.monotonic()
        try:
            self._board.insert_marker(marker)
        except Exception:
            pass
        flash_on_s = max(0.0, float(self.cfg.flash_on_ms) / 1000.0)
        self._sleep_until(t_event_start + flash_on_s)
        self.flash.emit([])
        self.word_predictions.emit((shown_words, []))
        waited_s = max(0.0, (self.cfg.inter_flash_ms + self.cfg.response_wait_ms) / 1000.0)
        self._sleep_until(t_event_start + flash_on_s + waited_s)

        # Ensure we have data to the trained model's epoch end.
        # All deadlines are measured from the marker insertion, so elapsed
        # already accounts for any oversleep in earlier phases.
        if self._dataset_model_loaded:
            need = max(0.0, float(self._dataset_epoch_tmax_s) + 0.02)
            self._sleep_until(t_event_start + need)

        # Count this as an attempted scored event regardless of outcome.
        self._marker_total_count += 1
        if self._marker_channel is None:
            return float("nan")

        # Pull rolling buffer with retry; NaN sentinel on marker miss lets the
        # caller exclude the trial instead of treating a missed marker as a
        # neutral 0.0 evidence observation.
        pulled = self._pull_board_buffer_for_marker(marker)
        if pulled is None:
            return float("nan")
        data, m = pulled
        if capture_buffer is not None and capture_target is not None:
            capture_buffer.append(
                {
                    "data": np.asarray(data, dtype=float).copy(),
                    "marker_idx": int(m),
                    "is_target": bool(capture_target),
                }
            )
        score_model = self._dataset_model_score_from_buffer(data, m)
        if score_model is not None and np.isfinite(score_model):
            return float(score_model)
        return float(self._amplitude_score_from_buffer(data, m))

    def _score_group_event(
        self,
        flashed_symbols: Sequence[int],
        flashed_words: Sequence[int],
        words: Sequence[str],
    ) -> float:
        """
        What: Scoring helper `_score_group_event`.
        Does: Flashes one mixed symbol/word set and returns a single trial evidence score.
        Why: Grouped flashes are the core stimulus unit for robust P300 probability updates.
        """
        if self._board is None:
            return 0.0

        symbol_sel = [int(i) for i in flashed_symbols if 0 <= int(i) < len(self.char_labels)]
        word_sel = [int(i) for i in flashed_words if 0 <= int(i) < len(words)]

        self.word_predictions.emit(([str(w) for w in words], word_sel))
        self.flash.emit(symbol_sel)

        # Monotonic anchor so each phase is a deadline, not an accumulating sleep.
        self._marker_token += 1
        marker = float(self._marker_token)
        t_event_start = time.monotonic()
        try:
            self._board.insert_marker(marker)
        except Exception:
            pass

        flash_on_s = max(0.0, float(self.cfg.flash_on_ms) / 1000.0)
        self._sleep_until(t_event_start + flash_on_s)
        self.flash.emit([])
        self.word_predictions.emit(([str(w) for w in words], []))
        waited_s = max(0.0, (self.cfg.inter_flash_ms + self.cfg.response_wait_ms) / 1000.0)
        self._sleep_until(t_event_start + flash_on_s + waited_s)

        if self._dataset_model_loaded:
            need = max(0.0, float(self._dataset_epoch_tmax_s) + 0.02)
            self._sleep_until(t_event_start + need)

        # Count this as an attempted scored event regardless of outcome.
        self._marker_total_count += 1
        if self._marker_channel is None:
            return float("nan")

        pulled = self._pull_board_buffer_for_marker(marker)
        if pulled is None:
            return float("nan")
        data, m = pulled
        score_model = self._dataset_model_score_from_buffer(data, m)
        if score_model is not None and np.isfinite(score_model):
            return float(score_model)
        return float(self._amplitude_score_from_buffer(data, m))

    def _score_to_group_target_probability(self, z_score: float, n_flashed: int, n_total: int) -> float:
        """
        What: Helper `_score_to_group_target_probability`.
        Does: Converts one scored flash group to posterior target-in-group probability.
        Why: Bayesian set updates require trial-level target probability, not raw score magnitude.

        When a live Platt fit is available we blend the Gaussian-based posterior
        (from calibration z-score means/sd) with the Platt sigmoid posterior
        via geometric mean. Platt is more robust to fat-tailed score
        distributions than the Gaussian assumption.
        """
        if n_total <= 1:
            return 0.5
        n_f = max(1, int(n_flashed))
        n_t = max(2, int(n_total))
        prior_t = float(np.clip(float(n_f) / float(n_t), 1e-4, 1.0 - 1e-4))
        lt = self._gaussian_pdf(float(z_score), self._calib_target_mu, self._calib_target_sd)
        ln = self._gaussian_pdf(float(z_score), self._calib_nontarget_mu, self._calib_nontarget_sd)
        num = lt * prior_t
        den = num + ln * (1.0 - prior_t)
        if den <= 1e-12 or (not np.isfinite(den)):
            p_gauss = prior_t
        else:
            p_gauss = float(np.clip(num / den, 1e-5, 1.0 - 1e-5))

        if not self._live_platt_fit:
            return p_gauss

        # Platt posterior for class=target at this z-score, then combine with
        # the group-size prior using Bayes on odds.
        logit_p = float(self._live_platt_a) * float(z_score) + float(self._live_platt_b)
        logit_p = float(np.clip(logit_p, -30.0, 30.0))
        p_platt_raw = 1.0 / (1.0 + np.exp(-logit_p))
        # Scale by the group-size prior: approximate posterior that THIS
        # flash group (rather than this trial in isolation) contains the
        # target. For n_f < n_t, scale down: p ≈ p_platt_raw * n_f / n_t.
        # We use a softer blend so a calibrated classifier isn't over-penalised.
        p_platt = float(np.clip(p_platt_raw * (float(n_f) / float(n_t)) + (1.0 - float(n_f) / float(n_t)) * 0.5 * p_platt_raw, 1e-5, 1.0 - 1e-5))

        # Geometric-mean blend in log-odds space (equivalent to averaging
        # log-odds, which is how independent evidence combines).
        def _logit(p: float) -> float:
            p = float(np.clip(p, 1e-5, 1.0 - 1e-5))
            return float(np.log(p / (1.0 - p)))

        l_blend = 0.5 * (_logit(p_gauss) + _logit(p_platt))
        l_blend = float(np.clip(l_blend, -30.0, 30.0))
        p_blend = 1.0 / (1.0 + np.exp(-l_blend))
        return float(np.clip(p_blend, 1e-5, 1.0 - 1e-5))

    def _update_group_posteriors(
        self,
        ps: np.ndarray,
        pw: np.ndarray,
        flashed_s_idx: Sequence[int],
        flashed_w_idx: Sequence[int],
        p_target_group: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        What: Helper `_update_group_posteriors`.
        Does: Applies one Bayesian probability update for flashed vs non-flashed item sets.
        Why: Per-group posterior accumulation is the main driver of robust class discrimination.
        """
        ps_old = np.asarray(ps, dtype=float).copy()
        pw_old = np.asarray(pw, dtype=float).copy()
        ns = int(ps_old.size)
        nw = int(pw_old.size)
        total = ns + nw
        if total <= 1:
            return ps_old, pw_old

        fs = {int(i) for i in flashed_s_idx if 0 <= int(i) < ns}
        fw = {int(i) for i in flashed_w_idx if 0 <= int(i) < nw}
        n_f = len(fs) + len(fw)
        n_nf = max(1, total - n_f)
        n_f = max(1, n_f)

        q_s = ps_old.copy()
        q_w = pw_old.copy()
        p_t = float(np.clip(float(p_target_group), 1e-5, 1.0 - 1e-5))
        p_nt = 1.0 - p_t

        for i in range(ns):
            if i in fs:
                q_s[i] *= p_t / float(n_f)
            else:
                q_s[i] *= p_nt / float(n_nf)
        for j in range(nw):
            if j in fw:
                q_w[j] *= p_t / float(n_f)
            else:
                q_w[j] *= p_nt / float(n_nf)

        z = float(np.sum(q_s) + np.sum(q_w))
        if (not np.isfinite(z)) or z <= 1e-12:
            return ps_old, pw_old
        q_s /= z
        q_w /= z

        smooth = float(np.clip(float(self.cfg.probability_smoothing), 0.0, 1.0))
        new_s = (1.0 - smooth) * ps_old + smooth * q_s
        new_w = (1.0 - smooth) * pw_old + smooth * q_w
        z2 = float(np.sum(new_s) + np.sum(new_w))
        if (not np.isfinite(z2)) or z2 <= 1e-12:
            return ps_old, pw_old
        new_s /= z2
        new_w /= z2
        return new_s, new_w

    def _choose_flash_group(
        self,
        symbol_candidates: Sequence[int],
        ps: np.ndarray,
        words: Sequence[str],
        pw: np.ndarray,
    ) -> Tuple[List[int], List[int]]:
        """
        What: Builder `_choose_flash_group`.
        Does: Builds one mixed flash group using high-vs-low probability composition.
        Why: Flashing one likely item with several unlikely items maximizes discriminatory gain.
        """
        group_size = max(2, int(self.cfg.flash_group_size))
        n_sym = len(symbol_candidates)
        n_word = len(words)
        if n_sym + n_word == 0:
            return [], []

        # Start with the current highest-probability item across symbols and words.
        top_is_word = False
        top_s_idx = int(np.argmax(ps)) if n_sym > 0 else -1
        top_w_idx = int(np.argmax(pw)) if n_word > 0 else -1
        if n_word > 0 and (n_sym <= 0 or float(pw[top_w_idx]) >= float(ps[top_s_idx])):
            top_is_word = True

        chosen_s: List[int] = []
        chosen_w: List[int] = []
        if top_is_word and top_w_idx >= 0:
            chosen_w.append(int(top_w_idx))
        elif top_s_idx >= 0:
            chosen_s.append(int(top_s_idx))

        target_word_count = 0
        if n_word > 0:
            target_word_count = int(round(group_size * float(np.clip(self.cfg.word_flash_ratio, 0.0, 1.0))))
            target_word_count = max(1, min(target_word_count, group_size - 1))

        sym_low = list(np.argsort(ps)) if n_sym > 0 else []
        word_low = list(np.argsort(pw)) if n_word > 0 else []
        sym_low = [int(i) for i in sym_low if int(i) not in chosen_s]
        word_low = [int(i) for i in word_low if int(i) not in chosen_w]

        while len(chosen_s) + len(chosen_w) < group_size:
            need_word = (len(chosen_w) < target_word_count) and (len(word_low) > 0)
            need_sym = len(sym_low) > 0
            if need_word and (not need_sym or len(chosen_w) <= len(chosen_s)):
                chosen_w.append(int(word_low.pop(0)))
                continue
            if need_sym:
                chosen_s.append(int(sym_low.pop(0)))
                continue
            if len(word_low) > 0:
                chosen_w.append(int(word_low.pop(0)))
                continue
            break

        flashed_symbols = [int(symbol_candidates[i]) for i in chosen_s if 0 <= int(i) < n_sym]
        flashed_words = [int(i) for i in chosen_w if 0 <= int(i) < n_word]
        return flashed_symbols, flashed_words

    @staticmethod
    def _robust_std(x: np.ndarray) -> float:
        """
        What: Helper `_robust_std`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        if x.size <= 1:
            return 1.0
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med)))
        rs = 1.4826 * mad
        if not np.isfinite(rs) or rs < 1e-6:
            rs = float(np.std(x))
        if not np.isfinite(rs) or rs < 1e-6:
            rs = 1.0
        return rs

    def _normalize_score(self, raw_score: float) -> float:
        """
        What: Normalizer `_normalize_score`.
        Does: Transforms raw values into a stable representation expected by later steps.
        Why: Stable normalization reduces sensitivity to session-to-session variance.
        """
        return float((float(raw_score) - float(self._calib_bias)) / float(self._calib_scale))

    def _select_best_expert_from_calibration(
        self,
        calib_events: Sequence[Dict[str, object]],
    ) -> Optional[Tuple[Dict[str, object], np.ndarray, np.ndarray, float]]:
        """
        What: Selector `_select_best_expert_from_calibration`.
        Does: Scores captured calibration events across expert models and returns best-separating expert.
        Why: Live personalization should pick the expert that best separates target/non-target responses.
        """
        if not self._dataset_model_loaded or len(self._dataset_experts) <= 1:
            return None
        if not calib_events:
            return None

        best_payload: Optional[Tuple[Dict[str, object], np.ndarray, np.ndarray, float]] = None
        best_sep = -np.inf

        for expert in self._dataset_experts:
            builder = expert.get("builder", None)
            estimator = expert.get("estimator", None)
            score_cal = expert.get("score_calibration", None)
            feat_w = np.asarray(expert.get("feat_windows", self._dataset_feat_windows), dtype=float)
            tmin = float(expert.get("epoch_tmin_s", self._dataset_epoch_tmin_s))
            tmax = float(expert.get("epoch_tmax_s", self._dataset_epoch_tmax_s))
            exp_ch = int(expert.get("expected_channels", self._dataset_expected_channels))

            t_scores: List[float] = []
            n_scores: List[float] = []
            for ev in calib_events:
                data = ev.get("data", None)
                marker_idx = ev.get("marker_idx", None)
                is_target = bool(ev.get("is_target", False))
                if not isinstance(data, np.ndarray):
                    continue
                if marker_idx is None:
                    continue
                sc = self._score_with_model_components_from_buffer(
                    data=data,
                    marker_idx=int(marker_idx),
                    builder=builder,
                    estimator=estimator,
                    score_cal=score_cal,
                    feat_windows=feat_w,
                    epoch_tmin_s=tmin,
                    epoch_tmax_s=tmax,
                    expected_channels=exp_ch,
                    emit_stream=False,
                )
                if sc is None or (not np.isfinite(sc)):
                    continue
                if is_target:
                    t_scores.append(float(sc))
                else:
                    n_scores.append(float(sc))

            t_arr = np.asarray(t_scores, dtype=float)
            n_arr = np.asarray(n_scores, dtype=float)
            if t_arr.size < 4 or n_arr.size < 12:
                continue

            bias = float(np.median(n_arr))
            scale = float(self._robust_std(n_arr))
            tz = (t_arr - bias) / scale
            nz = (n_arr - bias) / scale
            sep = float(np.median(tz) - np.median(nz))

            if sep > best_sep:
                best_sep = sep
                best_payload = (expert, t_arr, n_arr, sep)

        return best_payload

    def _run_calibration(self) -> None:
        """
        What: Helper `_run_calibration`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        self.focus.emit([])
        try:
            if not self.cfg.calibration_enabled:
                self._calibrated = False
                self._calib_bias = 0.0
                self._calib_scale = 1.0
                self._calib_threshold = 0.0
                self.status.emit("Calibration disabled.")
                return

            letter_idxs = [i for i in self._output_indices if self.char_labels[i].isalpha()]
            candidates = letter_idxs if letter_idxs else list(self._output_indices)
            if not candidates:
                raise RuntimeError("Calibration failed: no candidate symbols available.")

            n_targets = max(2, min(int(self.cfg.calibration_targets), len(candidates)))
            target_indices = list(self._rng.choice(candidates, size=n_targets, replace=False))
            target_scores: List[float] = []
            non_scores: List[float] = []
            calib_events: List[Dict[str, object]] = []

            for ci, tgt in enumerate(target_indices, start=1):
                if self._stop_evt.is_set():
                    return
                tok = self.char_labels[int(tgt)]
                self.status.emit(f"Calibration {ci}/{n_targets}: focus on '{tok}'")
                # Subject-facing instruction in the large typing display.
                self.typed.emit(
                    f"→ Calibration {ci}/{n_targets}. "
                    f"Focus on the character '{tok}' and count the times "
                    f"it flashes. Do not move."
                )
                # Keep target highlighted during this calibration block so it is easy to lock gaze.
                self.focus.emit([int(tgt)])
                # Immediately flash the calibration target so the user can lock gaze quickly.
                self.flash.emit([int(tgt)])
                if not self._interruptible_sleep(max(0.2, float(self.cfg.calibration_focus_ms) / 1000.0)):
                    return
                self.flash.emit([])
                # Small settle gap before random flashes start.
                if not self._interruptible_sleep(0.08):
                    return
                self.word_predictions.emit(([], []))

                for _ in range(max(1, int(self.cfg.calibration_rounds))):
                    order = list(self._flash_indices)
                    self._rng.shuffle(order)
                    for idx in order:
                        if self._stop_evt.is_set():
                            return
                        is_target_evt = bool(int(idx) == int(tgt))
                        sc = float(
                            self._score_event(
                                "symbol",
                                int(idx),
                                capture_target=is_target_evt,
                                capture_buffer=calib_events,
                            )
                        )
                        # Skip dropped-marker events — they carry no evidence
                        # and would bias calibration statistics toward 0.
                        if not np.isfinite(sc):
                            continue
                        if is_target_evt:
                            target_scores.append(sc)
                        else:
                            non_scores.append(sc)

            # If an expert bank is present, pick the best-separating expert from calibration events.
            best_expert = self._select_best_expert_from_calibration(calib_events)
            if best_expert is not None:
                expert, t_best, n_best, sep_best = best_expert
                self._activate_dataset_expert(expert, announce=False)
                target_scores = [float(v) for v in np.asarray(t_best, dtype=float).reshape(-1)]
                non_scores = [float(v) for v in np.asarray(n_best, dtype=float).reshape(-1)]
                self.status.emit(
                    "Calibration expert selected: "
                    f"{self._dataset_active_expert_label} ({self._dataset_active_expert_name}) "
                    f"sep={sep_best:.3f}"
                )

            t = np.asarray(target_scores, dtype=float)
            n = np.asarray(non_scores, dtype=float)
            if t.size < 4 or n.size < 12:
                raise RuntimeError(
                    f"Calibration failed: insufficient samples (target={t.size}, non_target={n.size})."
                )

            bias = float(np.median(n))
            scale = float(self._robust_std(n))
            tz = (t - bias) / scale
            nz = (n - bias) / scale
            # Build threshold from non-target upper quantile and target median in z-space.
            q = float(np.clip(self.cfg.calibration_nt_quantile, 0.50, 0.995))
            nt_q = float(np.quantile(nz, q))
            t_med = float(np.median(tz))
            threshold = float((nt_q + t_med) * 0.5 if t_med > nt_q else nt_q + 0.05)

            self._calib_bias = bias
            self._calib_scale = scale
            self._calib_threshold = max(float(self.cfg.decision_threshold), threshold)
            self._calib_target_mu = float(np.mean(tz))
            self._calib_target_sd = float(self._robust_std(tz))
            self._calib_nontarget_mu = float(np.mean(nz))
            self._calib_nontarget_sd = float(self._robust_std(nz))
            self._calibrated = True

            # Calibration-driven Platt refit. Goes on top of the existing
            # (bias, scale) affine: we fit a logistic regression on the
            # normalised z-scores so that p = sigmoid(a*z + b) matches the
            # per-subject class separation.
            try:
                from sklearn.linear_model import LogisticRegression  # local import
                s_all = np.concatenate([tz, nz], axis=0).reshape(-1, 1)
                y_all = np.concatenate(
                    [np.ones_like(tz, dtype=int), np.zeros_like(nz, dtype=int)], axis=0
                )
                if np.unique(y_all).size == 2 and s_all.size >= 16:
                    _pl = LogisticRegression(C=2.0, max_iter=1000, solver="lbfgs")
                    _pl.fit(s_all, y_all)
                    self._live_platt_a = float(_pl.coef_[0, 0])
                    self._live_platt_b = float(_pl.intercept_[0])
                    self._live_platt_fit = True
                    # Seed the rolling buffer so background re-fits have history.
                    self._rolling_scores = [float(v) for v in np.concatenate([tz, nz])]
                    self._rolling_labels = [1] * int(tz.size) + [0] * int(nz.size)
                    self._rolling_scores = self._rolling_scores[-self._rolling_max_len:]
                    self._rolling_labels = self._rolling_labels[-self._rolling_max_len:]
                    self.status.emit(
                        f"Live Platt fit: a={self._live_platt_a:+.3f} b={self._live_platt_b:+.3f} "
                        f"n={int(s_all.size)}"
                    )
            except Exception as _exc:
                # Non-fatal: fall back to affine-only calibration.
                print(f"[calibration] Platt refit skipped: {_exc}", flush=True)

            # Snapshot rolling per-channel variance learned during calibration
            # as the "healthy contact" reference. The online impedance check
            # compares live variance against this and flags when a channel
            # climbs past _drift_warn_ratio x baseline (electrode popped off,
            # gel dried up, cable pulled, etc.).
            try:
                if self._drift_var is not None and self._drift_n > 0:
                    self._drift_baseline_var = np.asarray(self._drift_var, dtype=float).copy()
                    self._drift_baseline_n = int(self._drift_n)
                    med_var = float(np.median(self._drift_baseline_var))
                    self.status.emit(
                        f"Drift baseline: n={self._drift_baseline_n}, "
                        f"median_var={med_var:.2f} uV^2 (warn at {self._drift_warn_ratio:.1f}x)"
                    )
            except Exception:
                pass

            sep = float(np.median(tz) - np.median(nz))
            self.status.emit(
                f"Calibration done: sep={sep:.3f}, nt_q={nt_q:.3f}, "
                f"thr={self._calib_threshold:.3f}, mu_t={self._calib_target_mu:.3f}, mu_nt={self._calib_nontarget_mu:.3f}"
            )
            print(
                f"[calibration] target_n={t.size} non_target_n={n.size} "
                f"bias={bias:.6f} scale={scale:.6f} thr={self._calib_threshold:.3f} "
                f"mu_t={self._calib_target_mu:.3f} sd_t={self._calib_target_sd:.3f} "
                f"mu_nt={self._calib_nontarget_mu:.3f} sd_nt={self._calib_nontarget_sd:.3f} "
                f"sep={sep:.3f}",
                flush=True,
            )
        finally:
            self.focus.emit([])

    def _apply_decoded_token(self, token: str) -> None:
        """
        What: Apply step `_apply_decoded_token`.
        Does: Applies a chosen transform or decoded decision to pipeline state.
        Why: Keeping state transitions explicit reduces unintended side effects.
        """
        tok = str(token)
        if tok == "Bs":
            if self._typed_text:
                self._typed_text = self._typed_text[:-1]
        else:
            ch = _token_to_char(tok)
            if ch:
                self._typed_text += ch
        self._sentence_words = _extract_sentence_words(self._typed_text)

    def _apply_decoded_word(self, word: str) -> None:
        """
        What: Apply step `_apply_decoded_word`.
        Does: Applies a chosen transform or decoded decision to pipeline state.
        Why: Keeping state transitions explicit reduces unintended side effects.
        """
        w = str(word).strip().upper()
        if not w:
            return
        txt = self._typed_text
        end = len(txt)
        start = end
        while start > 0 and txt[start - 1].isalnum():
            start -= 1
        self._typed_text = txt[:start] + w
        if self.cfg.auto_space_after_word and self._typed_text and (not self._typed_text.endswith(" ")):
            self._typed_text += " "
        self._sentence_words = _extract_sentence_words(self._typed_text)

    def _on_word_committed(self, word: str) -> None:
        """Hook called after each word commit.

        Runs two optional background passes, both fire-and-forget so the
        live flash loop is never blocked:

        1. Char-LLM boundary refinement (when ``CB_LIVE_ENABLE_CHAR_LLM=1``):
           for each letter position in the just-committed word we hand the
           per-position BCI top-k to the local char-LLM and let it pick the
           most linguistically plausible letter. If the new word differs
           from the committed word AND is in the dictionary, we overwrite
           the last typed word.
        2. Rolling Platt re-fit (every ``CB_LIVE_ROLLING_PLATT_EVERY``
           commits): push accumulated per-position target scores into a
           rolling buffer and refit Platt on it. This adapts the decoder's
           calibrated probability mapping to within-session drift without
           asking the user to recalibrate.
        """
        committed = str(word).strip().upper()

        # ---- Char-LLM refinement -----------------------------------------
        if _LIVE_ENABLE_CHAR_LLM and committed and self._word_char_topk:
            topk_snapshot = [list(b) for b in self._word_char_topk]

            def _llm_job() -> None:
                try:
                    refined_chars: List[str] = []
                    for pos, bucket in enumerate(topk_snapshot):
                        if not bucket:
                            if pos < len(committed):
                                refined_chars.append(committed[pos])
                            continue
                        top1_tok, top1_p = bucket[0]
                        if float(top1_p) >= 0.95:
                            refined_chars.append(str(top1_tok))
                            continue
                        cand_tokens = [str(t) for (t, _p) in bucket]
                        try:
                            # History: committed text so far up to this word.
                            hist = self._typed_text[: max(0, len(self._typed_text) - len(committed) - 1)]
                            pick = _llm_char_choose_text(cand_tokens, history=hist[-200:])
                            pick = str(pick or top1_tok).strip().upper()[:1]
                            refined_chars.append(pick if pick else str(top1_tok))
                        except Exception:
                            refined_chars.append(str(top1_tok))
                    refined = "".join(refined_chars).strip()
                    if refined and refined != committed and refined in self._word_set:
                        # Overwrite last word in self._typed_text atomically.
                        txt = self._typed_text
                        # Strip trailing space added by auto-space.
                        had_trailing = txt.endswith(" ")
                        core = txt.rstrip(" ")
                        if core.upper().endswith(committed):
                            new_core = core[: len(core) - len(committed)] + refined
                            self._typed_text = new_core + (" " if had_trailing else "")
                            self._sentence_words = _extract_sentence_words(self._typed_text)
                            self.typed.emit(self._typed_text)
                            self.sentence.emit(" ".join(self._sentence_words))
                            self.status.emit(
                                f"Char-LLM refined '{committed}' -> '{refined}'"
                            )
                except Exception as exc:
                    err = _llm_char_last_error()
                    msg = f"Char-LLM boundary pass failed: {exc}" + (f" ({err})" if err else "")
                    print(f"[live] {msg}", flush=True)

            try:
                _t = threading.Thread(target=_llm_job, name="cb-live-llm-char", daemon=True)
                _t.start()
            except Exception as _e:
                print(f"[live] could not spawn char-LLM thread: {_e}", flush=True)

        # ---- Rolling-Platt refit -----------------------------------------
        # Treat the committed word as (lightly) supervised: the top-1 token at
        # each position is the "target" letter the user intended, so the
        # affine-normalised score of that position was positive-class evidence.
        # This is a weak label (false when the commit is itself wrong) but is
        # still useful for keeping the mapping z -> p aligned with live stats.
        try:
            self._refresh_rolling_platt_async()
        except Exception:
            pass

    def _refresh_rolling_platt_async(self) -> None:
        """Refit Platt on the rolling buffer every N chars, in a thread."""
        if int(self._chars_since_platt_refit) < int(_LIVE_ROLLING_PLATT_EVERY):
            return
        if len(self._rolling_scores) < 30:
            self._chars_since_platt_refit = 0
            return
        self._chars_since_platt_refit = 0
        scores = list(self._rolling_scores[-self._rolling_max_len:])
        labels = list(self._rolling_labels[-self._rolling_max_len:])
        if len(set(labels)) < 2:
            return

        def _job() -> None:
            try:
                from sklearn.linear_model import LogisticRegression
                X = np.asarray(scores, dtype=float).reshape(-1, 1)
                y = np.asarray(labels, dtype=int).reshape(-1)
                lr = LogisticRegression(C=2.0, max_iter=1000, solver="lbfgs")
                lr.fit(X, y)
                self._live_platt_a = float(lr.coef_[0, 0])
                self._live_platt_b = float(lr.intercept_[0])
                self._live_platt_fit = True
                self.status.emit(
                    "Live Platt refit (rolling): "
                    f"a={self._live_platt_a:+.3f} b={self._live_platt_b:+.3f} "
                    f"n={int(X.shape[0])}"
                )
            except Exception as exc:
                print(f"[live] rolling Platt refit skipped: {exc}", flush=True)

        try:
            threading.Thread(target=_job, name="cb-live-platt", daemon=True).start()
        except Exception:
            pass

    def _sleep_interruptible(self, duration_s: float) -> None:
        """
        What: Sleep helper `_sleep_interruptible`.
        Does: Waits for a duration while periodically checking the worker stop flag.
        Why: Interruptible waits keep shutdown responsive during cooldown windows.
        """
        # Prefer Event.wait over time.sleep: it returns immediately when Stop
        # is requested rather than sleeping out the full tick.
        target = max(0.0, float(duration_s))
        if target <= 0.0:
            return
        self._stop_evt.wait(target)

    def _build_event_sequence(self, symbol_pool: Sequence[int], words: Sequence[str]) -> List[Tuple[str, int]]:
        """
        What: Builder `_build_event_sequence`.
        Does: Constructs derived structures used by decoding, flashing, or UI playback.
        Why: Centralized construction keeps repeated logic consistent across folds and runs.
        """
        symbol_order = [int(i) for i in symbol_pool]
        self._rng.shuffle(symbol_order)

        selection_mode = str(self.cfg.selection_mode).strip().lower()
        if selection_mode != "symbol_word" or (not words):
            return [("symbol", int(i)) for i in symbol_order]

        total_slots = len(symbol_order)
        if total_slots <= 1:
            return [("symbol", int(i)) for i in symbol_order]

        word_ids = list(range(min(len(words), 9)))
        if not word_ids:
            return [("symbol", int(i)) for i in symbol_order]
        self._rng.shuffle(word_ids)
        ratio = float(np.clip(float(self.cfg.word_flash_ratio), 0.0, 1.0))
        # Interleave word flashes inside the same cycle length (no extra simultaneous flashes).
        n_word = max(1, int(round(total_slots * ratio)))
        n_word = min(n_word, total_slots - 1)

        slot_ids = np.arange(total_slots, dtype=int)
        picked = self._rng.choice(slot_ids, size=n_word, replace=False)
        word_slots = {int(v) for v in np.asarray(picked).reshape(-1)}

        events: List[Tuple[str, int]] = []
        sym_ptr = 0
        word_ptr = 0
        for slot in range(total_slots):
            if slot in word_slots:
                wid = int(word_ids[word_ptr % len(word_ids)])
                events.append(("word", wid))
                word_ptr += 1
            else:
                events.append(("symbol", int(symbol_order[sym_ptr])))
                sym_ptr += 1
        return events

    def _decode_one_character(self) -> bool:
        """
        What: Decoder step `_decode_one_character`.
        Does: Converts trial-level evidence into symbol/word-level decisions.
        Why: Isolating decoding logic makes tradeoffs between accuracy and speed explicit.
        """
        typed_before = str(self._typed_text)
        symbol_candidates = self._build_flash_pool()
        if not symbol_candidates:
            raise RuntimeError("Flash pool is empty; cannot continue live decoding.")

        words = self._prefix_candidates(self._typed_text, k=9)
        if str(self.cfg.selection_mode).strip().lower() != "symbol_word":
            words = []

        n_sym = len(symbol_candidates)
        n_word = len(words)
        total = n_sym + n_word
        if total <= 0:
            raise RuntimeError("No decode candidates available for this character.")

        ps = np.ones(n_sym, dtype=float) / float(total)
        pw = np.ones(n_word, dtype=float) / float(total) if n_word > 0 else np.zeros(0, dtype=float)

        groups_per_round = max(1, int(math.ceil(float(n_sym) / float(max(2, int(self.cfg.flash_group_size))))))
        n_groups_max = max(
            int(self.cfg.min_groups_per_char),
            int(self.cfg.rounds_per_char) * groups_per_round,
        )
        n_groups_done = 0
        # Per-character trace of (z, symbol_idx_set). After the character is
        # committed, for each entry we know whether the committed symbol was
        # in that flash group, which gives weak supervision for rolling-Platt
        # refit. Cleared at the start of each character decision.
        _char_group_trace: List[Tuple[float, set]] = []

        for _ in range(n_groups_max):
            if self._stop_evt.is_set():
                return False
            fsym, fword = self._choose_flash_group(symbol_candidates, ps, words, pw)
            if not fsym and not fword:
                break
            raw_score = float(self._score_group_event(fsym, fword, words))
            # On a marker miss the score is NaN: skip the Bayesian update to
            # avoid poisoning posteriors with fabricated evidence.
            if not np.isfinite(raw_score):
                continue
            z = float(self._normalize_score(raw_score))
            p_group = self._score_to_group_target_probability(z, len(fsym) + len(fword), n_sym + n_word)

            fsym_idx = [symbol_candidates.index(int(s)) for s in fsym if int(s) in symbol_candidates]
            fword_idx = [int(w) for w in fword if 0 <= int(w) < n_word]
            ps, pw = self._update_group_posteriors(ps, pw, fsym_idx, fword_idx, p_group)
            n_groups_done += 1
            _char_group_trace.append((float(z), {int(i) for i in fsym_idx}))

            pmax = float(max(float(np.max(ps)) if ps.size else 0.0, float(np.max(pw)) if pw.size else 0.0))
            # Early-stopping: either the calibration threshold OR the
            # environment-configured floor (CB_EARLY_STOP_PROB, default 0.9).
            # Stopping early on a high posterior is the single biggest ITR win
            # for P300 spellers and is strictly safer than continuing to flash
            # once evidence has saturated (additional flashes can only add
            # noise to an already-decided symbol).
            _early_stop_prob = float(_LIVE_EARLY_STOP_PROB) if float(_LIVE_EARLY_STOP_PROB) > 0.0 else float("inf")
            if n_groups_done >= int(self.cfg.min_groups_per_char) and (
                pmax >= float(self._calib_threshold) or pmax >= _early_stop_prob
            ):
                break

        best_s_arr = int(np.argmax(ps)) if ps.size else -1
        best_symbol_idx = int(symbol_candidates[best_s_arr]) if best_s_arr >= 0 else -1
        best_symbol_prob = float(ps[best_s_arr]) if best_s_arr >= 0 else 0.0

        best_word_idx = int(np.argmax(pw)) if pw.size else -1
        best_word_prob = float(pw[best_word_idx]) if best_word_idx >= 0 else 0.0
        second_word_prob = 0.0
        if pw.size > 1:
            ord_w = np.argsort(pw)[::-1]
            second_word_prob = float(pw[int(ord_w[1])])

        use_word = False
        if best_word_idx >= 0 and len(words) > 0:
            thr = float(self.cfg.word_commit_threshold)
            mar = float(self.cfg.word_commit_margin)
            margin_ref = max(best_symbol_prob, second_word_prob)
            if best_word_prob >= thr and (best_word_prob - margin_ref) >= mar:
                use_word = True

        # Collect per-position top-k character candidates for this decision
        # from the symbol posterior ``ps``. Used by the char-LLM boundary hook
        # and by rolling-Platt supervision.
        _topk_for_pos: List[Tuple[str, float]] = []
        if ps.size:
            _kcap = int(min(5, ps.size))
            _ord = np.argsort(ps)[::-1][:_kcap]
            for j in _ord:
                _ti = int(symbol_candidates[int(j)])
                _tok = self.char_labels[_ti] if 0 <= _ti < len(self.char_labels) else ""
                if _tok:
                    _topk_for_pos.append((str(_tok), float(ps[int(j)])))

        if use_word:
            chosen_word = str(words[best_word_idx])
            self._apply_decoded_word(chosen_word)
            chosen_desc = f"word:{chosen_word}"
            chosen_score = best_word_prob
            # A word commit ends the current word scope — clear per-char topk.
            self._word_char_topk = []
            # Optional char-LLM refinement on the just-committed word using
            # per-position BCI top-k (filled over the preceding character
            # commits). If no per-char evidence was collected (e.g. word
            # committed on the very first group), skip.
            self._on_word_committed(chosen_word)
        else:
            if self._calibrated and (best_symbol_prob < float(self._calib_threshold)):
                likely = self._likely_next_letter_indices()
                if likely:
                    idx_map = {int(sym): i for i, sym in enumerate(symbol_candidates)}
                    valid_likely = [int(j) for j in likely if int(j) in idx_map]
                    if valid_likely:
                        best_symbol_idx = int(max(valid_likely, key=lambda j: float(ps[idx_map[int(j)]])))
                        best_symbol_prob = float(ps[idx_map[best_symbol_idx]])
            best_tok = self.char_labels[best_symbol_idx] if 0 <= best_symbol_idx < len(self.char_labels) else ""
            self._apply_decoded_token(best_tok)
            chosen_desc = f"symbol:{best_tok}"
            chosen_score = best_symbol_prob
            # Record per-position top-k for the word currently being typed.
            # On space/backspace commits the list is reset below.
            if best_tok == "Bs":
                if self._word_char_topk:
                    self._word_char_topk.pop()
            elif best_tok == " " or self._typed_text.endswith(" "):
                # Word boundary already applied via _apply_decoded_token + _extract_sentence_words.
                if self._sentence_words:
                    _just_committed = self._sentence_words[-1]
                    self._on_word_committed(_just_committed)
                self._word_char_topk = []
            else:
                # Normal alpha/alnum char: append its top-k bucket.
                self._word_char_topk.append(list(_topk_for_pos))
        self._decoded_chars += 1
        self._chars_since_platt_refit += 1

        # Rolling top-posterior tracker for calibration-health warnings.
        self._recent_top_probs.append(float(chosen_score))
        _w = int(max(1, _LIVE_POSTERIOR_FLOOR_WINDOW))
        if len(self._recent_top_probs) > _w:
            self._recent_top_probs = self._recent_top_probs[-_w:]
        if len(self._recent_top_probs) == _w:
            _avg = float(np.mean(self._recent_top_probs))
            if _avg < float(_LIVE_POSTERIOR_FLOOR):
                self.status.emit(
                    f"Calibration warning: avg top posterior {_avg:.2f} < "
                    f"{float(_LIVE_POSTERIOR_FLOOR):.2f} over last {_w} chars. "
                    "Consider re-running calibration or checking impedance."
                )

        self.typed.emit(self._typed_text)
        self.sentence.emit(" ".join(self._sentence_words))
        words = self._prefix_candidates(self._typed_text, k=9)
        self.word_predictions.emit((words, []))

        # Push labeled samples into rolling buffer for Platt refits. Label
        # each past flash group by whether the committed symbol was in it.
        # Only supervise when commit confidence is high enough to be trusted
        # as a weak label.
        if (not use_word) and best_s_arr >= 0 and float(best_symbol_prob) >= 0.60 and _char_group_trace:
            for (_z, _sset) in _char_group_trace:
                lab = 1 if int(best_s_arr) in _sset else 0
                self._rolling_scores.append(float(_z))
                self._rolling_labels.append(int(lab))
            if len(self._rolling_scores) > self._rolling_max_len:
                self._rolling_scores = self._rolling_scores[-self._rolling_max_len:]
                self._rolling_labels = self._rolling_labels[-self._rolling_max_len:]

        print(
            f"[live] decoded[{self._decoded_chars}] choice={chosen_desc} "
            f"typed={self._typed_text!r} pool={len(symbol_candidates)} groups={n_groups_done} "
            f"p={chosen_score:.3f} thr={self._calib_threshold:.3f}",
            flush=True,
        )
        return (not typed_before.endswith(" ")) and str(self._typed_text).endswith(" ")

    @pyqtSlot()
    def run(self) -> None:
        """
        What: Main execution loop.
        Does: Runs the end-to-end pipeline sequence for this worker/script entry point.
        Why: A single run loop keeps lifecycle and failure handling centralized.
        """
        try:
            self.status.emit("Initialising P300 BCI Speller System...")
            self.typed.emit(
                "→ Setting up the headset and loading the model. "
                "Please wait..."
            )
            self.sentence.emit("")
            self.eeg_stream.emit([])
            self.word_predictions.emit(([], []))

            # Device setup -> warmup -> calibration -> steady-state decode loop.
            self._connect_board()
            self._load_dataset_model_artifact()
            if self._dataset_model_loaded and len(self._signal_channels) < int(self._dataset_expected_channels):
                self.status.emit(
                    "Dataset model disabled for this run: expected at least "
                    f"{self._dataset_expected_channels} signal channels, got {len(self._signal_channels)}."
                )
                self._dataset_model_loaded = False
            self.status.emit(
                f"Connected to Cyton on {self.cfg.serial_port} | fs={self._fs:.1f}Hz | "
                f"eeg_ch={len(self._eeg_channels)} [{self._eeg_channel_ids_desc}] | "
                f"signal={self._signal_channels} ref={self._reference_channel} gnd={self._ground_channel} | "
                f"{self._electrode_role_desc} | mode={self.cfg.selection_mode} | "
                f"dataset_model={'on' if self._dataset_model_loaded else 'off'}"
                f"{f'[{self._dataset_active_expert_label}]' if self._dataset_model_loaded else ''}"
            )
            self.status.emit("Connected. Warming up EEG stream...")
            self.typed.emit(
                "→ Warming up the EEG stream. Sit still, eyes open, "
                "fixate on the screen centre."
            )
            if not self._interruptible_sleep(max(0.5, float(self.cfg.warmup_s))):
                return
            # A1 hybrid input: spin up the EOG blink detector now that the
            # board is connected and self._fs is correctly populated. No-op
            # if the user hasn't enabled blink detection in the config.
            self._start_blink_detector()
            self.status.emit("Starting calibration...")
            self.typed.emit(
                "→ Calibration starting. The system will tell you which "
                "character to focus on for each trial. Look at the named "
                "character and count the times it flashes — do not move."
            )
            self._run_calibration()
            self.status.emit("Starting live test...")
            self.typed.emit(
                "→ Calibration complete. Now type the target string by "
                "focusing on each character in turn. Blink once to delete "
                "an incorrect selection."
            )

            while not self._stop_evt.is_set():
                if self.cfg.max_chars > 0 and self._decoded_chars >= int(self.cfg.max_chars):
                    break
                space_committed = bool(self._decode_one_character())
                if self._stop_evt.is_set():
                    break
                if space_committed and float(self.cfg.space_cooldown_s) > 0.0:
                    cool_s = float(self.cfg.space_cooldown_s)
                    self.status.emit(
                        f"Space decoded. Cooling down {cool_s:.1f}s before next word..."
                    )
                    self._sleep_interruptible(cool_s)

            self.flash.emit([])
            self.focus.emit([])
            self.word_predictions.emit((self._prefix_candidates(self._typed_text, 9), []))
            self.status.emit("Live decoding stopped.")
            # Append a session-end note. Don't overwrite the typed text if it's
            # non-empty; just add a clear marker that the session is over.
            final_text = (str(self._typed_text or "") + "  [session ended]").strip()
            self.typed.emit(final_text)
        except Exception as exc:
            trace = traceback.format_exc()
            msg = f"{exc}\n\n{trace}"
            self.failed.emit(msg)
        finally:
            self._disconnect_board()
            self.finished.emit()


class LiveCytonController(QObject):
    """
    What: Coordinator `LiveCytonController`.
    Does: Coordinates worker events with GUI updates and user-visible state changes.
    Why: A controller layer keeps UI concerns separate from core decoding logic.
    """
    def __init__(self, gui: P300SpellerGUI, cfg: LiveCytonConfig) -> None:
        """
        What: Initializer for `LiveCytonController`.
        Does: Sets up runtime state, configuration, and signal wiring used by later methods.
        Why: Predictable initialization avoids hidden state bugs during long-running sessions.
        """
        super().__init__()
        self.gui = gui
        self.cfg = cfg

        self._thread = QThread()
        self._worker = CytonLiveWorker(cfg=cfg, char_labels=gui.char_labels)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.status.connect(self._on_status)
        self._worker.typed.connect(self._on_typed)
        self._worker.sentence.connect(self._on_sentence)
        self._worker.word_predictions.connect(self._on_word_predictions)
        self._worker.flash.connect(self._on_flash)
        self._worker.focus.connect(self._on_focus)
        self._worker.eeg_stream.connect(self._on_eeg_stream)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_finished)
        # A1 hybrid input: blink-driven backspace.
        self._worker.blink_detected.connect(self._on_blink_detected)

        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)

    def start(self) -> None:
        """
        What: Start hook.
        Does: Starts background execution and initializes user-facing state.
        Why: Consistent startup behavior is critical for deterministic demos/live sessions.
        """
        if self._thread.isRunning():
            return
        if hasattr(self.gui, "start_button"):
            try:
                self.gui.start_button.setEnabled(False)
            except Exception:
                pass
        self.gui.update_typed_text("")
        self.gui.update_llm_sentence_history("")
        self.gui.clear_eeg_stream()
        self.gui.clear_focus_symbols()
        self.gui.update_word_predictions([], flash_index=-1)
        self.gui.status_label.setText("Starting live Cyton session...")
        self._thread.start()

    def stop(self) -> None:
        """
        What: Stop hook.
        Does: Requests graceful shutdown of timers, threads, and hardware streams.
        Why: Clean shutdown prevents resource leaks and stale device sessions.
        """
        self._worker.stop()
        if self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(2500)

    @pyqtSlot(str)
    def _on_status(self, msg: str) -> None:
        """
        What: Qt slot `_on_status`.
        Does: Handles an async callback and synchronizes UI/controller state.
        Why: Dedicated slots keep cross-thread signal handling safe and traceable.
        """
        self.gui.status_label.setText(str(msg))

    @pyqtSlot(str)
    def _on_typed(self, txt: str) -> None:
        """
        What: Qt slot `_on_typed`.
        Does: Handles an async callback and synchronizes UI/controller state.
        Why: Dedicated slots keep cross-thread signal handling safe and traceable.
        """
        self.gui.update_typed_text(str(txt))

    @pyqtSlot(str)
    def _on_sentence(self, txt: str) -> None:
        """
        What: Qt slot `_on_sentence`.
        Does: Handles an async callback and synchronizes UI/controller state.
        Why: Dedicated slots keep cross-thread signal handling safe and traceable.
        """
        self.gui.update_llm_sentence_history(str(txt))

    @pyqtSlot(object)
    def _on_word_predictions(self, payload: object) -> None:
        """
        What: Qt slot `_on_word_predictions`.
        Does: Handles an async callback and synchronizes UI/controller state.
        Why: Dedicated slots keep cross-thread signal handling safe and traceable.
        """
        words: List[str] = []
        flash_idx: int | List[int] = -1
        if isinstance(payload, tuple) and len(payload) == 2:
            left, right = payload
            if isinstance(left, list):
                words = [str(w) for w in left]
            if isinstance(right, (list, tuple, set)):
                flash_idx = [int(v) for v in right if str(v).strip() != ""]
            else:
                try:
                    flash_idx = int(right)
                except Exception:
                    flash_idx = -1
        self.gui.update_word_predictions(words, flash_index=flash_idx)

    @pyqtSlot(object)
    def _on_flash(self, idx: object) -> None:
        """
        What: Qt slot `_on_flash`.
        Does: Handles an async callback and synchronizes UI/controller state.
        Why: Dedicated slots keep cross-thread signal handling safe and traceable.
        """
        if isinstance(idx, (list, tuple, set)):
            sel = [int(v) for v in idx if str(v).strip() != ""]
            if not sel:
                self.gui.clear_flash()
                return
            self.gui.flash_pattern(sel)
            return
        i = int(idx)
        if i < 0:
            self.gui.clear_flash()
            return
        self.gui.flash_pattern([i])

    @pyqtSlot(object)
    def _on_focus(self, idx: object) -> None:
        """
        What: Qt slot `_on_focus`.
        Does: Applies calibration focus highlighting for one or more symbols.
        Why: Focus color helps users locate calibration targets quickly.
        """
        if isinstance(idx, (list, tuple, set)):
            sel = [int(v) for v in idx if str(v).strip() != ""]
            if not sel:
                self.gui.clear_focus_symbols()
                return
            self.gui.set_focus_symbols(sel)
            return
        i = int(idx)
        if i < 0:
            self.gui.clear_focus_symbols()
            return
        self.gui.set_focus_symbols([i])

    @pyqtSlot(object)
    def _on_eeg_stream(self, payload: object) -> None:
        """
        What: Qt slot `_on_eeg_stream`.
        Does: Pushes the latest baseline-corrected EEG epoch into the GUI waveform panel.
        Why: Real-time visualization helps verify that P300 evidence is actually being read.
        """
        if payload is None:
            self.gui.clear_eeg_stream()
            return
        if isinstance(payload, (list, tuple, np.ndarray)):
            seq = list(payload)
            if len(seq) == 0:
                self.gui.clear_eeg_stream()
            else:
                self.gui.update_eeg_stream(seq, append=True)

    @pyqtSlot(str)
    def _on_failed(self, msg: str) -> None:
        """
        What: Qt slot `_on_failed`.
        Does: Handles an async callback and synchronizes UI/controller state.
        Why: Dedicated slots keep cross-thread signal handling safe and traceable.
        """
        self.gui.update_llm_sentence_history(str(msg))
        self.gui.update_word_predictions([], flash_index=[])
        self.gui.clear_eeg_stream()
        self.gui.clear_flash()
        self.gui.clear_focus_symbols()
        self.gui.status_label.setText("Live reading failed")
        print(msg, flush=True)

    @pyqtSlot()
    def _on_finished(self) -> None:
        """
        What: Qt slot `_on_finished`.
        Does: Handles an async callback and synchronizes UI/controller state.
        Why: Dedicated slots keep cross-thread signal handling safe and traceable.
        """
        self.gui.clear_flash()
        self.gui.clear_focus_symbols()
        self.gui.status_label.setText("Live session finished")

    @pyqtSlot()
    def _on_blink_detected(self) -> None:
        """A1 hybrid input — handle a confirmed blink event.

        What: Qt slot fired by the worker's blink-detection thread.
        Does: Removes the last character from the worker's typed text and
              broadcasts the update to the GUI. Defers the action to the
              worker thread so that `_typed_text` mutations stay in one
              place; we send a status note so the user can confirm the
              blink action triggered.
        Why:  Outline objective A1 calls for blink detection as a
              "secondary control layer". Backspace is the most useful and
              recoverable action: an accidental blink simply re-flashes
              the same character, with no risk of advancing into incorrect
              state.
        """
        action = str(getattr(self.cfg, "blink_action", "backspace") or "backspace")
        if action != "backspace":
            return
        # Mutate worker-side typed text on the worker thread by emitting an
        # internal status callback. The CytonLiveWorker exposes typed text
        # via self._typed_text; we update through the worker's existing
        # backspace path by setting the typed string directly and emitting
        # the canonical typed signal so the GUI updates.
        try:
            current = getattr(self._worker, "_typed_text", "") or ""
            if not current:
                return
            new_text = current[:-1]
            self._worker._typed_text = new_text  # type: ignore[attr-defined]
            self._worker.typed.emit(new_text)
            self.gui.status_label.setText(
                f"Blink → backspace (total blinks: "
                f"{getattr(self._worker, '_blink_total', 0)})"
            )
        except Exception:
            # Defensive — any failure in the optional hybrid path must not
            # destabilise the speller. Errors surface only via the status bar.
            self.gui.status_label.setText("Blink detected (action failed)")


def _probe_cyton_connection(cfg: LiveCytonConfig) -> Tuple[bool, str]:
    """
    What: Connection probe helper `_probe_cyton_connection`.
    Does: Attempts a short BrainFlow session prepare/release cycle to verify headset reachability.
    Why: Early connection probing avoids launching a live session that will immediately fail.
    """
    if BoardShim is None or BrainFlowInputParams is None:
        return (
            False,
            "BrainFlow is not installed. Install with: pip install brainflow "
            f"(import error: {_BRAINFLOW_IMPORT_ERROR})",
        )

    board = None
    try:
        params = _build_brainflow_params(cfg)
        board = BoardShim(int(cfg.board_id), params)
        board.prepare_session()
        endpoint = ""
        if getattr(params, "serial_port", ""):
            endpoint = f"serial={params.serial_port}"
        elif getattr(params, "mac_address", ""):
            endpoint = f"mac={params.mac_address}"
        else:
            endpoint = "endpoint=auto"
        return (
            True,
            f"Headset detected ({endpoint}, board_id={cfg.board_id}). "
            "Press Start to begin live decoding.",
        )
    except Exception as exc:
        mode = str(getattr(cfg, "connection_mode", "serial")).strip().lower()
        return (
            False,
            f"Headset not detected (mode={mode}, board_id={cfg.board_id}). "
            f"Check power/dongle/port/BLE MAC and retry. Error: {exc}",
        )
    finally:
        if board is not None:
            try:
                board.release_session()
            except Exception:
                pass


class CytonStartupDialog(QDialog):
    """
    What: Startup dialog `CytonStartupDialog`.
    Does: Shows headset connection state and exposes explicit `Check` + `Start` actions.
    Why: A gated startup screen prevents accidental auto-start when hardware is not connected.
    """

    def __init__(self, cfg: LiveCytonConfig, parent: Optional[object] = None) -> None:
        """
        What: Initializer for `CytonStartupDialog`.
        Does: Builds the startup UI and performs an initial headset probe.
        Why: Running a check immediately gives the user clear preflight feedback.
        """
        super().__init__(parent)
        self.cfg = cfg
        self._is_ready = False

        self.setWindowTitle("P300 BCI Speller - Headset Check")
        self.setMinimumWidth(560)

        root = QVBoxLayout(self)
        title = QLabel("Initialise Live Cyton Session")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        root.addWidget(title)

        info = QLabel(
            f"Connection mode: {cfg.connection_mode}\n"
            f"Serial port: {cfg.serial_port or '(auto)'}\n"
            f"BLE MAC: {cfg.mac_address or '(not set)'}\n"
            f"EEG channels: {cfg.eeg_channels_csv or '(device default)'}\n"
            f"Electrode map: {cfg.electrode_map_csv or '(auto Cz/Pz/A1/Fz from detected channels)'}\n"
            f"Dataset model: {'enabled' if cfg.use_dataset_model else 'disabled'}\n"
            f"Model artifact: {cfg.model_artifact_path or '(default cb_live_base_model.pkl)'}\n"
            f"Board ID: {cfg.board_id}\n\n"
            "Press Check Connection to verify the headset before starting."
        )
        info.setWordWrap(True)
        root.addWidget(info)

        self._status_label = QLabel("Checking headset connection...")
        self._status_label.setWordWrap(True)
        root.addWidget(self._status_label)

        btn_row = QHBoxLayout()
        self._check_btn = QPushButton("Check Connection")
        self._start_btn = QPushButton("Start")
        self._start_btn.setEnabled(False)
        cancel_btn = QPushButton("Cancel")

        btn_row.addWidget(self._check_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._start_btn)
        root.addLayout(btn_row)

        self._check_btn.clicked.connect(self._check_connection)  # type: ignore[arg-type]
        self._start_btn.clicked.connect(self._start_clicked)  # type: ignore[arg-type]
        cancel_btn.clicked.connect(self.reject)  # type: ignore[arg-type]

        self._check_connection()

    @pyqtSlot()
    def _check_connection(self) -> None:
        """
        What: Check handler `_check_connection`.
        Does: Runs a connection probe and updates UI state, including Start-button enablement.
        Why: The user needs a deterministic preflight signal before launching decoding.
        """
        self._start_btn.setEnabled(False)
        self._status_label.setText("Checking headset connection...")
        QApplication.processEvents()
        ok, msg = _probe_cyton_connection(self.cfg)
        self._is_ready = bool(ok)
        self._status_label.setText(msg)
        self._start_btn.setEnabled(bool(ok))

    @pyqtSlot()
    def _start_clicked(self) -> None:
        """
        What: Start handler `_start_clicked`.
        Does: Accepts the dialog only when a successful probe has been completed.
        Why: This prevents starting the worker when the headset is known to be unavailable.
        """
        if not self._is_ready:
            self._status_label.setText("Headset not ready. Run Check Connection first.")
            return
        self.accept()


def _parse_args() -> argparse.Namespace:
    """
    What: Entry-point helper `_parse_args`.
    Does: Handles startup argument parsing, app wiring, and process exit semantics.
    Why: Centralized entry points make local runs and debugging repeatable.
    """
    p = argparse.ArgumentParser(description="Live CB P300 GUI with OpenBCI Cyton (BrainFlow)")
    default_board = 0
    if BoardIds is not None:
        try:
            default_board = int(BoardIds.CYTON_BOARD.value)
        except Exception:
            default_board = 0

    p.add_argument(
        "--base-model-path",
        type=str,
        default=str((Path(__file__).resolve().parent / "cb_live_base_model.pkl")),
        help="Path to load the dataset model artifact for live scoring.",
    )
    p.add_argument(
        "--no-dataset-model",
        action="store_true",
        help="Disable dataset-model scoring and use amplitude-only online scoring.",
    )
    p.add_argument(
        "--connection-mode",
        type=str,
        default=os.getenv("CB_CONNECTION_MODE", "bluetooth").strip().lower(),
        choices=["serial", "bluetooth", "auto"],
        help="serial: use serial port; bluetooth: use BLE MAC / BT serial; auto: infer from provided fields.",
    )
    p.add_argument("--serial-port", type=str, default=os.getenv("CB_CYTON_PORT", "").strip())
    p.add_argument("--mac-address", type=str, default=os.getenv("CB_BLE_MAC", "").strip())
    p.add_argument(
        "--eeg-channels",
        type=str,
        default=os.getenv("CB_EEG_CHANNELS", "").strip(),
        help="Optional comma-separated BrainFlow EEG channel IDs to use (e.g. '1,2,3,4').",
    )
    p.add_argument(
        "--electrode-map",
        type=str,
        default=os.getenv("CB_ELECTRODE_MAP", "").strip(),
        help="Optional role map: 'Cz:7,Pz:8,A1:6,Fz:5'. Used when --eeg-channels is not set.",
    )
    p.add_argument(
        "--show-all-symbols",
        action="store_true",
        help="Disable UI masking and show all 72 matrix labels.",
    )
    p.add_argument(
        "--flash-mode",
        type=str,
        default=os.getenv("CB_FLASH_MODE", "color").strip().lower(),
        choices=["color", "camera"],
        help="Flash rendering mode for matrix cells.",
    )
    p.add_argument(
        "--camera-index",
        type=int,
        default=int(os.getenv("CB_CAMERA_INDEX", "0")),
        help="Camera device index for flash-mode=camera.",
    )
    p.add_argument(
        "--camera-fps",
        type=float,
        default=float(os.getenv("CB_CAMERA_FPS", "15")),
        help="Camera refresh rate used for flash-mode=camera.",
    )
    p.add_argument("--board-id", type=int, default=default_board)
    p.add_argument("--dictionary-path", type=str, default="")
    p.add_argument("--warmup-s", type=float, default=float(LiveCytonConfig.warmup_s))
    p.add_argument("--rounds-per-char", type=int, default=int(LiveCytonConfig.rounds_per_char))
    p.add_argument("--flash-on-ms", type=int, default=int(LiveCytonConfig.flash_on_ms))
    p.add_argument("--inter-flash-ms", type=int, default=int(LiveCytonConfig.inter_flash_ms))
    p.add_argument("--response-wait-ms", type=int, default=int(LiveCytonConfig.response_wait_ms))
    p.add_argument("--baseline-ms", type=int, default=int(LiveCytonConfig.baseline_ms))
    p.add_argument("--p300-start-ms", type=int, default=int(LiveCytonConfig.p300_start_ms))
    p.add_argument("--p300-end-ms", type=int, default=int(LiveCytonConfig.p300_end_ms))
    p.add_argument("--max-chars", type=int, default=0, help="0 means run until window close.")
    p.add_argument("--no-calibration", action="store_true")
    p.add_argument("--calibration-targets", type=int, default=int(LiveCytonConfig.calibration_targets))
    p.add_argument("--calibration-rounds", type=int, default=int(LiveCytonConfig.calibration_rounds))
    p.add_argument("--calibration-focus-ms", type=int, default=int(LiveCytonConfig.calibration_focus_ms))
    p.add_argument("--calibration-nt-quantile", type=float, default=float(LiveCytonConfig.calibration_nt_quantile))
    p.add_argument(
        "--decision-threshold",
        type=float,
        default=float(LiveCytonConfig.decision_threshold),
        help="Minimum posterior required to commit a decoded symbol/word.",
    )
    p.add_argument(
        "--min-groups-per-char",
        type=int,
        default=int(LiveCytonConfig.min_groups_per_char),
        help="Minimum grouped flashes before any commit is allowed.",
    )
    p.add_argument(
        "--flash-group-size",
        type=int,
        default=int(LiveCytonConfig.flash_group_size),
        help="Number of concurrently flashed items (symbols + word slots) per event.",
    )
    p.add_argument(
        "--probability-smoothing",
        type=float,
        default=float(LiveCytonConfig.probability_smoothing),
        help="Bayesian posterior smoothing factor in [0, 1].",
    )
    p.add_argument(
        "--selection-mode",
        type=str,
        default="symbol_word",
        choices=["symbol_only", "symbol_word"],
        help="symbol_only: decode characters only; symbol_word: include predictive words as selectable stimuli.",
    )
    p.add_argument("--word-flash-ratio", type=float, default=0.35)
    p.add_argument("--word-commit-threshold", type=float, default=0.20)
    p.add_argument("--word-commit-margin", type=float, default=0.08)
    p.add_argument("--no-auto-space-after-word", action="store_true")
    p.add_argument("--space-cooldown-s", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-adaptive-pool", action="store_true")
    p.add_argument("--min-pool-size", type=int, default=18)
    p.add_argument("--exploration-symbols", type=int, default=6)
    p.add_argument(
        "--strict-electrode-map",
        dest="strict_electrode_map",
        action="store_true",
        help="Require resolved Cz/Pz channels; fail fast if role mapping is incomplete.",
    )
    p.add_argument(
        "--auto-electrode-map",
        dest="strict_electrode_map",
        action="store_false",
        help="Allow fallback channel-role mapping when explicit Cz/Pz mapping is unavailable.",
    )
    p.set_defaults(strict_electrode_map=bool(LiveCytonConfig.strict_electrode_map))
    p.add_argument("--mains-hz", type=float, default=float(LiveCytonConfig.mains_hz))
    p.add_argument(
        "--disable-flash-notch",
        action="store_true",
        help="Disable adaptive notch at flash frequency and first harmonic.",
    )
    p.add_argument("--filter-band-low-hz", type=float, default=float(LiveCytonConfig.filter_band_low_hz))
    p.add_argument("--filter-band-high-hz", type=float, default=float(LiveCytonConfig.filter_band_high_hz))
    return p.parse_args()


def main() -> int:
    """
    What: Entry-point helper `main`.
    Does: Handles startup argument parsing, app wiring, and process exit semantics.
    Why: Centralized entry points make local runs and debugging repeatable.
    """
    args = _parse_args()
    # Apply hard-coded defaults ONLY when the user did not provide a value.
    # The previous behavior silently overwrote the CLI, which locked the script
    # to one specific machine's USB dongle path.
    if not str(getattr(args, "connection_mode", "") or "").strip():
        args.connection_mode = str(HARDCODED_CONNECTION_MODE)
    if not str(getattr(args, "serial_port", "") or "").strip():
        args.serial_port = str(HARDCODED_SERIAL_PORT)
    # Force flash_mode to the hardcoded camera setting regardless of what the
    # startup dialog provides — the user has standardised on camera flashes
    # (visible LED-style flashes for each character group) for the pilot, and
    # screen-overlay flashes have a different visual response signature.
    args.flash_mode = str(HARDCODED_FLASH_MODE)
    if getattr(args, "camera_index", None) is None:
        args.camera_index = int(HARDCODED_CAMERA_INDEX)
    if getattr(args, "camera_fps", None) in (None, 0, 0.0):
        args.camera_fps = float(HARDCODED_CAMERA_FPS)
    if not str(getattr(args, "base_model_path", "") or "").strip():
        args.base_model_path = str(HARDCODED_MODEL_ARTIFACT_PATH)
    if not str(getattr(args, "electrode_map", "") or "").strip():
        args.electrode_map = str(HARDCODED_ELECTRODE_MAP)
    # Keep MAC empty when forcing serial mode to avoid ambiguity in startup logs.
    if str(args.connection_mode).strip().lower() == "serial":
        args.mac_address = ""

    print(
        "[startup] connection_mode="
        f"{args.connection_mode} | serial_port={args.serial_port} | "
        f"flash_mode={args.flash_mode} | camera_index={args.camera_index} | camera_fps={args.camera_fps}",
        flush=True,
    )

    cfg = LiveCytonConfig(
        serial_port=str(args.serial_port),
        board_id=int(args.board_id),
        use_dataset_model=not bool(args.no_dataset_model),
        model_artifact_path=str(args.base_model_path or ""),
        connection_mode=str(args.connection_mode).strip().lower(),
        mac_address=str(args.mac_address).strip(),
        eeg_channels_csv=str(args.eeg_channels).strip(),
        electrode_map_csv=str(args.electrode_map).strip(),
        dictionary_path=str(args.dictionary_path or ""),
        warmup_s=float(args.warmup_s),
        rounds_per_char=max(1, int(args.rounds_per_char)),
        flash_on_ms=max(20, int(args.flash_on_ms)),
        inter_flash_ms=max(0, int(args.inter_flash_ms)),
        response_wait_ms=max(120, int(args.response_wait_ms)),
        baseline_ms=max(20, int(args.baseline_ms)),
        p300_start_ms=max(80, int(args.p300_start_ms)),
        p300_end_ms=max(120, int(args.p300_end_ms)),
        max_chars=max(0, int(args.max_chars)),
        calibration_enabled=not bool(args.no_calibration),
        calibration_targets=max(2, int(args.calibration_targets)),
        calibration_rounds=max(1, int(args.calibration_rounds)),
        calibration_focus_ms=max(200, int(args.calibration_focus_ms)),
        calibration_nt_quantile=float(np.clip(float(args.calibration_nt_quantile), 0.50, 0.995)),
        decision_threshold=float(np.clip(float(args.decision_threshold), 0.50, 0.999)),
        min_groups_per_char=max(1, int(args.min_groups_per_char)),
        flash_group_size=max(2, int(args.flash_group_size)),
        probability_smoothing=float(np.clip(float(args.probability_smoothing), 0.0, 1.0)),
        selection_mode=str(args.selection_mode).strip().lower(),
        word_flash_ratio=float(np.clip(float(args.word_flash_ratio), 0.0, 1.0)),
        word_commit_threshold=float(args.word_commit_threshold),
        word_commit_margin=float(args.word_commit_margin),
        auto_space_after_word=not bool(args.no_auto_space_after_word),
        space_cooldown_s=max(0.0, float(args.space_cooldown_s)),
        adaptive_pool=not bool(args.no_adaptive_pool),
        min_pool_size=max(9, int(args.min_pool_size)),
        exploration_symbols=max(0, int(args.exploration_symbols)),
        strict_electrode_map=bool(args.strict_electrode_map),
        mains_hz=max(0.0, float(args.mains_hz)),
        flash_notch_enabled=not bool(args.disable_flash_notch),
        filter_band_low_hz=max(0.1, float(args.filter_band_low_hz)),
        filter_band_high_hz=max(1.0, float(args.filter_band_high_hz)),
        random_seed=int(args.seed),
    )
    if cfg.p300_end_ms <= cfg.p300_start_ms:
        print("Invalid P300 window: --p300-end-ms must be > --p300-start-ms", flush=True)
        return 2
    if cfg.filter_band_high_hz <= cfg.filter_band_low_hz:
        print("Invalid filter band: --filter-band-high-hz must be > --filter-band-low-hz", flush=True)
        return 2

    if cfg.connection_mode == "serial" and (not cfg.serial_port.strip()):
        print(
            "Serial mode requires --serial-port (or CB_CYTON_PORT).\n"
            "Use --connection-mode bluetooth with --mac-address for BLE-capable boards.",
            flush=True,
        )
        return 2

    app = QApplication.instance() or QApplication([])
    startup = CytonStartupDialog(cfg=cfg)
    if startup.exec() != QDialog.DialogCode.Accepted:
        return 0

    if bool(args.show_all_symbols):
        gui_labels = list(DEFAULT_CHAR_LABELS)
        gui_rows, gui_cols = 8, 9
        masked_tokens: Sequence[str] = []
    else:
        gui_labels = [tok for tok in DEFAULT_CHAR_LABELS if is_user_facing_symbol(tok)]
        # 48 visible symbols + 8 embedded dynamic word slots.
        gui_rows, gui_cols = 7, 8
        masked_tokens = []
    gui = P300SpellerGUI(
        char_labels=gui_labels,
        n_rows=gui_rows,
        n_cols=gui_cols,
        masked_tokens=masked_tokens,
        masked_placeholder="",
    )
    if str(args.flash_mode).strip().lower() == "camera":
        ok, msg = gui.enable_camera_flash(camera_index=int(args.camera_index), fps=float(args.camera_fps))
        if not ok:
            print(f"[flash-mode] ERROR: {msg}", flush=True)
            print(
                "[flash-mode] Camera mode is required by configuration. "
                "Install OpenCV and ensure camera permission is granted, then retry.",
                flush=True,
            )
            return 2
        else:
            print(f"[flash-mode] {msg}", flush=True)
            gui.status_label.setText("Camera flash mode active.")
    else:
        gui.disable_camera_flash()

    controller = LiveCytonController(gui, cfg)
    gui._live_controller = controller  # type: ignore[attr-defined]
    app.aboutToQuit.connect(controller.stop)
    if hasattr(gui, "start_button"):
        gui.start_button.clicked.connect(controller.start)  # type: ignore[arg-type]
    gui.show()
    gui.status_label.setText("Ready. Press Start Session.")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
