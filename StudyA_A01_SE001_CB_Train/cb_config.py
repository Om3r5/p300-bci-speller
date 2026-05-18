"""Global configuration for the P300 checkerboard (CB) speller pipeline.

This module centralizes data paths, file selection, EEG/epoch settings,
feature windows, model/decoder grids, cross-validation strategy, and
upgrade flags so pipeline scripts can import one source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


# -----------------------------------------------------------------------------
# Paths and files
# -----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
# Training EDFs (CB_Train*.edf, one folder per subject's five training sessions).
TRAIN_DATA_DIR = ROOT_DIR / "EDF"
# Held-out test EDFs (CB_Test*.edf) used for final test-set evaluation.
TEST_DATA_DIR = ROOT_DIR / "EDF test"
# Default data directory: the training folder. Switch at runtime via
# ``cb_evaluate_offline.py``'s RUN CONFIG or the ``CB_DATA_DIR`` env var.
DATA_DIR = TRAIN_DATA_DIR
EDF_PATTERN = "A_01_SE001_CB_Train*.edf"
EDF_FILENAMES: Tuple[str, ...] = (
    "A_01_SE001_CB_Train01.edf",
    "A_01_SE001_CB_Train02.edf",
    "A_01_SE001_CB_Train03.edf",
    "A_01_SE001_CB_Train04.edf",
    "A_01_SE001_CB_Train05.edf",
)


# -----------------------------------------------------------------------------
# Core signal settings
# -----------------------------------------------------------------------------
EEG_CHANNELS: Tuple[str, ...] = ("EEG_Pz", "EEG_Cz", "EEG_POz", "EEG_Oz")
EXPECTED_FS_HZ = 256.0

EPOCH_TMIN_S = -0.20
EPOCH_TMAX_S = 0.80

FEATURE_WINDOWS_S: Tuple[Tuple[float, float], ...] = (
    (0.20, 0.30),
    (0.30, 0.40),
    (0.40, 0.50),
    (0.50, 0.60),
)


# -----------------------------------------------------------------------------
# xDAWN / model options
# -----------------------------------------------------------------------------
USE_XDAWN = True
XDAWN_COMPONENTS = (1, 2, 3)
XDAWN_COMPONENTS_FAST = (1, 2)

# LDA shrinkage options used in the Python pipeline.
LDA_SHRINKAGE_GRID = (0.0, 0.02, 0.05, 0.10, 0.20, "auto")
LDA_SHRINKAGE_GRID_FAST = (0.0, 0.05, 0.10, "auto")

# Optional gamma/regularization grids for decoder/model experiments.
GAMMA_GRID = (0.00, 0.02, 0.05, 0.10, 0.20)
REGULARIZATION_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
LOGREG_C_GRID = (0.25, 0.5, 1.0, 1.5, 2.0)
DECODE_INCLUDE_ADVANCED = True
DECODE_INCLUDE_RANKER = False


# -----------------------------------------------------------------------------
# Cross-validation / evaluation
# -----------------------------------------------------------------------------
OUTER_CV_STRATEGY = "LOSO"
INNER_CV_STRATEGY = "LOSO"
TOP_K = 5
RANDOM_SEED = 42
CV_FAST = False
CV_MAX_MODELS = 0
CV_ADAPTIVE_SHORTLIST = True
CV_ADAPTIVE_START_FOLD = 1
CV_SHORTLIST_MODELS = 10
CV_SHORTLIST_DECODES = 10


# -----------------------------------------------------------------------------
# Upgrade flags
# -----------------------------------------------------------------------------
ENABLE_ARTIFACT_REJECTION = True
ENABLE_LATENCY_ALIGNMENT = True
ENABLE_EXPERIMENTAL_DECODE = True
ENABLE_ADVANCED_CALIBRATION = True
ENABLE_AUTO_FALLBACK = True
ENABLE_ENSEMBLE = True

# Guardrails for preprocessing upgrades.
LATENCY_MAX_ABS_SHIFT_SAMPLES = 12
ARTIFACT_MIN_KEEP_RATIO = 0.80


# -----------------------------------------------------------------------------
# Structured config object
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class DataConfig:
    """
    What: Configuration container `DataConfig`.
    Does: Stores tunable parameters for data loading, model fitting, and runtime behavior.
    Why: Central configuration avoids hard-coded values and keeps experiments reproducible.
    """
    root_dir: Path = ROOT_DIR
    data_dir: Path = DATA_DIR
    edf_pattern: str = EDF_PATTERN
    edf_filenames: Tuple[str, ...] = EDF_FILENAMES


@dataclass(frozen=True)
class SignalConfig:
    """
    What: Configuration container `SignalConfig`.
    Does: Stores tunable parameters for data loading, model fitting, and runtime behavior.
    Why: Central configuration avoids hard-coded values and keeps experiments reproducible.
    """
    eeg_channels: Tuple[str, ...] = EEG_CHANNELS
    expected_fs_hz: float = EXPECTED_FS_HZ
    epoch_tmin_s: float = EPOCH_TMIN_S
    epoch_tmax_s: float = EPOCH_TMAX_S
    feature_windows_s: Tuple[Tuple[float, float], ...] = FEATURE_WINDOWS_S


@dataclass(frozen=True)
class XDawnConfig:
    """
    What: Configuration container `XDawnConfig`.
    Does: Stores tunable parameters for data loading, model fitting, and runtime behavior.
    Why: Central configuration avoids hard-coded values and keeps experiments reproducible.
    """
    enabled: bool = USE_XDAWN
    n_components: Tuple[int, ...] = XDAWN_COMPONENTS
    n_components_fast: Tuple[int, ...] = XDAWN_COMPONENTS_FAST


@dataclass(frozen=True)
class DecoderConfig:
    """
    What: Configuration container `DecoderConfig`.
    Does: Stores tunable parameters for data loading, model fitting, and runtime behavior.
    Why: Central configuration avoids hard-coded values and keeps experiments reproducible.
    """
    top_k: int = TOP_K
    lda_shrinkage_grid: Tuple[object, ...] = LDA_SHRINKAGE_GRID
    lda_shrinkage_grid_fast: Tuple[object, ...] = LDA_SHRINKAGE_GRID_FAST
    gamma_grid: Tuple[float, ...] = GAMMA_GRID
    regularization_grid: Tuple[float, ...] = REGULARIZATION_GRID
    logreg_c_grid: Tuple[float, ...] = LOGREG_C_GRID
    include_advanced_decode: bool = DECODE_INCLUDE_ADVANCED
    include_ranker_decode: bool = DECODE_INCLUDE_RANKER


@dataclass(frozen=True)
class CVConfig:
    """
    What: Configuration container `CVConfig`.
    Does: Stores tunable parameters for data loading, model fitting, and runtime behavior.
    Why: Central configuration avoids hard-coded values and keeps experiments reproducible.
    """
    outer_strategy: str = OUTER_CV_STRATEGY
    inner_strategy: str = INNER_CV_STRATEGY
    random_seed: int = RANDOM_SEED
    fast: bool = CV_FAST
    max_models: int = CV_MAX_MODELS
    adaptive_shortlist: bool = CV_ADAPTIVE_SHORTLIST
    adaptive_start_fold: int = CV_ADAPTIVE_START_FOLD
    shortlist_models: int = CV_SHORTLIST_MODELS
    shortlist_decodes: int = CV_SHORTLIST_DECODES


@dataclass(frozen=True)
class UpgradeConfig:
    """
    What: Configuration container `UpgradeConfig`.
    Does: Stores tunable parameters for data loading, model fitting, and runtime behavior.
    Why: Central configuration avoids hard-coded values and keeps experiments reproducible.
    """
    artifact_rejection: bool = ENABLE_ARTIFACT_REJECTION
    latency_alignment: bool = ENABLE_LATENCY_ALIGNMENT
    experimental_decode: bool = ENABLE_EXPERIMENTAL_DECODE
    advanced_calibration: bool = ENABLE_ADVANCED_CALIBRATION
    auto_fallback: bool = ENABLE_AUTO_FALLBACK
    ensemble: bool = ENABLE_ENSEMBLE
    latency_max_abs_shift_samples: int = LATENCY_MAX_ABS_SHIFT_SAMPLES
    artifact_min_keep_ratio: float = ARTIFACT_MIN_KEEP_RATIO


@dataclass(frozen=True)
class CBConfig:
    """
    What: Configuration container `CBConfig`.
    Does: Stores tunable parameters for data loading, model fitting, and runtime behavior.
    Why: Central configuration avoids hard-coded values and keeps experiments reproducible.
    """
    data: DataConfig = field(default_factory=DataConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    xdawn: XDawnConfig = field(default_factory=XDawnConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    upgrades: UpgradeConfig = field(default_factory=UpgradeConfig)


CONFIG = CBConfig()


__all__ = [
    "ROOT_DIR",
    "DATA_DIR",
    "TRAIN_DATA_DIR",
    "TEST_DATA_DIR",
    "EDF_PATTERN",
    "EDF_FILENAMES",
    "EEG_CHANNELS",
    "EXPECTED_FS_HZ",
    "EPOCH_TMIN_S",
    "EPOCH_TMAX_S",
    "FEATURE_WINDOWS_S",
    "USE_XDAWN",
    "XDAWN_COMPONENTS",
    "XDAWN_COMPONENTS_FAST",
    "LDA_SHRINKAGE_GRID",
    "LDA_SHRINKAGE_GRID_FAST",
    "GAMMA_GRID",
    "REGULARIZATION_GRID",
    "LOGREG_C_GRID",
    "DECODE_INCLUDE_ADVANCED",
    "DECODE_INCLUDE_RANKER",
    "OUTER_CV_STRATEGY",
    "INNER_CV_STRATEGY",
    "TOP_K",
    "RANDOM_SEED",
    "CV_FAST",
    "CV_MAX_MODELS",
    "CV_ADAPTIVE_SHORTLIST",
    "CV_ADAPTIVE_START_FOLD",
    "CV_SHORTLIST_MODELS",
    "CV_SHORTLIST_DECODES",
    "ENABLE_ARTIFACT_REJECTION",
    "ENABLE_LATENCY_ALIGNMENT",
    "ENABLE_EXPERIMENTAL_DECODE",
    "ENABLE_ADVANCED_CALIBRATION",
    "ENABLE_AUTO_FALLBACK",
    "ENABLE_ENSEMBLE",
    "LATENCY_MAX_ABS_SHIFT_SAMPLES",
    "ARTIFACT_MIN_KEEP_RATIO",
    "DataConfig",
    "SignalConfig",
    "XDawnConfig",
    "DecoderConfig",
    "CVConfig",
    "UpgradeConfig",
    "CBConfig",
    "CONFIG",
]
