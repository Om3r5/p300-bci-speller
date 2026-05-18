"""PyQt6 user interface for the P300 checkerboard speller.

What this module does
---------------------
Implements the on-screen speller widget: a grid of character cells,
a checkerboard flash scheduler (with optional camera-flash stimulus
mode that overlays a face image on each flashed cell), a "Live
Typing" panel that mirrors the accumulating decoded text, and a
phase/status display for calibration vs typing modes. Exposes a
``P300SpellerGUI`` class plus a small set of helper utilities
(default character labels, symbol-vs-text classification) that the
live runner instantiates.

Why it exists
-------------
The decoding pipeline produces character predictions; the speller is
useless without a UI that (a) presents the flashing matrix, (b) shows
the user what has been typed so far, and (c) reports per-phase
instructions during calibration. Keeping the UI in its own module
means the same widget can be driven by different acquisition back-
ends (BrainFlow live runner, replay-from-EDF demo, synthetic-data
smoke test) without duplicating Qt boilerplate.

Scope
-----
UI-only. Imports no decoding, classifier, or BCI primitives. The
caller is responsible for the EEG → posterior → character chain and
calls back into the GUI to update flashes and emit typed text.

How it fits in the pipeline
---------------------------
Imported by ``cb_live_cyton_gui`` (and any other live or replay
runner) for the on-screen surface. Uses OpenCV (``cv2``) when
available for the camera-flash texture mode but gracefully falls back
to a plain-text flash if OpenCV is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import site
import time
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import cv2  # type: ignore[import]
except Exception:
    cv2 = None


def _bootstrap_qt_plugin_env() -> None:
    """Ensure Qt can locate the macOS platform plugin before PyQt import."""
    if os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH"):
        return

    site_dirs: List[str] = []
    try:
        site_dirs.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if isinstance(user_site, str):
            site_dirs.append(user_site)
    except Exception:
        pass

    candidates: List[Path] = []
    for sdir in site_dirs:
        root = Path(sdir)
        candidates.append(root / "PyQt6" / "Qt6" / "plugins" / "platforms")
        candidates.append(root / "PyQt5" / "Qt" / "plugins" / "platforms")

    for p in candidates:
        if p.exists():
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(p)
            os.environ.setdefault("QT_PLUGIN_PATH", str(p.parent))
            os.environ.setdefault("QT_QPA_PLATFORM", "cocoa")
            return


_bootstrap_qt_plugin_env()

from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
        QApplication,
        QFrame,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPlainTextEdit,
        QPushButton,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )

ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter


# Exact channel-token order observed in this CB dataset (72 symbols).
DEFAULT_CHAR_LABELS: List[str] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "J", "K", "L", "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z", "Sp",
    "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "0", "Prd", "Ret", "Bs", "?", ",", ";", "\\", "/",
    "+", "-", "Alt", "Ctrl", "=", "Del", "Home", "UpAw", "End",
    "PgUp", "Shft", "Save", "'", "F2", "LfAw", "DnAw", "RtAw", "PgDn",
    "Pause", "Caps", "F5", "Tab", "EC", "Esc", "email", "!", "Sleep",
]


def is_user_facing_symbol(token: str) -> bool:
    """
    What: Helper `is_user_facing_symbol`.
    Does: Classifies whether a matrix token should be shown to the user in compact masked mode.
    Why: Live usage should emphasize spelling symbols (letters/digits/punctuation) over keyboard controls.
    """
    tok = str(token).strip()
    if not tok:
        return False
    if len(tok) == 1 and (tok.isalpha() or tok.isdigit()):
        return True
    punctuation_tokens = {"Sp", "Prd", "?", ",", ";", "\\", "/", "+", "-", "'", "!", "="}
    return tok in punctuation_tokens


def build_default_masked_tokens(char_labels: Sequence[str]) -> Set[str]:
    """
    What: Builder `build_default_masked_tokens`.
    Does: Returns matrix tokens to hide in UI while preserving full underlying index space.
    Why: The decoder can still use all 72 channels, but the visible matrix remains uncluttered.
    """
    return {str(tok) for tok in char_labels if not is_user_facing_symbol(str(tok))}


def _pretty_label(token: str) -> str:
    """
    What: Helper `_pretty_label`.
    Does: Executes one focused step of the pipeline and returns deterministic outputs.
    Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
    """
    if token == "Sp":
        return "Space"
    if token == "Prd":
        return "."
    return token


@dataclass(frozen=True)
class GUIStyle:
    """
    What: Class `GUIStyle`.
    Does: Groups related state and methods for a specific module responsibility.
    Why: Encapsulation keeps module boundaries clear and easier to maintain.
    """
    cell_bg: str = "#f4f4f8"
    cell_border: str = "#b8b8c2"
    cell_text: str = "#1b1b1f"
    flashed_bg: str = "#ffeb99"
    flashed_border: str = "#d19600"
    flashed_text: str = "#141414"
    focus_bg: str = "#e8f4ff"
    focus_border: str = "#1f8fff"
    focus_text: str = "#005ea8"
    pred_bg: str = "#eef3ff"
    pred_border: str = "#8aa4d6"
    pred_text: str = "#1a2b4d"
    pred_flashed_bg: str = "#c9dcff"
    pred_flashed_border: str = "#3f6fc2"
    pred_flashed_text: str = "#0c1c3a"


class _CellWidget(QFrame):
    """Single keyboard cell with flash/non-flash styles."""

    def __init__(self, token: str, style: GUIStyle, parent: Optional[QWidget] = None) -> None:
        """
        What: Initializer for `_CellWidget`.
        Does: Sets up runtime state, configuration, and signal wiring used by later methods.
        Why: Predictable initialization avoids hidden state bugs during long-running sessions.
        """
        super().__init__(parent)
        self.token = token
        self.style_cfg = style
        self._base_text = _pretty_label(token)
        self._flash_image: Optional[QImage] = None

        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.label = QLabel(self._base_text)
        self.label.setAlignment(ALIGN_CENTER)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.addWidget(self.label)

        self._is_flashed = False
        self._is_focused = False
        self._apply_style()

    def _apply_style(self) -> None:
        if self._is_flashed:
            if self._flash_image is not None:
                # Camera-flash mode: replace the symbol cell with live camera content in-place.
                self._layout.setContentsMargins(1, 1, 1, 1)
                self._update_flash_pixmap()
                self.setStyleSheet(
                    """
                    QFrame {
                        background-color: #0b0d12;
                        border: 2px solid #5ec8ff;
                        border-radius: 6px;
                    }
                    QLabel {
                        color: #f4f6fb;
                        font-size: 1px;
                        font-weight: 400;
                    }
                    """
                )
            else:
                self._layout.setContentsMargins(4, 4, 4, 4)
                self.label.setPixmap(QPixmap())
                self.label.setText(self._base_text)
                self.setStyleSheet(
                    f"""
                    QFrame {{
                        background-color: {self.style_cfg.flashed_bg};
                        border: 2px solid {self.style_cfg.flashed_border};
                        border-radius: 6px;
                    }}
                    QLabel {{
                        color: {self.style_cfg.flashed_text};
                        font-size: 22px;
                        font-weight: 700;
                    }}
                    """
                )
            return

        if self._is_focused:
            self._layout.setContentsMargins(4, 4, 4, 4)
            self.label.setPixmap(QPixmap())
            self.label.setText(self._base_text)
            self.setStyleSheet(
                f"""
                QFrame {{
                    background-color: {self.style_cfg.focus_bg};
                    border: 2px solid {self.style_cfg.focus_border};
                    border-radius: 6px;
                }}
                QLabel {{
                    color: {self.style_cfg.focus_text};
                    font-size: 22px;
                    font-weight: 800;
                }}
                """
            )
            return

        self._layout.setContentsMargins(4, 4, 4, 4)
        self.label.setPixmap(QPixmap())
        self.label.setText(self._base_text)
        self.setStyleSheet(
            f"""
            QFrame {{
                background-color: {self.style_cfg.cell_bg};
                border: 1px solid {self.style_cfg.cell_border};
                border-radius: 6px;
            }}
            QLabel {{
                color: {self.style_cfg.cell_text};
                font-size: 20px;
                font-weight: 500;
            }}
            """
        )

    def _update_flash_pixmap(self) -> None:
        if self._flash_image is None:
            return
        if self.label.width() <= 2 or self.label.height() <= 2:
            return
        pm = QPixmap.fromImage(self._flash_image)
        if pm.isNull():
            return
        scaled = pm.scaled(
            self.label.size(),
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.label.setPixmap(scaled)
        self.label.setText("")

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._is_flashed and self._flash_image is not None:
            self._update_flash_pixmap()

    def set_flashed(self, flashed: bool, flash_image: Optional[QImage] = None) -> None:
        """
        What: Helper `set_flashed`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        self._is_flashed = bool(flashed)
        self._flash_image = flash_image if bool(flashed) else None
        self._apply_style()

    def set_focused(self, focused: bool) -> None:
        """Set persistent focus style used during calibration target prompts."""
        self._is_focused = bool(focused)
        self._apply_style()

    def set_text(self, text: str) -> None:
        """
        What: Helper `set_text`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        self._base_text = str(text)
        if not self._is_flashed or self._flash_image is None:
            self.label.setText(self._base_text)


class _WordCellWidget(QFrame):
    """Prediction-row cell with flash/non-flash styles."""

    def __init__(self, text: str, style: GUIStyle, parent: Optional[QWidget] = None) -> None:
        """
        What: Initializer for `_WordCellWidget`.
        Does: Sets up runtime state, configuration, and signal wiring used by later methods.
        Why: Predictable initialization avoids hidden state bugs during long-running sessions.
        """
        super().__init__(parent)
        self.style_cfg = style
        self._text = str(text)

        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumHeight(46)

        self.label = QLabel(self._text)
        self.label.setAlignment(ALIGN_CENTER)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 3, 4, 3)
        layout.addWidget(self.label)

        self.set_flashed(False)

    def set_text(self, text: str) -> None:
        """
        What: Helper `set_text`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        self._text = str(text)
        self.label.setText(self._text)

    def set_flashed(self, flashed: bool) -> None:
        """
        What: Helper `set_flashed`.
        Does: Executes one focused step of the pipeline and returns deterministic outputs.
        Why: Keeping this logic isolated improves readability, reuse, and debugging speed.
        """
        if flashed:
            self.setStyleSheet(
                f"""
                QFrame {{
                    background-color: {self.style_cfg.flashed_bg};
                    border: 2px solid {self.style_cfg.flashed_border};
                    border-radius: 6px;
                }}
                QLabel {{
                    color: {self.style_cfg.flashed_text};
                    font-size: 18px;
                    font-weight: 700;
                }}
                """
            )
        else:
            self.setStyleSheet(
                f"""
                QFrame {{
                    background-color: {self.style_cfg.pred_bg};
                    border: 1px solid {self.style_cfg.pred_border};
                    border-radius: 6px;
                }}
                QLabel {{
                    color: {self.style_cfg.pred_text};
                    font-size: 17px;
                    font-weight: 600;
                }}
                """
            )


class _EEGStreamWidget(QWidget):
    """Lightweight EEG waveform viewer (no external plotting dependency)."""

    def __init__(self, max_points: int = 640, parent: Optional[QWidget] = None) -> None:
        """
        What: Initializer for `_EEGStreamWidget`.
        Does: Allocates a fixed-size ring buffer for fast waveform redraws.
        Why: Fixed-size buffers keep GUI updates deterministic during high-rate streams.
        """
        super().__init__(parent)
        self._max_points = max(64, int(max_points))
        self._buf = np.zeros(self._max_points, dtype=float)
        self._count = 0
        self._is_target: Optional[bool] = None
        self._event_label = ""
        self._shared_amp = 0.50
        self._target_epochs: List[np.ndarray] = []
        self._nontarget_epochs: List[np.ndarray] = []
        self._max_mean_epochs = 48
        self.setMinimumHeight(130)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: #101319; border: 1px solid #2d3340; border-radius: 6px;")

    def clear(self) -> None:
        """
        What: Helper `clear`.
        Does: Resets the internal waveform buffer and triggers a redraw.
        Why: Explicit reset is needed when starting a new run/session.
        """
        self._buf.fill(0.0)
        self._count = 0
        self._is_target = None
        self._event_label = ""
        self._shared_amp = 0.50
        self._target_epochs.clear()
        self._nontarget_epochs.clear()
        self.update()

    def set_samples(
        self,
        samples: Sequence[float],
        append: bool = False,
        is_target: Optional[bool] = None,
        event_label: str = "",
    ) -> None:
        """
        What: Helper `set_samples`.
        Does: Loads or appends waveform samples into the fixed-size display buffer.
        Why: Supports both epoch-style updates and incremental streaming updates.
        """
        arr = np.asarray(list(samples), dtype=float).reshape(-1)
        if arr.size == 0:
            return
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        self._is_target = None if is_target is None else bool(is_target)
        self._event_label = str(event_label).strip()

        # Shared Y-scale across events: only expands when larger amplitudes are observed.
        amp95 = float(np.percentile(np.abs(arr), 95))
        if np.isfinite(amp95):
            self._shared_amp = max(float(self._shared_amp), 1.20 * amp95, 0.35)

        # Keep per-class epoch history for running mean overlays.
        if (not append) and (self._is_target is not None) and arr.size >= 8:
            if self._is_target:
                self._target_epochs.append(np.asarray(arr, dtype=float))
                if len(self._target_epochs) > self._max_mean_epochs:
                    self._target_epochs.pop(0)
            else:
                self._nontarget_epochs.append(np.asarray(arr, dtype=float))
                if len(self._nontarget_epochs) > self._max_mean_epochs:
                    self._nontarget_epochs.pop(0)

        if append:
            for v in arr:
                if self._count < self._max_points:
                    self._buf[self._count] = float(v)
                    self._count += 1
                else:
                    self._buf[:-1] = self._buf[1:]
                    self._buf[-1] = float(v)
        else:
            if arr.size >= self._max_points:
                self._buf[:] = arr[-self._max_points :]
                self._count = self._max_points
            else:
                self._buf.fill(0.0)
                self._buf[: arr.size] = arr
                self._count = int(arr.size)
        self.update()

    def _active_samples(self) -> np.ndarray:
        """
        What: Helper `_active_samples`.
        Does: Returns only the currently valid segment of the waveform buffer.
        Why: Avoids plotting uninitialized tail samples.
        """
        if self._count <= 0:
            return np.zeros(0, dtype=float)
        return self._buf[: self._count]

    @staticmethod
    def _resample_trace(trace: np.ndarray, n_out: int) -> np.ndarray:
        """
        What: Helper `_resample_trace`.
        Does: Resamples a 1D trace to a fixed output length for consistent plotting.
        Why: Running means may have different native lengths but must share one x-axis.
        """
        n = int(max(2, n_out))
        src = np.asarray(trace, dtype=float).reshape(-1)
        if src.size <= 1:
            return np.zeros(n, dtype=float)
        if src.size == n:
            return src
        x_src = np.linspace(0.0, 1.0, int(src.size), dtype=float)
        x_out = np.linspace(0.0, 1.0, n, dtype=float)
        return np.interp(x_out, x_src, src)

    def _running_mean_trace(self, epochs: Sequence[np.ndarray], n_out: int) -> Optional[np.ndarray]:
        """
        What: Helper `_running_mean_trace`.
        Does: Computes a running mean ERP from stored epochs and resamples to display length.
        Why: Mean overlays make target/non-target separation interpretable beyond single noisy trials.
        """
        seq = [np.asarray(e, dtype=float).reshape(-1) for e in epochs if np.asarray(e).size >= 8]
        if not seq:
            return None
        min_len = int(min(int(e.size) for e in seq))
        if min_len < 8:
            return None
        stack = np.vstack([e[:min_len] for e in seq])
        mean = np.mean(stack, axis=0)
        return self._resample_trace(mean, int(max(2, n_out)))

    @staticmethod
    def _draw_trace(
        painter: QPainter,
        rect,
        mid_y: float,
        half_h: float,
        trace: np.ndarray,
        color: QColor,
        width: float,
        pen_style=Qt.PenStyle.SolidLine,
    ) -> None:
        """
        What: Helper `_draw_trace`.
        Does: Draws one waveform trace with provided color/style on the shared axes.
        Why: Consolidates plotting logic for current and running-mean traces.
        """
        dat = np.asarray(trace, dtype=float).reshape(-1)
        if dat.size < 2:
            return
        n = int(dat.size)
        dx = rect.width() / float(max(1, n - 1))
        path = QPainterPath()
        for i, v in enumerate(dat):
            x = rect.left() + i * dx
            y = mid_y - float(v) * half_h
            pt = QPointF(float(x), float(y))
            if i == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        painter.setPen(QPen(color, float(width), pen_style))
        painter.drawPath(path)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        """
        What: Qt paint override `paintEvent`.
        Does: Draws baseline, waveform, and compact diagnostics for current EEG data.
        Why: Custom painting keeps runtime dependencies minimal while preserving readability.
        """
        _ = event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(10, 10, -10, -10)
        if rect.width() <= 2 or rect.height() <= 2:
            return

        mid_y = rect.top() + rect.height() * 0.5
        painter.setPen(QPen(QColor("#4a5263"), 1.0))
        painter.drawLine(rect.left(), int(mid_y), rect.right(), int(mid_y))

        data = self._active_samples()
        if data.size < 2:
            painter.setPen(QPen(QColor("#8a93a6"), 1.0))
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), "Waiting for EEG stream...")
            return

        amp = float(self._shared_amp)
        if not np.isfinite(amp) or amp < 1e-9:
            amp = 0.5
        half_h = max(4.0, rect.height() * 0.44)
        n = int(data.size)
        norm = np.asarray(data, dtype=float) / float(amp)

        # Draw class running means first (under current epoch).
        mt = self._running_mean_trace(self._target_epochs, n)
        if mt is not None:
            c = QColor("#22c55e")
            c.setAlpha(160)
            self._draw_trace(
                painter,
                rect,
                float(mid_y),
                float(half_h),
                np.asarray(mt, dtype=float) / float(amp),
                c,
                1.5,
                Qt.PenStyle.DashLine,
            )
        mnt = self._running_mean_trace(self._nontarget_epochs, n)
        if mnt is not None:
            c = QColor("#60a5fa")
            c.setAlpha(160)
            self._draw_trace(
                painter,
                rect,
                float(mid_y),
                float(half_h),
                np.asarray(mnt, dtype=float) / float(amp),
                c,
                1.5,
                Qt.PenStyle.DashLine,
            )

        line_color = "#ffd166"
        if self._is_target is True:
            line_color = "#22c55e"
        elif self._is_target is False:
            line_color = "#60a5fa"
        self._draw_trace(
            painter,
            rect,
            float(mid_y),
            float(half_h),
            norm,
            QColor(line_color),
            2.2,
            Qt.PenStyle.SolidLine,
        )

        painter.setPen(QPen(QColor("#aab3c5"), 1.0))
        last = float(data[-1])
        role = "TARGET" if self._is_target is True else ("NON-TARGET" if self._is_target is False else "STREAM")
        label = f"{role}"
        if self._event_label:
            label = f"{label} | {self._event_label}"
        label = (
            f"{label} | meanT={len(self._target_epochs)} meanNT={len(self._nontarget_epochs)}"
        )
        painter.drawText(
            rect.adjusted(6, 4, -6, -4),
            int(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft),
            f"{label} | last={last:.3f} | scale={amp:.3f}",
        )


class _MatrixPanel(QWidget):
    """Reusable matrix panel with embedded word slots and flash controls."""

    def __init__(
        self,
        *,
        char_labels: Sequence[str],
        n_rows: int,
        n_cols: int,
        flash_patterns: Sequence[Sequence[int]],
        style: GUIStyle,
        masked_tokens: Sequence[str],
        masked_placeholder: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.style_cfg = style
        self.char_labels: List[str] = list(char_labels)
        self.n_rows = int(n_rows)
        self.n_cols = int(n_cols)
        self.flash_patterns: List[List[int]] = [list(p) for p in flash_patterns]
        self.masked_tokens: Set[str] = {str(t) for t in masked_tokens}
        self.masked_placeholder = str(masked_placeholder)
        self._cells: List[_CellWidget] = []
        self._word_slot_indices: List[int] = []
        self._word_base_labels: List[str] = []
        self._current_flash: Set[int] = set()
        self._current_word_flash: Set[int] = set()
        self._focus_indices: Set[int] = set()
        self._flash_image: Optional[QImage] = None

        self._layout = QGridLayout(self)
        self._layout.setSpacing(6)
        self._layout.setContentsMargins(6, 8, 6, 8)
        self._build_keyboard_grid()

    def _clear_layout(self) -> None:
        while self._layout.count() > 0:
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _build_keyboard_grid(self) -> None:
        self._clear_layout()
        self._cells.clear()
        self._word_slot_indices.clear()
        self._word_base_labels.clear()

        n_slots = self.n_rows * self.n_cols
        labels = list(self.char_labels)
        if len(labels) < n_slots:
            labels.extend([""] * (n_slots - len(labels)))
        elif len(labels) > n_slots:
            labels = labels[:n_slots]

        for idx, token in enumerate(labels):
            r = idx // self.n_cols
            c = idx % self.n_cols
            cell = _CellWidget(token=token, style=self.style_cfg)
            if str(token) in self.masked_tokens:
                cell.set_text(self.masked_placeholder)
            self._cells.append(cell)
            self._layout.addWidget(cell, r, c)

        n_word_slots = min(self.n_cols, len(self._cells))
        start = max(0, len(self._cells) - n_word_slots)
        self._word_slot_indices = list(range(start, start + n_word_slots))
        self._word_base_labels = [self._cells[i].label.text() for i in self._word_slot_indices]

        for r in range(self.n_rows):
            self._layout.setRowStretch(r, 1)
        for c in range(self.n_cols):
            self._layout.setColumnStretch(c, 1)

    def clear_flash(self) -> str:
        self._current_flash.clear()
        self._current_word_flash.clear()
        for cell in self._cells:
            cell.set_flashed(False, None)
        return "Flash cleared"

    def set_flash_image(self, image: Optional[QImage]) -> None:
        """Set live image used by flashed symbols."""
        self._flash_image = image

    def _flash_image_for_cell(self, cell_idx: int) -> Optional[QImage]:
        """
        Return the latest full camera frame for flashed cells.
        """
        _ = cell_idx
        img = self._flash_image
        if img is None or img.isNull():
            return None
        return img

    def set_focus_indices(self, indices: Sequence[int]) -> None:
        selected = {int(i) for i in indices if 0 <= int(i) < len(self._cells)}
        self._focus_indices = selected
        for i, cell in enumerate(self._cells):
            cell.set_focused(i in selected)

    def clear_focus(self) -> None:
        self.set_focus_indices([])

    def flash_pattern(self, pattern_id: int | Sequence[int]) -> str:
        indices: List[int]
        if isinstance(pattern_id, int):
            if 0 <= pattern_id < len(self.flash_patterns):
                indices = list(self.flash_patterns[pattern_id])
                status = f"Flashing pattern {pattern_id}"
            else:
                indices = []
                status = f"Pattern {pattern_id} unavailable"
        else:
            indices = [int(i) for i in pattern_id]
            status = "Flashing custom pattern"

        selected = {i for i in indices if 0 <= i < len(self._cells)}
        self._current_flash = selected
        for i, cell in enumerate(self._cells):
            flash_img = self._flash_image_for_cell(i) if (i in selected) else None
            cell.set_flashed(i in selected, flash_img)
        return status

    def flash_word_prediction(self, index: int | Sequence[int]) -> None:
        if isinstance(index, (list, tuple, set)):
            selected = {
                int(i)
                for i in index
                if 0 <= int(i) < len(self._word_slot_indices)
            }
        else:
            ii = int(index)
            selected = {ii} if 0 <= ii < len(self._word_slot_indices) else set()
        self._current_word_flash = selected
        if not selected:
            return
        slots = [int(self._word_slot_indices[i]) for i in sorted(selected)]
        self.flash_pattern(slots)

    def update_word_predictions(self, words: Sequence[str], flash_index: int | Sequence[int] = -1) -> None:
        shown = [str(w) for w in words]
        for i, cell_idx in enumerate(self._word_slot_indices):
            txt = shown[i] if i < len(shown) else self._word_base_labels[i]
            self._cells[cell_idx].set_text(txt)
        if isinstance(flash_index, (list, tuple, set)):
            valid = [
                int(i)
                for i in flash_index
                if 0 <= int(i) < len(self._word_slot_indices) and int(i) < len(shown)
            ]
            if valid:
                self.flash_word_prediction(valid)
            else:
                self._current_word_flash = set()
        else:
            fi = int(flash_index)
            if 0 <= fi < len(self._word_slot_indices) and fi < len(shown):
                self.flash_word_prediction(fi)
            else:
                self._current_word_flash = set()

    def set_char_labels(self, char_labels: Sequence[str]) -> None:
        self.char_labels = list(char_labels)
        self._build_keyboard_grid()


class _ParticipantWindow(QMainWindow):
    """User-facing matrix window with small live typing box."""

    def __init__(
        self,
        *,
        char_labels: Sequence[str],
        n_rows: int,
        n_cols: int,
        flash_patterns: Sequence[Sequence[int]],
        style: GUIStyle,
        masked_tokens: Sequence[str],
        masked_placeholder: str,
    ) -> None:
        super().__init__()
        self.setWindowTitle("P300 Speller - Participant View")
        self.resize(1320, 840)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        matrix_box = QGroupBox("Checkerboard / Keyboard Layout")
        matrix_layout = QVBoxLayout(matrix_box)
        self.matrix_panel = _MatrixPanel(
            char_labels=char_labels,
            n_rows=n_rows,
            n_cols=n_cols,
            flash_patterns=flash_patterns,
            style=style,
            masked_tokens=masked_tokens,
            masked_placeholder=masked_placeholder,
        )
        matrix_layout.addWidget(self.matrix_panel)

        typing_box = QGroupBox("Live Typing")
        typing_layout = QVBoxLayout(typing_box)
        self.typing_text_view = QPlainTextEdit()
        self.typing_text_view.setReadOnly(True)
        self.typing_text_view.setMaximumHeight(88)
        self.typing_text_view.setStyleSheet(
            "QPlainTextEdit { background: #101319; color: #f4f6fb; font-size: 28px; font-weight: 700; }"
        )
        typing_layout.addWidget(self.typing_text_view)

        root.addWidget(matrix_box, 9)
        root.addWidget(typing_box, 1)
        self.setCentralWidget(central)

    def set_typed_text(self, text: str) -> None:
        self.typing_text_view.setPlainText(str(text))

    def set_char_labels(self, char_labels: Sequence[str]) -> None:
        self.matrix_panel.set_char_labels(char_labels)


class P300SpellerGUI(QMainWindow):
    """Two-window UI: participant matrix window + command-centre monitor window."""

    def __init__(
        self,
        char_labels: Optional[Sequence[str]] = None,
        n_rows: int = 8,
        n_cols: int = 9,
        flash_patterns: Optional[Sequence[Sequence[int]]] = None,
        window_title: str = "CB P300 Speller - Command Centre",
        style: Optional[GUIStyle] = None,
        masked_tokens: Optional[Sequence[str]] = None,
        masked_placeholder: str = "",
    ) -> None:
        super().__init__()
        self.style_cfg = style or GUIStyle()
        self.char_labels: List[str] = list(char_labels) if char_labels is not None else list(DEFAULT_CHAR_LABELS)
        self.n_rows = int(n_rows)
        self.n_cols = int(n_cols)
        self.flash_patterns: List[List[int]] = [list(p) for p in flash_patterns] if flash_patterns else []
        if masked_tokens is None:
            self.masked_tokens: Set[str] = build_default_masked_tokens(self.char_labels)
        else:
            self.masked_tokens = {str(t) for t in masked_tokens}
        self.masked_placeholder = str(masked_placeholder)

        self.participant_window = _ParticipantWindow(
            char_labels=self.char_labels,
            n_rows=self.n_rows,
            n_cols=self.n_cols,
            flash_patterns=self.flash_patterns,
            style=self.style_cfg,
            masked_tokens=sorted(self.masked_tokens),
            masked_placeholder=self.masked_placeholder,
        )

        self.setWindowTitle(window_title)
        self.resize(1120, 860)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        self.start_button = QPushButton("Start Session")
        self.start_button.setMinimumHeight(34)
        self.start_button.setStyleSheet("QPushButton { font-size: 16px; font-weight: 700; padding: 6px 14px; }")
        self.status_label = QLabel("Ready. Press Start Session.")
        self.status_label.setStyleSheet("font-size: 14px; color: #404550;")
        self.status_label.setWordWrap(True)
        header_row.addWidget(self.start_button, 0)
        header_row.addWidget(self.status_label, 1)

        mirror_box = QGroupBox("User Matrix Mirror")
        mirror_layout = QVBoxLayout(mirror_box)
        self._mirror_matrix = _MatrixPanel(
            char_labels=self.char_labels,
            n_rows=self.n_rows,
            n_cols=self.n_cols,
            flash_patterns=self.flash_patterns,
            style=self.style_cfg,
            masked_tokens=sorted(self.masked_tokens),
            masked_placeholder=self.masked_placeholder,
        )
        mirror_layout.addWidget(self._mirror_matrix)
        mirror_box.setMaximumHeight(320)

        monitor_row = QHBoxLayout()
        monitor_row.setSpacing(10)

        typing_box = QGroupBox("Live Typing Monitor")
        typing_layout = QVBoxLayout(typing_box)
        self.typing_text_view = QPlainTextEdit()
        self.typing_text_view.setReadOnly(True)
        self.typing_text_view.setStyleSheet(
            "QPlainTextEdit { background: #101319; color: #f4f6fb; font-size: 22px; font-weight: 700; }"
        )
        typing_layout.addWidget(self.typing_text_view)

        sentence_box = QGroupBox("Sentence")
        sentence_layout = QVBoxLayout(sentence_box)
        self.llm_sentence_view = QPlainTextEdit()
        self.llm_sentence_view.setReadOnly(True)
        self.llm_sentence_view.setStyleSheet(
            "QPlainTextEdit { background: #101319; color: #f4f6fb; font-size: 22px; font-weight: 700; }"
        )
        sentence_layout.addWidget(self.llm_sentence_view)

        eeg_box = QGroupBox("EEG / P300 Stream")
        eeg_layout = QVBoxLayout(eeg_box)
        self.eeg_stream_view = _EEGStreamWidget(max_points=640)
        eeg_layout.addWidget(self.eeg_stream_view)

        monitor_row.addWidget(typing_box, 1)
        monitor_row.addWidget(sentence_box, 1)
        monitor_row.addWidget(eeg_box, 1)

        root.addLayout(header_row)
        root.addWidget(mirror_box, 4)
        root.addLayout(monitor_row, 6)
        root.setStretch(1, 4)
        root.setStretch(2, 6)
        self.setCentralWidget(central)

        self._flash_mode = "color"
        self._camera_cap = None
        self._camera_index = 0
        self._camera_fps = 15.0
        self._flash_frame: Optional[QImage] = None
        self._camera_timer = QTimer(self)
        self._camera_timer.timeout.connect(self._on_camera_tick)

        self._sync_matrix_refs()

    def _sync_matrix_refs(self) -> None:
        self._cells = self.participant_window.matrix_panel._cells
        self._word_slot_indices = self.participant_window.matrix_panel._word_slot_indices
        self._word_base_labels = self.participant_window.matrix_panel._word_base_labels

    def _set_flash_image(self, image: Optional[QImage]) -> None:
        self._flash_frame = image
        self.participant_window.matrix_panel.set_flash_image(image)
        self._mirror_matrix.set_flash_image(image)

    @staticmethod
    def _bgr_to_qimage(frame) -> Optional[QImage]:
        if frame is None:
            return None
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return None
        rgb = arr[:, :, ::-1].copy()
        h, w, _ = rgb.shape
        img = QImage(rgb.data, int(w), int(h), int(3 * w), QImage.Format.Format_RGB888)
        return img.copy() if not img.isNull() else None

    def _on_camera_tick(self) -> None:
        if self._camera_cap is None:
            return
        ok, frame = self._camera_cap.read()
        if not ok:
            return
        qimg = self._bgr_to_qimage(frame)
        if qimg is not None:
            self._set_flash_image(qimg)

    def disable_camera_flash(self) -> None:
        self._flash_mode = "color"
        if self._camera_timer.isActive():
            self._camera_timer.stop()
        cap = self._camera_cap
        self._camera_cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        self._set_flash_image(None)

    @staticmethod
    def _read_frame_with_warmup(cap, attempts: int = 40, sleep_s: float = 0.03):
        """Read one valid camera frame with short warm-up retries."""
        for _ in range(max(1, int(attempts))):
            ok, frame = cap.read()
            if ok and frame is not None:
                arr = np.asarray(frame)
                if arr.size > 0:
                    return frame
            time.sleep(max(0.0, float(sleep_s)))
        return None

    def enable_camera_flash(self, camera_index: int = 0, fps: float = 15.0) -> Tuple[bool, str]:
        if cv2 is None:
            return False, "OpenCV is not installed (`pip install opencv-python`)."

        self.disable_camera_flash()
        requested_idx = int(camera_index)
        self._camera_index = requested_idx
        self._camera_fps = max(1.0, float(fps))

        # macOS can report "opened" yet produce no frames; probe fallback backends/indices.
        idx_candidates = [requested_idx] + [i for i in range(6) if i != requested_idx]
        backend_candidates: List[Optional[int]] = []
        if hasattr(cv2, "CAP_AVFOUNDATION"):
            backend_candidates.append(int(cv2.CAP_AVFOUNDATION))
        if hasattr(cv2, "CAP_ANY"):
            any_backend = int(cv2.CAP_ANY)
            if any_backend not in [b for b in backend_candidates if b is not None]:
                backend_candidates.append(any_backend)
        if not backend_candidates:
            backend_candidates = [None]

        last_err = "Could not open any camera."
        for idx in idx_candidates:
            for backend in backend_candidates:
                cap = None
                try:
                    if backend is None:
                        cap = cv2.VideoCapture(int(idx))
                    else:
                        cap = cv2.VideoCapture(int(idx), int(backend))
                except Exception:
                    cap = None
                if cap is None or (not cap.isOpened()):
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                    btxt = "default" if backend is None else str(int(backend))
                    last_err = f"Could not open camera index {idx} (backend={btxt})."
                    continue

                frame = self._read_frame_with_warmup(cap, attempts=45, sleep_s=0.03)
                if frame is None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    btxt = "default" if backend is None else str(int(backend))
                    last_err = f"Camera index {idx} opened but no frames were received (backend={btxt})."
                    continue

                self._camera_index = int(idx)
                self._camera_cap = cap
                self._flash_mode = "camera"
                qimg = self._bgr_to_qimage(frame)
                self._set_flash_image(qimg)
                interval_ms = max(40, int(round(1000.0 / self._camera_fps)))
                self._camera_timer.start(interval_ms)
                btxt = "default" if backend is None else str(int(backend))
                return (
                    True,
                    f"Camera flash enabled (index={self._camera_index}, backend={btxt}, fps={self._camera_fps:.1f}).",
                )

        return False, last_err

    def _position_participant_window(self) -> None:
        geo = self.frameGeometry()
        x = max(20, int(geo.x()) - int(self.participant_window.width()) - 24)
        y = max(20, int(geo.y()))
        self.participant_window.move(x, y)

    def show(self) -> None:  # type: ignore[override]
        super().show()
        self.participant_window.show()
        self._position_participant_window()
        self.participant_window.raise_()
        self.raise_()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        try:
            self.disable_camera_flash()
            self.participant_window.close()
        finally:
            super().closeEvent(event)

    def clear_flash(self) -> None:
        self.participant_window.matrix_panel.clear_flash()
        self._mirror_matrix.clear_flash()
        self.status_label.setText("Flash cleared")

    def set_focus_symbols(self, indices: Sequence[int]) -> None:
        self.participant_window.matrix_panel.set_focus_indices(indices)
        self._mirror_matrix.set_focus_indices(indices)
        self._sync_matrix_refs()

    def clear_focus_symbols(self) -> None:
        self.participant_window.matrix_panel.clear_focus()
        self._mirror_matrix.clear_focus()
        self._sync_matrix_refs()

    def flash_pattern(self, pattern_id: int | Sequence[int]) -> None:
        status = self.participant_window.matrix_panel.flash_pattern(pattern_id)
        self._mirror_matrix.flash_pattern(pattern_id)
        self._sync_matrix_refs()
        self.status_label.setText(status)

    def update_word_predictions(self, words: Sequence[str], flash_index: int | Sequence[int] = -1) -> None:
        self.participant_window.matrix_panel.update_word_predictions(words, flash_index=flash_index)
        self._mirror_matrix.update_word_predictions(words, flash_index=flash_index)
        self._sync_matrix_refs()

    def flash_word_prediction(self, index: int | Sequence[int]) -> None:
        self.participant_window.matrix_panel.flash_word_prediction(index)
        self._mirror_matrix.flash_word_prediction(index)
        self._sync_matrix_refs()

    def update_partial_text(self, text: str) -> None:
        self.update_typed_text(text)

    def update_typed_text(self, text: str) -> None:
        txt = str(text)
        self.participant_window.set_typed_text(txt)
        self.typing_text_view.setPlainText(txt)

    def update_llm_sentence_history(self, text: str) -> None:
        self.llm_sentence_view.setPlainText(str(text))

    def update_eeg_stream(
        self,
        samples: Sequence[float],
        append: bool = False,
        is_target: Optional[bool] = None,
        event_label: str = "",
    ) -> None:
        self.eeg_stream_view.set_samples(
            samples,
            append=append,
            is_target=is_target,
            event_label=event_label,
        )

    def clear_eeg_stream(self) -> None:
        self.eeg_stream_view.clear()

    def show_final_text(self, text: str) -> None:
        _ = str(text)
        self.status_label.setText("Final text ready")

    def set_char_labels(self, char_labels: Sequence[str]) -> None:
        self.char_labels = list(char_labels)
        self.participant_window.set_char_labels(self.char_labels)
        self._mirror_matrix.set_char_labels(self.char_labels)
        self.participant_window.matrix_panel.set_flash_image(self._flash_frame)
        self._mirror_matrix.set_flash_image(self._flash_frame)
        self._sync_matrix_refs()


def demo() -> None:  # pragma: no cover
    """
    What: Entry-point helper `demo`.
    Does: Handles startup argument parsing, app wiring, and process exit semantics.
    Why: Centralized entry points make local runs and debugging repeatable.
    """
    app = QApplication.instance() or QApplication([])
    gui = P300SpellerGUI()
    gui.show()
    gui.update_typed_text("DRIN+8G")
    gui.update_llm_sentence_history("DRIVING QUICKLY")
    gui.flash_pattern([0, 5, 10, 15, 20, 25, 30])
    app.exec()


if __name__ == "__main__":  # pragma: no cover
    demo()
