"""Frontal-channel EOG blink detector for hybrid P300 speller control.

What this module does
---------------------
A lightweight, dependency-light blink detector that runs alongside the
live SWLDA P300 decoder. Consumes a buffer of EEG samples (either a
single frontal channel or a multi-channel slice that gets averaged),
band-passes the signal, computes a rectified envelope, and emits a
discrete "blink detected" event whenever the envelope crosses a
configurable threshold and the debounce window has elapsed since the
previous event.

Why it exists
-------------
The dominant control modality of a P300 speller is covert visual
attention, which is slow (one character every few seconds) and has no
intrinsic "undo" gesture. Eye-blinks produce a stereotyped, high-
amplitude (>50 µV) deflection on frontal channels (Fp1/Fp2) that is
trivially separable from background EEG by a bandpass + envelope-
threshold detector. Wiring blink detection into the live runner as a
"delete last character" trigger gives the user an inherently
recoverable secondary input — the highest-utility hybrid control for
a P300 typist.

Design notes
------------
* The detector is stateless across instances and Qt-free, so it can be unit-
  tested without a GUI and reused in any live runner.
* The bandpass is 1–10 Hz which captures the ~300 ms blink waveform while
  rejecting both DC drift (<1 Hz) and high-frequency EMG / line noise
  (>10 Hz).
* Threshold is on the rectified envelope (running RMS over a 100 ms window),
  not on the raw signal, to suppress single-sample artefacts.
* A debounce window of 0.4 s prevents double-triggering on the trailing
  recovery slope of a single blink.
* Channel selection is by integer Cyton channel index — typically the user
  places electrodes on Fp1/Fp2 in spare channels (the speller decoder uses
  Cz/Pz/A1/Fz on channels 5–8 in the hardcoded layout, leaving 1–4 free).
* Detector is permissive on data shape: accepts (n_samples,) for a single
  channel or (n_channels, n_samples) for multi-channel; multi-channel input
  is averaged before bandpass.

Offline validation
------------------
Run `python3 cb_eog_blink.py` to execute the embedded self-test:
synthesises 30 s of background EEG plus six known blink events and confirms
the detector recovers 6/6 with no false positives.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


__all__ = ["BlinkDetector", "BlinkDetectorConfig", "blink_demo"]


@dataclass
class BlinkDetectorConfig:
    """User-facing knobs for the EOG blink detector.

    Defaults are tuned for an OpenBCI Cyton at 250 Hz with frontal electrodes
    referenced to a mastoid; override threshold_uv if the user's blink
    amplitude differs (calibrate during the live session warm-up block).
    """

    fs: float = 250.0
    bandpass_hz: Tuple[float, float] = (1.0, 10.0)
    bandpass_order: int = 4
    envelope_window_s: float = 0.10
    threshold_uv: float = 80.0
    debounce_s: float = 0.40
    # Minimum number of samples to ingest before declaring a steady state.
    # Prevents spurious triggers during the first ~1 s of streaming when the
    # bandpass filter's transient is still ringing.
    warmup_s: float = 1.0


class BlinkDetector:
    """Online blink detector. Call `update(samples)` for every incoming chunk."""

    def __init__(self, config: Optional[BlinkDetectorConfig] = None) -> None:
        self.cfg = config or BlinkDetectorConfig()
        # SOS bandpass for numerical stability at low corner frequencies.
        nyq = 0.5 * float(self.cfg.fs)
        low = float(self.cfg.bandpass_hz[0]) / nyq
        high = float(self.cfg.bandpass_hz[1]) / nyq
        self._sos = butter(int(self.cfg.bandpass_order), [low, high],
                           btype="band", output="sos")
        # Per-call filter state (set on first sample so we can size to channels).
        self._zi: Optional[np.ndarray] = None
        # Rolling envelope buffer for windowed RMS.
        self._env_window_n = max(1, int(round(self.cfg.envelope_window_s
                                              * self.cfg.fs)))
        self._env_buf: Deque[float] = deque(maxlen=self._env_window_n)
        self._warmup_n = max(1, int(round(self.cfg.warmup_s * self.cfg.fs)))
        self._samples_seen = 0
        self._last_blink_t: Optional[float] = None
        self._n_blinks = 0

    @property
    def n_blinks(self) -> int:
        """Total confirmed blinks since instantiation."""
        return self._n_blinks

    def reset(self) -> None:
        """Clear filter state and counters. Call between recording sessions."""
        self._zi = None
        self._env_buf.clear()
        self._samples_seen = 0
        self._last_blink_t = None
        self._n_blinks = 0

    def update(self, samples: np.ndarray, *,
               t_now: Optional[float] = None) -> bool:
        """Ingest a chunk of EOG samples, return True if a blink fires.

        Parameters
        ----------
        samples : np.ndarray
            Either a 1-D array of shape (n_samples,) for a single channel, or
            a 2-D array of shape (n_channels, n_samples). Multi-channel input
            is averaged before bandpass — the standard Fp1/Fp2 average for
            blink detection.
        t_now : float, optional
            Wall-clock timestamp at the *end* of this chunk, in seconds. Used
            for debouncing. Defaults to time.monotonic() if omitted.

        Returns
        -------
        bool
            True iff at least one blink was confirmed in this chunk.
        """
        if samples is None or samples.size == 0:
            return False
        if t_now is None:
            t_now = time.monotonic()

        x = np.asarray(samples, dtype=float)
        if x.ndim == 2:
            x = x.mean(axis=0)
        elif x.ndim != 1:
            raise ValueError(
                f"BlinkDetector expects 1-D or 2-D input, got ndim={x.ndim}"
            )
        n = x.shape[0]
        if n == 0:
            return False

        # Initialise filter state on first call so the bandpass starts at the
        # observed DC, avoiding a long settling transient.
        if self._zi is None:
            self._zi = sosfilt_zi(self._sos) * float(x[0])

        # Bandpass.
        y, self._zi = sosfilt(self._sos, x, zi=self._zi)
        y_abs = np.abs(y)

        # Update rolling envelope buffer and per-sample envelope value.
        fired = False
        # Per-chunk wall-clock advance.
        dt_per_sample = 1.0 / float(self.cfg.fs)
        chunk_start_t = t_now - (n - 1) * dt_per_sample
        for k in range(n):
            self._env_buf.append(float(y_abs[k]))
            self._samples_seen += 1
            if self._samples_seen < self._warmup_n:
                continue
            # Envelope = RMS over rolling window.
            buf = np.fromiter(self._env_buf, dtype=float)
            env = float(np.sqrt(np.mean(buf * buf))) if buf.size else 0.0
            if env < self.cfg.threshold_uv:
                continue
            # Threshold crossed; check debounce.
            t_k = chunk_start_t + k * dt_per_sample
            if (self._last_blink_t is not None
                    and (t_k - self._last_blink_t) < self.cfg.debounce_s):
                continue
            # Confirmed blink.
            self._last_blink_t = t_k
            self._n_blinks += 1
            fired = True
        return fired


# ---------------------------------------------------------------------------
# Self-test: synthesise EEG + blink waveforms and confirm 6/6 recall.
# ---------------------------------------------------------------------------
def _synth_eog_signal(*, fs: float = 250.0, duration_s: float = 30.0,
                      n_blinks: int = 6, seed: int = 0,
                      blink_amp_uv: float = 150.0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic EOG-like trace with embedded blink waveforms.

    Returns
    -------
    signal : np.ndarray, shape (n_samples,)
    blink_times_s : np.ndarray, shape (n_blinks,)
        Ground-truth blink centres in seconds.
    """
    rng = np.random.default_rng(seed)
    n = int(round(fs * duration_s))
    t = np.arange(n) / fs

    # Background: 1/f-ish EEG noise = pink noise via cumulative sum of Gaussian.
    noise = rng.standard_normal(n)
    eeg = np.cumsum(noise) * 0.5
    eeg = eeg - np.mean(eeg)
    eeg *= 10.0 / max(1e-9, np.std(eeg))  # ~10 µV RMS background

    # Blink kernel: a narrow Gaussian-windowed positive deflection at ~5 Hz centre.
    kernel_t = np.arange(int(0.40 * fs)) / fs
    kernel = blink_amp_uv * np.exp(-((kernel_t - 0.15) ** 2) / (2 * 0.05 ** 2))

    # Place blinks roughly evenly with small jitter, leaving 2 s headroom.
    spacing = (duration_s - 4.0) / max(1, n_blinks)
    blink_times = 2.0 + np.arange(n_blinks) * spacing \
        + rng.uniform(-0.2, 0.2, n_blinks)
    signal = eeg.copy()
    for bt in blink_times:
        i0 = int(round(bt * fs))
        i1 = i0 + len(kernel)
        if i1 <= n:
            signal[i0:i1] += kernel
    return signal.astype(float), blink_times.astype(float)


def blink_demo() -> int:
    """Run an end-to-end self-test. Returns 0 on pass, 1 on fail."""
    fs = 250.0
    sig, gt = _synth_eog_signal(fs=fs, duration_s=30.0, n_blinks=6, seed=42)

    cfg = BlinkDetectorConfig(fs=fs, threshold_uv=40.0)
    det = BlinkDetector(cfg)

    # Stream in 100 ms chunks like a real device.
    chunk_n = int(round(0.10 * fs))
    detected_t: list = []
    for i in range(0, sig.size, chunk_n):
        chunk = sig[i:i + chunk_n]
        if chunk.size == 0:
            break
        t_end = (i + chunk.size - 1) / fs
        # Inject deterministic timestamps so debouncing is reproducible.
        if det.update(chunk, t_now=t_end):
            detected_t.append(det._last_blink_t)

    # Match detected to ground-truth within 0.5 s tolerance.
    tol = 0.5
    matched = 0
    fp = 0
    used = set()
    for d in detected_t:
        best = None
        for j, g in enumerate(gt):
            if j in used:
                continue
            if abs(d - g) <= tol:
                best = j
                break
        if best is None:
            fp += 1
        else:
            matched += 1
            used.add(best)
    missed = len(gt) - matched

    print("[blink_demo] synthetic 30 s trace, 6 ground-truth blinks")
    print(f"[blink_demo] detected = {len(detected_t)}, "
          f"matched = {matched}, missed = {missed}, false_pos = {fp}")
    ok = (matched == len(gt) and fp == 0)
    print(f"[blink_demo] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(blink_demo())
