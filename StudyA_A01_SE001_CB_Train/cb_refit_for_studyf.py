#!/usr/bin/env python3
"""Refit the c0_minimal SWLDA artefact on a 16-channel cross-cohort montage.

What this script does
---------------------
Thin wrapper around ``cb_train_dataset_model.py`` that fits the
``c0_minimal`` configuration on the full Study A training pool,
restricted to the 16 EEG channels that exist in both the Study A
recordings and the Study F (ALS cohort) recordings. The fitted
artefact is written to ``cb_live_base_model_studyf.pkl``. A distinct
output filename is used so the artefacts produced by the other refit
scripts are not overwritten.

Why it exists
-------------
The Study F evaluator needs a model trained on the channel set actually
present in the Study F EDFs. Several channels used by the default
multi-channel artefact are missing from Study F, so the default
artefact cannot be applied directly. Refitting on the 16-channel
intersection gives the cross-cohort decoder more EEG information per
trial than a minimal 2- or 3-channel refit would, while still being a
legitimate c0 fit (no latency alignment, no artefact rejection).

Forced flags (match c0_minimal)
-------------------------------
``--eeg-channels`` ``EEG_F3,EEG_Fz,EEG_F4,EEG_T7,EEG_C3,EEG_Cz,
EEG_C4,EEG_T8,EEG_CP3,EEG_CP4,EEG_P3,EEG_Pz,EEG_P4,EEG_PO7,EEG_PO8,
EEG_Oz`` (16 channels)
``--latency-align``  OFF
``--artifact-reject``  OFF
``--output ./cb_live_base_model_studyf.pkl``

How it fits in the pipeline
---------------------------
Standalone, click-runnable. Imports the main training script
``cb_train_dataset_model`` and overrides its CLI defaults to produce a
deterministic 16-channel pilot artefact. The output .pkl is consumed
by the Study F cross-cohort evaluator (``cb_studyf_test.py`` /
``cb_studyf_test_parallel.py``).

Usage
-----
Click Run on this file in PyCharm. Wall time roughly 45–90 minutes
(slightly longer than the 2-channel refit because xDAWN spatial
filtering benefits from more input channels). Produces a single new
file; does not modify others.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))


# 16-channel intersection of Study A's full montage and Study F's recording set.
# Verified empirically by inspecting one EDF from each study via mne.io.read_raw_edf.
STUDYF_CHANNEL_SET = ",".join([
    "EEG_F3", "EEG_Fz", "EEG_F4",
    "EEG_T7", "EEG_C3", "EEG_Cz", "EEG_C4", "EEG_T8",
    "EEG_CP3", "EEG_CP4",
    "EEG_P3", "EEG_Pz", "EEG_P4",
    "EEG_PO7", "EEG_PO8",
    "EEG_Oz",
])


def main() -> int:
    out_path = THIS_DIR / "cb_live_base_model_studyf.pkl"
    forced_argv = [
        sys.argv[0],
        "--data-folder", str(THIS_DIR / "EDF"),
        "--pattern", "**/*.edf",
        "--eeg-channels", STUDYF_CHANNEL_SET,
        "--output", str(out_path),
        # c0_minimal: NO --latency-align, NO --artifact-reject. Same defaults
        # as cb_refit_live_model.py — this just changes the channel set.
    ]
    print("=" * 72)
    print("  cb_refit_for_studyf.py — 16-channel c0 refit for ALS cross-cohort eval")
    print("=" * 72)
    print(f"  Data folder:   {forced_argv[2]}")
    print(f"  Glob pattern:  {forced_argv[4]}")
    print(f"  EEG channels:  {STUDYF_CHANNEL_SET.count(',') + 1} channels")
    print(f"                 {STUDYF_CHANNEL_SET}")
    print(f"  Output:        {forced_argv[8]}")
    print(f"  Latency align: OFF (c0_minimal — universal winner per §6)")
    print(f"  Artefact rej:  OFF (regresses under both CV protocols)")
    print(f"  Note: the 4-channel cb_live_base_model_all_eeg.pkl is NOT overwritten.")
    print("=" * 72)

    # Backup any existing 16-channel artefact (if this is a re-run).
    if out_path.exists():
        backup = out_path.with_suffix(
            f".pre_refit_{int(time.time())}.pkl"
        )
        try:
            backup.write_bytes(out_path.read_bytes())
            print(f"  Backed up existing artefact to: {backup.name}")
        except Exception as e:
            print(f"  WARNING: failed to back up existing artefact: {e}")

    sys.argv = forced_argv
    import cb_train_dataset_model as base_train
    t0 = time.time()
    rc = int(base_train.main())
    wall = time.time() - t0
    print()
    print("=" * 72)
    print(f"  cb_refit_for_studyf.py done | wall={wall:.1f}s | rc={rc}")
    if rc == 0 and out_path.exists():
        print(f"  Artefact written: {out_path}")
        print(f"  Size: {out_path.stat().st_size / 1024:.1f} KB")
        print(f"  Next: click Run on cb_studyf_test.py")
    print("=" * 72)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
