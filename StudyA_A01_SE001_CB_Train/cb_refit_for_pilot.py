#!/usr/bin/env python3
"""Refit the c0_minimal SWLDA artefact on a 2-channel (Cz, Pz) montage.

What this script does
---------------------
Thin wrapper around ``cb_train_dataset_model.py`` that fits the
``c0_minimal`` configuration of the SWLDA / xDAWN-LDA pipeline on the
full training-pool of EDF recordings, restricted to two EEG channels
(``EEG_Cz`` and ``EEG_Pz``). The fitted artefact is written to
``cb_live_base_model_pilot.pkl``. A distinct output filename is used so
the multi-channel base artefacts produced by the other refit scripts
(``cb_refit_for_studyf.py``) are not overwritten.

Why it exists
-------------
Live recording with an OpenBCI Cyton via a standard 19-electrode 10-20
EEG cap typically exposes only a subset of the channels the offline
pipeline was trained on. Cz and Pz are the classical minimum montage
for P300 spellers (Farwell & Donchin, 1988) and are the most reliable
intersection between a 10-20 cap and the 8-channel Cyton, so this
artefact targets a live setup where only those two channels are
connected. Refitting on the same 2-channel subset that the live runner
will see avoids the channel-mismatch failure mode where the loaded
model expects channels that aren't physically present.

Forced flags (match c0_minimal)
-------------------------------
``--eeg-channels EEG_Cz,EEG_Pz``  the two pilot channels
``--latency-align``               OFF
``--artifact-reject``             OFF
``--output ./cb_live_base_model_pilot.pkl``

Trade-off
---------
Dropping POz and Oz removes the parietal-occipital contribution to
P300 amplitude estimation. The resulting artefact is intended for a
live demonstration of the end-to-end pipeline, not for benchmarking
character accuracy at the level of the full-channel offline result.

How it fits in the pipeline
---------------------------
Standalone, click-runnable. Imports the main training script
``cb_train_dataset_model`` and overrides its CLI defaults to produce a
deterministic, dissertation-consistent pilot artefact. The output
.pkl is consumed by ``cb_live_cyton_gui.py`` at runtime.

Usage
-----
Click Run on this file in PyCharm. Wall time roughly 25–35 minutes,
faster than the multi-channel refit because the feature dimensionality
is halved. Produces a single new file; does not modify others.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))


# 2-channel set: the intersection of the user's 10-20 cap electrode positions
# with the offline c0 model's input channels. Verified by inspecting the
# 19-channel cap diagram (Fp1, Fp2, F3, Fz, F4, F7, F8, T3, C3, Cz, C4, T4,
# T5, P3, Pz, P4, T6, O1, O2 — no POz, no Oz).
PILOT_CHANNEL_SET = "EEG_Cz,EEG_Pz"


def main() -> int:
    out_path = THIS_DIR / "cb_live_base_model_pilot.pkl"
    forced_argv = [
        sys.argv[0],
        "--data-folder", str(THIS_DIR / "EDF"),
        "--pattern", "**/*.edf",
        "--eeg-channels", PILOT_CHANNEL_SET,
        "--output", str(out_path),
        # c0_minimal: NO --latency-align, NO --artifact-reject. Same defaults
        # as cb_refit_live_model.py — this just changes the channel set.
    ]
    print("=" * 72)
    print("  cb_refit_for_pilot.py — 2-channel c0 refit for live OpenBCI pilot")
    print("=" * 72)
    print(f"  Data folder:   {forced_argv[2]}")
    print(f"  Glob pattern:  {forced_argv[4]}")
    print(f"  EEG channels:  {PILOT_CHANNEL_SET.count(',') + 1} channels")
    print(f"                 {PILOT_CHANNEL_SET}")
    print(f"  Output:        {forced_argv[8]}")
    print(f"  Latency align: OFF (c0_minimal — universal winner per §6)")
    print(f"  Artefact rej:  OFF (regresses under both CV protocols)")
    print(f"  Note: cb_live_base_model_all_eeg.pkl (4-channel) and")
    print(f"        cb_live_base_model_studyf.pkl (16-channel) are NOT touched.")
    print("=" * 72)

    # Backup any existing 2-channel artefact (if this is a re-run).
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
    print(f"  cb_refit_for_pilot.py done | wall={wall:.1f}s | rc={rc}")
    if rc == 0 and out_path.exists():
        print(f"  Artefact written: {out_path}")
        print(f"  Size: {out_path.stat().st_size / 1024:.1f} KB")
        print()
        print(f"  Next: edit cb_live_cyton_gui.py HARDCODED_* block to point")
        print(f"        model_artifact_path at this file before the live pilot:")
        print(f"          model_artifact_path = '{out_path.name}'")
        print(f"        Or pass via the startup dialog.")
    print("=" * 72)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
