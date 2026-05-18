# Live OpenBCI Cyton Pilot — Recording Protocol

**Project:** EG3000 P300 BCI Speller (Omer Suliman)
**Hardware:** OpenBCI Cyton 8-channel + dry / saline electrodes
**Submission deadline:** May 18, 2026 (run pilot any time before then)
**Validates outline objectives:** F4 (commercial-headset pilot) and A1 (hybrid input — blink-driven backspace)
**Production configuration:** c0_minimal — universal winner across both LOSO and LOSubO (§6.5). Live model artefact: `cb_live_base_model_pilot.pkl` (2-channel Cz+Pz refit on the 65-session pool, matching the 10-20 cap's electrode set). The `HARDCODED_MODEL_ARTIFACT_PATH` in `cb_live_cyton_gui.py` already points at this file by default.

---

## 0. Before the recording day

**Software state (already done — sanity-check before recording):**
- [x] Ablation re-run on 65-session pool (`cb_evaluate_offline.py`) — completed; canonical CSVs in workspace.
- [x] Live model artefact re-fit on 65-session pool — completed via `cb_refit_for_pilot.py`. `cb_live_base_model_pilot.pkl` is the 2-channel (Cz, Pz) c0-flagged artefact (no latency-align, no artefact-reject), 194.7 KB, the file `cb_live_cyton_gui.py` will load.
- [x] Blink detector module (`cb_eog_blink.py`) — completed; offline self-test passes 6/6 with 0 false positives.
- [ ] **macOS QuickTime ready for screen recording** (Cmd+Shift+5 → "Record Selected Portion") so the typing session is captured for §6.10 evidence.
- [ ] **`caffeinate -i -s`** in a separate Terminal so safe-sleep doesn't fire mid-recording.

**Hardware state:**
- [ ] OpenBCI Cyton charged. Battery indicator solid green / not blinking.
- [ ] Bluetooth dongle plugged in (or serial cable). Verify `/dev/cu.usbserial-DP05IJKB` (Mac) appears under System Information → USB.
- [ ] Saline / electrolyte gel in date. Cotton balls + isopropyl wipes for skin prep.
- [ ] Quiet room, mains-powered display, distractions off (phone in another room).
- [ ] Have a peer on standby to confirm electrode positions if you're recording on yourself.

**Two-program workflow — read carefully:**
- OpenBCI GUI (the OpenBCI Inc. desktop app) and `cb_live_cyton_gui.py` (your dissertation pipeline) **cannot run at the same time** — they both want exclusive ownership of the serial port to the Cyton.
- The correct sequence is: open OpenBCI GUI first for impedance check and signal-quality sanity (§1), then **quit OpenBCI GUI completely** (Cmd+Q on Mac, not just close-window — close-window leaves the process running), then open `cb_live_cyton_gui.py` for the actual speller session (§2).
- If you launch `cb_live_cyton_gui.py` while OpenBCI GUI is still running, you'll see a `BoardShim::prepare_session` error in the Run console. Fix: Cmd+Q OpenBCI GUI, click Run on the live pipeline again.

---

## 1. Hardware setup — electrode placement

Place electrodes per the international 10-20 system on the standard 19-channel cap. The cap's hard-wired GND electrode sits on the forehead between Fp1 and Fp2, and the hard-wired REF electrode sits mid-parietal between Cz and Pz — both go to the Cyton BIAS / SRB pins respectively. Speller-decoder signal channels are **Cz** and **Pz** (both present on this cap), and blink-detector channels are **Fp1** and **Fp2**. The cap does not have holes at POz or Oz, so the live model was refit on the 2-channel intersection (Cz, Pz only) via `cb_refit_for_pilot.py` — the resulting `cb_live_base_model_pilot.pkl` artefact is what `cb_live_cyton_gui.py` loads.

```
                  Fp1 -- GND -- Fp2     <-- BLINK CHANNELS + cap GND (BIAS)
                   |     |       |
                  F3 -- Fz ---- F4
                  |     |        |
                  C3 -- Cz ----- C4    <-- speller signal: Cz
                   |    |        |
                       REF             <-- cap REF (SRB)
                  |     |        |
                  P3 -- Pz ----- P4    <-- speller signal: Pz
                         |
                       O1  O2          <-- (Oz absent from this cap)
```

**Recommended Cyton channel map** (8 physical channels → roles). This goes into `LiveCytonConfig.electrode_map_csv`:

| Cyton ch | Role          | 10-20 site | Used by                       |
|----------|---------------|------------|-------------------------------|
| 1        | Blink         | Fp1        | `cb_eog_blink.py`             |
| 2        | Blink         | Fp2        | `cb_eog_blink.py`             |
| 3        | (unused)      |            |                               |
| 4        | (unused)      |            |                               |
| 5        | (unused)      |            |                               |
| 6        | (unused)      |            |                               |
| 7        | Speller sig   | Cz         | speller decoder               |
| 8        | Speller sig   | Pz         | speller decoder               |

**Ground (BIAS) and reference (SRB):** the 10-20 cap has hard-wired GND and REF electrodes that go directly to the Cyton's BIAS and SRB pins respectively — you do not place these by hand. **GND** sits on the forehead between Fp1 and Fp2 (so the cap's GND wire goes to the Cyton **BIAS** input). **REF** sits mid-parietal between Cz and Pz on the cap's central midline (so the cap's REF wire goes to the Cyton **SRB** input). Confirm both wires are seated before attempting calibration — without REF the speller cannot produce sensible scores, and without GND the recording will be saturated with mains noise.

**Skin prep checklist:**
- [ ] Wipe each site with isopropyl, light abrasion if dry skin.
- [ ] Apply saline / gel sparingly — too much causes bridge between electrodes.
- [ ] Hair parted away from each site; no electrode resting on hair.
- [ ] All clip leads firmly seated; no dangling cables under tension.

## 1.5. OpenBCI GUI signal-quality sanity check

**Purpose:** verify electrodes, impedances, and signal quality BEFORE handing the device over to `cb_live_cyton_gui.py`. The OpenBCI GUI gives you visual signal traces and per-channel impedance numbers that the BrainFlow path doesn't expose.

- [ ] Launch **OpenBCI GUI** (the desktop app from OpenBCI Inc., not your custom pipeline).
- [ ] Connect to the Cyton (Bluetooth or serial). Confirm "Streaming" status.
- [ ] **Impedance check** — target < 30 kΩ each, run for all 8 channels in turn:
   - Any channel > 50 kΩ: re-prep that site, re-apply saline, re-clip. Re-run impedance until clean.
   - Record final impedance values in the per-session sheet (§7).
- [ ] **Time-series view sanity check (60 seconds):**
   - Subject sits still, eyes open: confirm clean baseline on Cz/Pz, ~10 µV background noise.
   - Subject blinks deliberately 3 times: confirm large positive deflections (>50 µV) on Fp1 and Fp2.
   - Subject clenches jaw briefly: confirm broad-spectrum EMG noise across all channels — this is the artefact you're testing for, *not* signal you want during the actual speller session.
- [ ] **Save a screenshot** of the impedance panel and a 10-second time-series snippet for the §6.10 appendix evidence (Cmd+Shift+4 on Mac, save to `pilot_screenshots/`).
- [ ] **CMD+Q (quit completely)** OpenBCI GUI before proceeding. Closing the window is not enough — the process must fully exit so the serial port is released.

---

## 2. Software setup (in this exact order)

**Prerequisite: OpenBCI GUI must be fully quit (Cmd+Q) so the serial port is released — see §1.5.**

1. **Verify environment**
   ```
   cd <workspace>/bigP3BCI/StudyA_A01_SE001_CB_Train
   ls -la cb_live_base_model_pilot.pkl       # must be dated after the 2-channel refit
   ls -la cb_eog_blink.py cb_live_cyton_gui.py
   pgrep -fl "OpenBCI"                        # must return nothing — GUI quit
   ```

2. **Live config defaults** — `cb_live_cyton_gui.py` already has the right `HARDCODED_*` constants for this pilot. Verify they're set correctly (or override via the startup dialog at runtime):
   - `HARDCODED_SERIAL_PORT = "/dev/cu.usbserial-DP05IJKB"` (Mac) / your COM port (Win)
   - `HARDCODED_MODEL_ARTIFACT_PATH = "cb_live_base_model_pilot.pkl"` (the 2-channel Cz+Pz pilot artefact)
   - In the startup dialog, set `electrode_map_csv = "Fp1:1,Fp2:2,Cz:7,Pz:8"` (matches the 2-channel pilot model + Fp1/Fp2 for blink — channel indices may differ on your physical wiring; adjust to match)
   - `enable_blink_detector = True`
   - `blink_channel_indices_csv = "1,2"`
   - `blink_threshold_uv = 80.0` (lower if your blinks are missed; raise if false-positives)
   - **No latency-align, no artefact-reject** — c0_minimal is the universal winner per §6.5; the live path matches.

3. **Sanity-test blink detector standalone**
   ```
   python3 cb_eog_blink.py        # synthetic self-test, must print PASS
   ```

4. **START SCREEN RECORDING** (Cmd+Shift+5 on Mac → Record Selected Portion → frame the area where the cb_live_cyton_gui window will appear, plus the OS status bar and any terminal output). This is your §6.10 evidence. Do this **before** launching the speller so the entire session is captured from device-connect onward.

5. **Launch the live speller**
   ```
   python3 cb_live_cyton_gui.py
   ```
   Or click Run on the file in PyCharm. The startup dialog asks to confirm settings; press OK. Calibration runs automatically (§3 Phase B).

6. **Confirm raw EEG recording is active.** The status bar will print
   `Recording raw EEG stream → pilot_session_YYYYMMDD_HHMMSS.csv` shortly
   after the board connects. This means BrainFlow's full raw stream
   (16 EEG channels + accelerometer + marker + timestamp at 256 Hz) is
   being saved to `pilot_recordings/` at workspace top — your raw-data
   evidence record for §6.10. If you don't see this line, recording is OFF;
   abort and check that `LiveCytonConfig.enable_eeg_recording` is `True`.

### Printable forms for the recording day

Four printable Word forms are pre-generated in `Final CSVs/pilot_forms/`.
Print one set per session and bring to the bench:

| File | Purpose |
|------|---------|
| `01_pre_session_checklist.docx` | One-page hardware + software + impedance setup checklist |
| `02_session_results_sheet.docx` | Per-session evidence form (fill in by hand) |
| `03_target_strings.docx` | Large-print target pages for the subject to read |
| `04_debrief_questionnaire.docx` | Post-session subjective debrief |

To regenerate after any edit, click Run on `Final CSVs/make_pilot_forms.py`.

---

## 3. Per-session structure

Every session follows the same five-phase pattern.

### Phase A — Warm-up (60 s)
- [ ] Subject seated 60 cm from screen, ambient light moderate, screen brightness max.
- [ ] First 30 s: eyes open, fixate on screen centre. Visual confirmation that EEG stream is non-flat (status bar shows non-zero μV).
- [ ] Second 30 s: subject deliberately performs **3 voluntary blinks**. Confirm status bar registers `Blink → backspace (total blinks: 3)`.

### Phase B — Calibration (3–5 min)
- [ ] In-GUI calibration block runs automatically: 10 calibration targets × 2 rounds.
- [ ] Subject is told the target character at the start of each calibration trial; their job is to focus on it during the flash sequence.
- [ ] Watch the status bar: `Calibrating... thr=0.XXX, mu_t=X.XXX, mu_nt=X.XXX`. The threshold should be > 1.0 by the end of calibration; if it's near 0, the SWLDA model is mis-aligned to this subject and you should restart with re-checked electrodes.
- [ ] Record the final calibration threshold and target/non-target μ values in §7.

### Phase C — Test typing (10–20 min)
For each target string in §6, in order:
- [ ] Read the target string aloud to the subject (or display it on a side card).
- [ ] Tell subject: "Focus on each character in turn, in order, and let the speller pick it up. If a wrong character is selected, **blink once** to delete it and re-flash that character."
- [ ] Run the typing block. Note start time.
- [ ] Record decoded text exactly as produced. Note any blink-driven backspaces.
- [ ] Note end time. Compute sec/char = (end − start) / total selections.

### Phase D — Blink validation block (2 min)
Standalone test of A1 hybrid input. After the regular typing is complete:
- [ ] Subject types one extra short string ("HI" or "CITY"), with **deliberate blink** at the end of every character to delete it.
- [ ] Expected: every character is selected, then immediately removed by the blink-backspace. Final typed text should be empty.
- [ ] Count: blinks performed (subject self-reports), blinks detected (status bar counter), blinks correctly resulting in backspace.

### Phase E — Subjective debrief (5 min)
- [ ] Fatigue (1 = none, 5 = severe): ___
- [ ] Concentration difficulty (1 = easy, 5 = exhausting): ___
- [ ] Did blink-backspace feel natural? (Y / N / partial): ___
- [ ] Free-text comments: _______________________

---

## 4. Targets per pilot day

Three sessions per recording day, scaled by difficulty.

### Day 1 (Apr 28) — System verification
- Goal: confirm end-to-end pipeline works on a single subject.
- 1 session, 1 target string.

| Session | Target string                      | Length | Notes                                  |
|---------|------------------------------------|--------|----------------------------------------|
| D1-S1   | `HELLO WORLD`                      | 11     | Easy — common bigrams, 1 space         |

### Day 2 (Apr 29) — Headline accuracy run
- Goal: produce the headline pilot accuracy / ITR number.
- 2 sessions, graded difficulty.

| Session | Target string                      | Length | Notes                                  |
|---------|------------------------------------|--------|----------------------------------------|
| D2-S1   | `THE QUICK BROWN FOX JUMPS`        | 25     | Medium — pangram fragment              |
| D2-S2   | `BCI SPELLER VALIDATION 2026`      | 27     | Hard — alphanumeric mix incl. digits   |

### Day 3 (Apr 30) — A1 hybrid validation
- Goal: validate the blink-backspace path under realistic conditions.
- 1 typing session + the dedicated blink validation block.

| Session | Target string                      | Length | Notes                                  |
|---------|------------------------------------|--------|----------------------------------------|
| D3-S1   | `LOCKED IN COMMUNICATION`          | 23     | Medium — clinically meaningful phrase  |
| D3-Blink | (validation block only — see §3D)  | —      | Deliberate blink-driven deletion test  |

If time permits, repeat D2-S1 on Day 3 to compute within-session test-retest reliability.

---

## 5. Real-time monitoring — what to watch

Keep these visible during typing:

1. **GUI status bar** — should cycle through "Decoding character N..." / "Selected 'X' (posterior 0.XX)" / occasionally "Blink → backspace".
2. **Posterior floor warnings** — `WARN: avg top posterior 0.XX < 0.55 for last 8 chars` means the EEG signal has degraded; pause and re-check electrodes.
3. **Marker miss diagnostics** — `WARN: marker sync miss #N (X.X% of M events)` with rate > 5% indicates Bluetooth dropout. Move closer to the dongle or switch to wired.
4. **Blink false-positive rate** — if backspace fires during normal sustained gaze (no actual blink), increase `blink_threshold_uv` by 20 µV and re-launch.
5. **Early-stop activity** — `CB_EARLY_STOP_PROB=0.9` is the live dynamic-stopping threshold. If most selections terminate at the minimum-rounds floor (no early stop ever fires), the calibration is too pessimistic and you may want to lower the env var to 0.85.

---

## 6. Failure modes and recoveries

| Symptom                                  | Likely cause                       | Fix                                                           |
|------------------------------------------|------------------------------------|---------------------------------------------------------------|
| Status: "Dataset model not found"        | Wrong artefact path                | Confirm `cb_live_base_model_pilot.pkl` is in folder           |
| Status: "Channel order mismatch"         | electrode_map_csv wrong            | Match config map to physical electrode placement              |
| Calibration threshold near 0             | High-impedance / poor signal       | Re-prep electrodes, re-run calibration                        |
| No characters select                     | Subject not focusing on target     | Brief subject again; pause typing, re-warm                    |
| Backspace firing without blinks          | Threshold too low / EMG noise      | Raise `blink_threshold_uv` to 100–120 µV                      |
| Real blinks not detected                 | Threshold too high / dry electrodes| Lower threshold to 50–60 µV; re-saline Fp1/Fp2                |
| Bluetooth dropout (marker miss > 5%)     | Range / interference               | Switch to wired serial; remove other 2.4 GHz devices nearby   |

---

## 7. Per-session results sheet

Print this once per session and fill in by hand or copy into a notebook.

```
═══════════════════════════════════════════════════════════════
 PILOT SESSION RESULT — D_-S_   Date ____  Time ____  Subject __
═══════════════════════════════════════════════════════════════

 IMPEDANCES (kΩ)
   Fp1 ___   Fp2 ___   Cz ___   Pz ___
   GND (forehead, → BIAS) ___   REF (mid-parietal, → SRB) ___

 CALIBRATION
   Final threshold: ______
   μ target:        ______    μ non-target: ______
   σ target:        ______    σ non-target: ______

 TYPING BLOCK
   Target string:   _________________________________
   Decoded string:  _________________________________
   Char accuracy:   ___ / ___ = _____ %
   Total time:      _____ s
   Sec / char:      _____
   Wolpaw ITR:      _____ bits/min  (N=32, T=above)
   Blink backspaces: ___ (intentional ___ / accidental ___)
   Early-stop usage: ___ / ___ selections terminated early

 SUBJECTIVE
   Fatigue (1-5):       ___
   Concentration (1-5): ___
   Blink natural?       Y / N / partial
   Free comments: __________________________________________

 ENGINEERING NOTES
   Marker miss count:    ___
   Posterior floor warn: Y / N (count: ___)
   Recovered errors:     ___
═══════════════════════════════════════════════════════════════
```

---

## 8. After all pilot sessions

- [ ] Aggregate per-session sheets into a single CSV (`pilot_results.csv`) with columns: `date, session_id, subject, char_accuracy, sec_per_char, itr_bits_per_min, blinks_intentional, blinks_accidental, early_stops, fatigue, concentration`.
- [ ] Add a Chapter 6 sub-section in the dissertation (§6.8 "Live Pilot Validation (F4 + A1)") summarising the headline numbers and the blink-validation results.
- [ ] Save a short anonymised video clip of one typing block (no face visible) for the optional Appendix C demo.
- [ ] Back up the raw BrainFlow recordings to a separate folder (timestamps + electrode map metadata) — these are the only artefacts the dissertation has of the live session that cannot be regenerated.

---

*Last updated: Apr 25, 2026. Source: `PILOT_PROTOCOL.md` next to `cb_live_cyton_gui.py`.*
