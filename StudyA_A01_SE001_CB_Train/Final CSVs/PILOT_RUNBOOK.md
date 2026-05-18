# Live Pilot Runbook — Step-by-Step Recording Day

**Goal:** validate F4 (commercial-headset pilot) and A1 (blink-driven backspace) outline objectives by running one or more closed-loop sessions on the OpenBCI Cyton with a 19-channel 10-20 cap.

**Total time per session:** ~45–60 minutes (15 min setup, 30 min recording, 10 min debrief).

**Pre-conditions** (already done — sanity-check before starting):
- `cb_live_base_model_pilot.pkl` exists at workspace top (2-channel Cz+Pz, 194.7 KB).
- `cb_live_cyton_gui.py` has `HARDCODED_MODEL_ARTIFACT_PATH = "cb_live_base_model_pilot.pkl"` near line ~117.
- `cb_eog_blink.py` self-test passes (synthetic 6/6 detection).
- Forms in `Final CSVs/pilot_forms/` are printed (3× sets of 01/02/04, 1× of 03).

---

## PHASE 0 — Day-of preparation (10 min)

### 0.1 Open Terminal and prevent sleep

```
caffeinate -i -s
```

Leave that Terminal window open for the entire pilot. Ctrl-C only when fully done.

### 0.2 Open a second Terminal for command runs

You'll use this one for the verification commands below. Position it visibly so you can read its output during setup.

### 0.3 Confirm the workspace folder

```
cd "/Users/omertariksuliman/Library/CloudStorage/OneDrive-CityStGeorge's,UniversityofLondon/BCI_Data(restored)/bigP3BCI/StudyA_A01_SE001_CB_Train"
pwd
```

The `pwd` should print `.../StudyA_A01_SE001_CB_Train`. If it doesn't, fix the cd before continuing.

### 0.4 Verify all required files exist

```
ls -la cb_live_base_model_pilot.pkl cb_live_cyton_gui.py cb_eog_blink.py
ls -la "Final CSVs/PILOT_PROTOCOL.md"
```

All four should print file lines, not "No such file or directory".

### 0.5 Confirm no stale Python processes

```
pgrep -fl cb_live_cyton_gui
pgrep -fl cb_evaluate_offline
```

Both should return nothing. If either shows a running process, kill it with `kill <PID>` before continuing — only one process can hold the Cyton serial port.

---

## PHASE 1 — Hardware setup (15 min)

### 1.1 Cap and electrode placement

1. Position the 10-20 cap on the subject's head, centred. Confirm the cap's GND electrode sits on the forehead between Fp1 and Fp2, and REF sits mid-parietal between Cz and Pz.
2. Skin prep at each active electrode site: wipe with isopropyl, light abrasion if dry. Apply saline / electrolyte gel sparingly to avoid bridging.
3. Connect electrode clip leads to:
   - **Cyton ch 1** → Fp1 (blink)
   - **Cyton ch 2** → Fp2 (blink)
   - **Cyton ch 7** → Cz (speller signal)
   - **Cyton ch 8** → Pz (speller signal)
   - **Cyton BIAS pin** → cap GND wire
   - **Cyton SRB pin** → cap REF wire
4. Channels 3–6: leave unused.

### 1.2 Connect Cyton to laptop

Plug in the Bluetooth dongle (or serial cable). Confirm in Terminal:

```
ls /dev/cu.usbserial-* 2>/dev/null
```

Should print `/dev/cu.usbserial-DP05IJKB`. If nothing, re-seat the dongle.

### 1.3 Power on the Cyton

Flip the switch to PC. Battery LED should be solid green (not blinking).

---

## PHASE 2 — Signal-quality sanity check via OpenBCI GUI (10 min)

### 2.1 Launch OpenBCI GUI

Open the **OpenBCI GUI** desktop app (the one from OpenBCI Inc., not your custom pipeline). Connect to the Cyton via the GUI's Streamer panel.

### 2.2 Impedance check

In the GUI's Hardware panel, run impedance check on each of channels 1, 2, 7, 8. Target: **< 30 kΩ each**. If any channel reads > 50 kΩ, re-prep that site (more saline, hair parting, re-clip) until clean.

Record the final impedance values on form `02_session_results_sheet.docx`.

### 2.3 Time-series sanity (60 s)

Open the GUI's Time Series widget. With the subject seated still:
- **0–30 s eyes open**: confirm clean baseline on Cz/Pz (~10 µV background, no large drift).
- **30–45 s deliberate blinks (3×)**: confirm large positive deflections (>50 µV) on Fp1 and Fp2.
- **45–60 s clenched jaw briefly**: confirm broad-spectrum EMG noise across all channels — this is the artefact you're testing for, NOT signal you want during actual typing.

### 2.4 Save impedance screenshot

Cmd+Shift+4, drag a box around the impedance panel, save the .png to `Final CSVs/pilot_screenshots/` (create the folder if it doesn't exist).

```
mkdir -p "Final CSVs/pilot_screenshots"
```

### 2.5 Quit OpenBCI GUI completely

**Cmd+Q** (NOT close-window). Verify with:

```
pgrep -fl OpenBCI
```

Must return nothing. If it returns a PID, the GUI is still holding the serial port — quit again or `kill <PID>`.

---

## PHASE 3 — Launch the live pipeline (5 min)

### 3.1 Start screen recording

Cmd+Shift+5 → "Record Selected Portion" → drag a frame around where the PyCharm window will appear. Click "Record". The recording will save to your Desktop or to `~/Movies/Screen Recordings/` automatically.

### 3.2 Click Run on cb_live_cyton_gui.py

In PyCharm, open `cb_live_cyton_gui.py` (workspace top), click Run. The startup dialog appears — confirm:
- **Connection mode:** Serial
- **Serial port:** `/dev/cu.usbserial-DP05IJKB`
- **Model artifact:** `cb_live_base_model_pilot.pkl` (already hardcoded as default)
- **Electrode map:** `Fp1:1,Fp2:2,Cz:7,Pz:8` (paste this into the field if it's empty)
- **Enable blink detector:** ON
- **Blink channels:** `1,2`
- **Blink threshold (µV):** 80

Click OK.

### 3.3 Confirm pipeline-active status messages

Watch the PyCharm Run console. You should see in order (within ~30 seconds):

```
Connected to Cyton on /dev/cu.usbserial-DP05IJKB | fs=250.0Hz | ...
Recording raw EEG stream → pilot_session_YYYYMMDD_HHMMSS.csv
Blink detector active on channels [1, 2] (thr=80.0uV, debounce=0.40s)
Connected. Warming up EEG stream...
Starting calibration...
```

If any of these are missing:
- No "Recording raw EEG stream" → `enable_eeg_recording=False`. Abort, set to True, retry.
- No "Blink detector active" → `enable_blink_detector=False`. Abort, set to True, retry.
- "Channel order mismatch" or "Dataset model not found" → check model artefact path matches the one in the workspace.

---

## PHASE 4 — Recording session (~30 min)

Follow the five-phase per-session pattern in `PILOT_PROTOCOL.md` §3. Use form `02_session_results_sheet.docx` to record metrics by hand as you go.

### 4.1 Warm-up (60 s)
- Subject sits still, eyes open, fixates on screen centre. Confirm EEG stream is non-flat in the GUI.
- Subject performs **3 voluntary blinks** at second 30. Status bar should print `Blink → backspace (total blinks: 1)`, `(total blinks: 2)`, `(total blinks: 3)`.

### 4.2 Calibration (3–5 min)
- Calibration block runs automatically: 10 calibration targets × 2 rounds.
- Subject focuses on the indicated target character during each calibration trial.
- Status bar prints `Calibrating... thr=X.XXX, mu_t=X.XXX, mu_nt=X.XXX` at end. **Threshold should be > 1.0**. If it's < 0.5, the SWLDA model is mis-aligned — abort, re-check electrodes, restart.
- Record `thr`, `mu_t`, `mu_nt` on form 02.

### 4.3 Typing block (10–20 min)
For each target string in form `03_target_strings.docx` (in order):
1. Display the target page on a side stand for the subject to read.
2. Tell subject: *"Focus on each character in turn, in order. If a wrong character is selected, blink once to delete it and re-flash that character."*
3. Note start time, run the typing block.
4. Note end time. Record decoded text exactly as typed by the speller.
5. Compute char accuracy = correct / total characters, sec/char = (end − start) / total selections.

### 4.4 Blink validation (2 min)
- Subject types one extra short string ("HI" or "CITY"), with a **deliberate blink** at the end of every character to delete it.
- Expected: every character is selected, then immediately removed by blink-backspace. Final typed text should be empty.
- Count: blinks performed (subject self-reports), blinks detected (status bar counter), blinks correctly resulting in backspace.

### 4.5 Subjective debrief (5 min)
- Hand subject form `04_debrief_questionnaire.docx` and a pen.
- Subject fills it in independently (don't lead).

---

## PHASE 5 — Post-session cleanup (5 min)

### 5.1 Stop screen recording

Cmd+Shift+5 → Stop. Save the .mov as `pilot_session_YYYYMMDD_S<N>.mov` next to the protocol forms.

### 5.2 Stop the live runner

Click the stop button in PyCharm or close the Cyton GUI window. The console will print `Live decoding stopped`.

### 5.3 Confirm raw EEG was saved

```
ls -la pilot_recordings/pilot_session_*.csv
```

The newest file should be present with size ≥ a few MB (typical: 50–150 MB for 30 min). If the file is empty or absent, check the screen recording for status-bar errors and note in form 02.

### 5.4 Move new artefacts into the writing zone

```
mkdir -p "Final CSVs/pilot_recordings"
mv pilot_recordings/pilot_session_*.csv "Final CSVs/pilot_recordings/"
```

### 5.5 Scan filled-in forms

PDF-scan forms 02 and 04 (and the impedance screenshot from §2.4 if not already saved). Save them in `Final CSVs/pilot_screenshots/` with descriptive names like `S<N>_results_sheet.pdf`.

### 5.6 If running multiple sessions

Repeat Phases 1–5 for each session. Number them S1, S2, S3 in filenames. Allow 30 min between sessions for the subject to rest.

---

## What to paste back to me when done

After all sessions are complete, paste the following so I can draft §6.10:

1. The contents of each filled-in form `02_session_results_sheet.docx` (or photos of the handwritten ones).
2. Any unusual status-bar messages from the PyCharm console.
3. Whether the blink-driven backspace worked as expected (Y/N/Partial per session).
4. Subjective takeaways from form `04_debrief_questionnaire.docx`.

I'll then write the §6.10 prose, plug headline accuracy/ITR numbers into the dissertation, and re-render the docx.

---

## Quick reference — commands cheat sheet

```bash
# Start of day
cd "/Users/omertariksuliman/Library/CloudStorage/OneDrive-CityStGeorge's,UniversityofLondon/BCI_Data(restored)/bigP3BCI/StudyA_A01_SE001_CB_Train"
caffeinate -i -s   # leave running in a separate Terminal

# Verify pre-conditions
ls -la cb_live_base_model_pilot.pkl cb_live_cyton_gui.py cb_eog_blink.py
pgrep -fl OpenBCI       # must return nothing before launching live runner
ls /dev/cu.usbserial-*  # must show DP05IJKB

# After OpenBCI GUI sanity check, before launching live runner
pgrep -fl OpenBCI       # must return nothing — Cmd+Q, not close-window

# Launch (in PyCharm, click Run on cb_live_cyton_gui.py)

# After session
ls -la pilot_recordings/pilot_session_*.csv
mkdir -p "Final CSVs/pilot_recordings"
mv pilot_recordings/pilot_session_*.csv "Final CSVs/pilot_recordings/"
```

---

## Common things that go wrong

| Symptom                                  | Cause                                  | Fix                                                    |
|------------------------------------------|----------------------------------------|--------------------------------------------------------|
| `BoardShim::prepare_session` error       | OpenBCI GUI still running              | Cmd+Q OpenBCI GUI completely, retry                    |
| "Dataset model not found"                | Wrong model_artifact_path              | Confirm `cb_live_base_model_pilot.pkl` in workspace top |
| "Channel order mismatch"                 | Wrong electrode_map_csv                | Set to `Fp1:1,Fp2:2,Cz:7,Pz:8`                          |
| Calibration threshold near 0             | High impedance, poor signal            | Re-prep electrodes, re-saline, re-run                  |
| No blinks detected during warm-up        | Threshold too high / dry Fp1/Fp2       | Lower `blink_threshold_uv` to 50–60, re-saline         |
| Backspace fires without real blinks      | Threshold too low / EMG noise          | Raise `blink_threshold_uv` to 100–120                  |
| Bluetooth marker miss > 5%               | Range or interference                  | Switch to wired serial; remove 2.4 GHz devices nearby  |
| Mac sleeps mid-session                   | `caffeinate` not running               | Open new Terminal, `caffeinate -i -s`, leave open      |

---

*Last updated for the 2-channel pilot configuration. Print this single page or keep it on a tablet next to the laptop during recording.*
