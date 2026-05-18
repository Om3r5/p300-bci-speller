# P300 BCI Speller — CB and RC Pipelines

End-to-end pipelines for a P300 event-related-potential brain–computer interface (BCI) speller, evaluated on the bigP3BCI dataset (Mainsah et al., PhysioNet 2025). The repository contains two paradigm implementations side-by-side:

- **Checkerboard (CB)** — Python and MATLAB pipeline with character- and sentence-level language-model augmentation, cross-cohort ALS evaluation, and an OpenBCI Cyton live deployment stack.
- **Row-Column (RC)** — MATLAB-only pipeline used for the earlier paradigm comparison reported in the dissertation poster.

This codebase accompanies the EG3000 final-year dissertation *"EEG-Based BCI Speller Using P300 Signals for Augmentative Communication: A Modelling and Validation Approach"* (City St George's, University of London).

## Headline results

- **0.583** held-out character accuracy on 65 unseen EDF sessions (CB pipeline, single-shot, no per-subject tuning).
- **45.34 / 41.46 bits/min** word-row-augmented Information Transfer Rate under LOSO and strict LOSubO respectively — within the published 40–45 bits/min P300 CB speller range.
- **Two reproducible negative results** documented: (i) naive character-LM Bayesian rescoring is at best neutral across all ablation cells; (ii) the dictionary + combo word-reconstruction path collapses sentence-LM performance by more than 12 percentage points through word-boundary destruction.
- A 4,160-fold-variant ablation grid (8 configs x 4 LM variants x 65 sessions x 2 cross-validation protocols) with Holm-Bonferroni-corrected p-values is released alongside the analysis CSVs.

## Repository layout

```
bigP3BCI/
├── .gitignore
├── README.md
├── StudyA_A01_SE001_CB_Train/      # CB Python + MATLAB pipeline
│   ├── cb_*.py                     # decoder, evaluators, LMs, GUIs
│   ├── cb_*_with_llm.csv           # held-out and Study F results with LLM
│   ├── requirements.txt
│   ├── MATLAB/                     # author's own MATLAB scripts
│   │   ├── Classification_CB.m
│   │   ├── Complete_Pipeline_Testing_CB.m
│   │   ├── Final_CB_Pipeline.m
│   │   ├── Improved_CB_Pipeline.m
│   │   └── Visualisation_CB.m
│   └── Final CSVs/                 # analytical outputs cited in dissertation
│       ├── cb_ablation_*.csv
│       ├── cb_heldout_test_*.csv
│       ├── cb_itr_summary.csv
│       ├── cb_stats_*.csv
│       ├── cb_statistical_rigour.py
│       ├── PILOT_PROTOCOL.md
│       └── PILOT_RUNBOOK.md
└── StudyA_A01_SE001_RC_Train/      # RC MATLAB pipeline
    ├── Classification_RC.m
    ├── Complete_Pipeline_Testing_RC.m
    └── Visualisation_RC.m
```

## Data — bigP3BCI

The raw EEG recordings are **not redistributed** in this repository. They are available from PhysioNet under the dataset provider's licence:

> B. Mainsah, C. Fleeting, T. Balmat, E. Sellers, and L. Collins, "bigP3BCI: an open, diverse and machine-learning-ready P300-based brain-computer interface dataset," PhysioNet, v1.0.0, May 2025, doi: [10.13026/ckte-3g83](https://doi.org/10.13026/ckte-3g83).

After downloading, place the EDF files into the following folders:

- `StudyA_A01_SE001_CB_Train/EDF/` (Study A training pool)
- `StudyA_A01_SE001_CB_Train/EDF test/` (Study A held-out test pool)
- `StudyA_A01_SE001_CB_Train/EDF_Test_ALS/` (Study F ALS cross-cohort)

The CB pipeline's `cb_config.py` documents the expected layout.

## Installation

### Python (CB pipeline)

Tested on Python 3.10, macOS 14, Apple Silicon. From the repository root:

```
cd StudyA_A01_SE001_CB_Train
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional: for the Tier-2 end-of-message LLM correction, set `OPENAI_API_KEY` in the environment or place an `openai_api_key.txt` file next to `cb_llm_sentence.py`. The pipeline runs fully without an API key — Tier-2 correction is then skipped.

### MATLAB (CB and RC pipelines)

Both pipelines depend on the open-source [BioSig](http://biosig.sourceforge.net/) toolbox for EDF reading. Install BioSig from its canonical source; it is intentionally not redistributed here.

## Quick start (CB pipeline)

After the data is in place and the Python environment is active:

```
python cb_evaluate_offline.py
python cb_heldout_test.py
python cb_studyf_test.py
python "Final CSVs/cb_statistical_rigour.py"
```

The `RUN_*` configuration block at the top of `cb_evaluate_offline.py` selects mode (full ablation versus quick smoke), CV protocol (LOSO versus strict LOSubO), and parallelism level. The harness writes per-session and per-subject CSVs into `Final CSVs/` for downstream analysis.

For the live OpenBCI Cyton speller GUI:

```
python cb_live_cyton_gui.py
```

`PILOT_PROTOCOL.md` and `PILOT_RUNBOOK.md` document the recording procedure used for the live-pilot session reported in section 6.7 of the dissertation.

## Citation

If you use any part of this code, please cite the bigP3BCI dataset paper (reference above) and, for the pipeline itself, the accompanying dissertation:

> O. T. Suliman, "EEG-Based BCI Speller Using P300 Signals for Augmentative Communication: A Modelling and Validation Approach," EG3000 Final-Year Dissertation, City St George's, University of London, 2026.

## Licence

All code authored by the dissertation author is released under the MIT licence. Third-party dependencies — including the bigP3BCI dataset and the BioSig MATLAB toolbox — retain their original licences and are linked to their canonical sources above.

## Contact

Omer Tarik Suliman — dr.omer2004@live.com

Supervisor: Soheil Ahmadi
