# Cross-session, open-set evaluation of few-channel EEG personal information on M3CV

Code for the manuscript *Cross-Session, Open-Set Evaluation of Few-Channel EEG Personal Information: Channel Selection, Lightweight Embeddings and Anti-Spoofing on M3CV* (S. O. Hameed, A. I. Shihab, University of Baghdad).

## Data

The M3CV database (Huang et al., 2022, *NeuroImage* 264, 119666), distributed through the Kaggle competition
[eeg-biometric-competition](https://www.kaggle.com/competitions/eeg-biometric-competition). The data are not included here; accept the competition terms and attach the data to a Kaggle notebook, or download them locally.

## Files

| File | Purpose |
|---|---|
| `eeg_auth_m3cv.py` | Framework and run-3 experiments: preprocessing, GA channel selection, LiteEEG-ID, baselines, PAD, Tables 3–8 |
| `stage2.py` | Stage-2 controls: GA vs random subsets, matched stride, EEGNet 150 epochs, reference-pair search, enrolment replay |
| `stage3.py` | Experiments requested in review: nested GA, 5 folds × 3 seeds, common hop/trials/reference, random k = 3 and 4 controls, within-session and source-only conditions, open-set DIR at FPIR, spectral baselines, PAD probe counts, subject-level bootstrap |
| `notebooks/` | The Kaggle notebooks used for run 3, stage 2 and stage 3 |

## Run

Kaggle (GPU), using `notebooks/M3CV_stage3.ipynb`, or locally:

```bash
pip install -r requirements.txt
python stage3.py --root <path to M3CV data> --out s3 --smoke   # quick check
python stage3.py --root <path to M3CV data> --out s3            # full run, resumable
python stage3.py --out s3 --report                               # tables -> s3/stage3_report.md
```

`stage3.py` imports `eeg_auth_m3cv.py` from the same folder. Every finished job is saved immediately, so a re-run skips completed jobs. The run writes a manifest (fold roles, seeds, trial and window counts, GA runs and tie-break, thresholds, software versions) next to the results.

## Protocol summary (stage 3)

The 20 subjects with a labelled session 2 are permuted with seed 0 and split into 5 folds of 4. In fold *f*, fold *f* is the test-unknown group and fold *f*+1 the dev-unknown group; both are excluded from training, channel selection and the gallery. Session 1 is split by trial order (75 % training, 25 % source validation); session 2 is split into tuning and test halves. All montages use 2-s windows with a 1000-sample hop and artefact rejection on all 64 channels.

## Citation

Please cite the paper once published. [citation to be added]

## Licence

[licence to be chosen by the authors before release]
