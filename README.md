# Fairness and Bias in Machine Learning Credit Scoring

Code and outputs for the dissertation "Fairness and Bias in Machine Learning Credit Scoring: An Empirical Analysis of Bias Mitigation and Accuracy–Fairness Trade-offs" (MIT, Miva Open University).

## Contents

| Folder | What it holds |
|---|---|
| `code/` | The 12 Python scripts, in the form they were run |
| `data/` | The two raw UCI archives: Default of Credit Card Clients and Statlog German Credit |
| `outputs/data-preparation-and-baselines/` | Prepared data, the five splits, audits, baseline models, predictions and fairness results |
| `outputs/mitigation-and-analysis/` | Mitigation results for all five splits, the age cut-off 30 and SMOTE-NC checks, stability results, and the Chapter 4 and 5 tables (CSV) and figures (PNG) |
| `documents/` | The code with its output, as a Jupyter notebook and as a Word document |
| `outputs/rerun-log-part1.txt`, `outputs/rerun-log-part2.txt` | Log of a complete rerun from the raw data |

## Run order

| No. | Script | Purpose |
|---|---|---|
| 1 | `01_prepare_audit.py` | Prepares and audits both datasets and writes the five stratified splits |
| 2 | `baseline_components.py` | Encoding, class weighting and fairness functions (imported by other scripts) |
| 3 | `02_run_baselines.py` | Tunes and fits the five baseline models |
| 4 | `mit.py` | The six mitigation techniques and evaluation functions (imported by other scripts) |
| 5 | `run_mit.py` | Runs the baselines and mitigation for one dataset, attribute, split and age cut-off |
| 6 | `smote.py` | SMOTE-NC sensitivity analysis |
| 7 | `stability.py` | SHAP and LIME stability over ten retrains (Kendall's W) |
| 8 | `ch4.py` | Chapter 4 statistics and figures |
| 9 | `ch5_analysis.py` | Combines results and computes paired bootstrap intervals |
| 10 | `ch5_robust.py` | Five-split robustness and sensitivity summaries |
| 11 | `ch5_stab.py` | Stability table and figure |
| 12 | `ch5_figs.py` | Remaining Chapter 5 tables and figures |

The mitigation runs used were:

```
python run_mit.py german age
python run_mit.py taiwan sex
python run_mit.py taiwan age
python run_mit.py DATASET ATTRIBUTE --seed S --boot 0     # S = 43, 44, 45, 46
python run_mit.py german age --age-cutoff 30
python run_mit.py taiwan age --age-cutoff 30
python stability.py german age
python stability.py taiwan sex
```

## Requirements

Python 3.13 with the library versions in `requirements.txt`.

The scripts contain the folder paths of the machine on which they were run (`/tmp/claude-0/...` and `/mnt/user-data/uploads/...`). Change these to your local folders before running.

## Note on German Credit foreign-worker coding

The Statlog German Credit file codes attribute A20 in reverse (Grömping, 2019): A201 should read "not a foreign worker" and A202 "foreign worker". The scripts and saved outputs keep the original UCI labels, so in them "yes"/"Foreign worker" refers to the 963 applicants who were not foreign workers and "no"/"Not a foreign worker" to the 37 who were. The dissertation reports the corrected labels. Only the labels are affected; every numerical result is unchanged.

## Reproducibility

The whole pipeline was rerun from the raw archives on 26 November 2026 with the versions above. All 83 result files matched the saved outputs exactly, and all nine figures were pixel-identical.
