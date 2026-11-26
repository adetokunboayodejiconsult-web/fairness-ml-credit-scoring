# Credit-scoring fairness — version 3, stages 1 and 2

This package contains executed preparation/data audits and ten fitted first-split baseline models. See BASELINE_METHODS.md for modelling details, limitations and instructions. Fairness bootstrap intervals are included. Mitigation, explanations and five-split robustness have not been executed. The original thesis and archives remain unchanged.

## Run

Install Python dependencies from requirements.txt. Place both original ZIP archives in an input directory, then run:

```bash
python 01_prepare_audit.py --input-dir /path/to/archives --output-dir outputs
```

The included outputs were generated with seeds 42–46. Source SHA256 checksums, categorical predictor lists and actual dependency versions are recorded in outputs/protocol.json and outputs/environment.json. Row IDs are zero-based source-row positions, not scoring inputs. Split files join to feature, outcome and protected-attribute files by row_id.

## Verified findings

| Item | Taiwan | German |
|---|---:|---:|
| Records | 30,000 | 1,000 |
| Default/bad-risk records | 6,636 | 300 |
| Default/bad-risk proportion | 22.12% | 30.00% |
| Raw missing cells | 0 | 0 |
| Repeated records after excluding ID | 35 | 0 |
| Predictors before encoding | 22 | 17 |
| Training / validation / test | 21,000 / 4,500 / 4,500 | 700 / 150 / 150 |

Credit-card education codes 0, 5 and 6 are merged into 4; marriage code 0 into 3. Repayment codes -2 and 0 remain separate categorical levels. Protected attributes are held outside X. German A9 is dropped entirely. German raw class 2 becomes default=1; raw class 1 becomes default=0.

Payment-to-bill ratio uses five available pairs: PAY_AMT1/BILL_AMT2 through PAY_AMT5/BILL_AMT6, excluding nonpositive denominators. This operationalises the thesis's previous-month rule. There is no March bill for the April payment. The mean is undefined for 1,406 records; these remain missing pending fold-specific median imputation. Do not replace them with a global mean or silently treat them as zero.

The first split contains 86 Taiwan predictor patterns that appear in more than one partition. This does not prove duplicate people, but may affect evaluation independence. All observations are retained under the thesis protocol. A group-by-pattern splitting sensitivity analysis should accompany final results; do not claim the present splits eliminate this risk.

## Provisional decisions and modelling gates

1. The thesis does not name the primary protected attribute for splitting. Stage 1 provisionally uses sex for Taiwan and age for German; review before freezing final experiments. Splitting stratifies outcome jointly with that attribute, not with all secondary attributes. Small secondary groups therefore require separate checks in group_audit.csv.
2. Age groups follow the explicit table: under 25 versus 25 and over. Training-set non-default rates alone define the reference/privileged group. Ties are recorded as undefined. Labels reflect this operational definition, not a legal or social assertion.
3. Use favourable decisions (predicted non-default) for DPD and DIR. Preserve default=1 for predictive recall/precision and error-rate reporting. Freeze the signed/absolute DPD convention before model fitting; use absolute gaps for EOD. Undefined denominators must be reported, not set to zero.
4. Fit imputation, numeric binning and supervised WoE separately inside each CV training fold. Do not precompute WoE on the full training set before cross-validation. No learning transformations have yet been fitted here.
5. Adversarial Debiasing is a separate neural classifier, not a wrapper around all five baselines. Include a comparable unmitigated neural-network control and identify it separately. LDA remains excluded from Exponentiated Gradient as specified in the thesis.
6. Check out-of-sample Disparate Impact Remover support before implementation. Independently repairing held-out data is not a training-only learned transform. Do not silently substitute such a procedure.
7. Define what is explained for randomized mixtures and group-specific post-processors. Explaining only an underlying tree does not explain the complete mitigated decision rule.
8. Record calibration diagnostics. Class weighting and subsequent score adjustment do not justify assuming calibrated default probabilities. Do not interpret threshold-only fairness changes as changes in the underlying score AUC.

## Next analysis stages

Baseline pipelines: Logistic Regression, LDA, Random Forest, XGBoost, LightGBM; 30-search iterations with 5-fold CV; validation-selected F1 thresholds. Then protected-attribute-specific mitigation experiments, 1,000-bootstrap fairness intervals with invalid resamples disclosed, five-split robustness, age-30 and SMOTE-NC sensitivity, and SHAP/LIME stability.

XGBoost and LightGBM have now been installed and used successfully. requirements.txt records dependencies for preparation and baseline modelling. Fairlearn, AIF360, SHAP and LIME remain outside the executed stages.

## Sources

- User-provided version-3 Chapters 1–3: sections 3.2–3.7 and Tables 3.1–3.3.
- Actual counts computed from the two supplied ZIP archives; see recorded hashes.
- UCI credit-card variable calendar: https://www.archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- AIF360 adversarial classifier interface: https://aif360.readthedocs.io/en/latest/modules/generated/aif360.sklearn.inprocessing.AdversarialDebiasing.html

The descriptive checks alone do not establish model performance. First-split model performance and fairness estimates are now in baseline_results; mitigation superiority and explanation stability remain untested.
