# Executed baseline experiment

This stage fits Logistic Regression, LDA, Random Forest, XGBoost and LightGBM on both datasets using split seed 42. It is the first baseline split, not the full mitigation or five-split robustness study.

## Run

```bash
python 02_run_baselines.py --data outputs --output baseline_results --seeds 42 --jobs 4
```

Run from this folder. Python must be able to import baseline_components.py. To repeat baseline tuning on all five existing splits, pass `--seeds 42 43 44 45 46` and a separate output directory. Existing outputs are overwritten when reusing a directory. Only load the bundled joblib objects if you trust their source.

## Frozen first-run choices

- Original splits and provisional primary protected attributes from Stage 1 are unchanged. All records remain included. The previously reported predictor-pattern overlap remains a limitation.
- Each dataset/model uses 30 random hyperparameter candidates with identical outcome-stratified five-fold CV assignments on the training partition, scored by ROC AUC. Random seed is 42. All 30 candidates, fold scores and selected parameters are retained.
- For linear models, numeric predictors use training-fold quantile bins (up to ten) and categorical predictors retain their categories. WoE is log(non-default share/default share), with 0.5 additive smoothing. Imputation, binning, WoE and scaling are fitted inside each CV fold. Unseen categories receive neutral WoE=0. Numeric missing values use training-fold medians.
- Tree pipelines use median imputation and one-hot categorical encoding, fitted inside each CV fold. Unknown categories are ignored at transformation. Repayment statuses are categorical.
- Logistic regression uses inverse-frequency class weights. Tree models receive inverse-frequency sample weights recomputed within every fit. LDA uses equal class priors. No oversampling is used in this baseline run.
- LDA shrinkage is tuned continuously between 0 and 1; logistic regularisation C is log-uniform from 0.001 to 100. Tree parameter search spaces are explicit in 02_run_baselines.py. These details fill gaps in the thesis rather than claiming they were specified there.
- The selected pipeline is refitted on the full training partition. Its probability threshold maximises default-class F1 on the validation partition, with ties resolved by selecting the smallest threshold. Test labels never select hyperparameters or thresholds.
- Test AUC, Gini, KS, precision, recall, F1, Brier and accuracy are reported. AUC/Gini/KS use continuous scores; precision/recall/F1/accuracy use the validation-selected threshold. Class-weighted scores must not be assumed calibrated; Brier score is reported without claiming calibration.
- Reference/privileged groups are chosen from training-set non-default rates, independently for each protected attribute. DPD is approval rate(unprivileged) minus approval rate(privileged). DIR divides those same rates. Approval means predicted non-default, not actual observed lending approval. EOD is the maximum absolute default-TPR/FPR gap.
- Fairness intervals use 1,000 ordinary row-bootstrap samples of the fixed test predictions, percentile 95% intervals. Reference groups and thresholds remain fixed. Invalid replicates are excluded metric by metric and their valid counts are reported. If a point metric is undefined, its interval is also undefined. These intervals are conditional on the fitted model and split, and do not quantify retraining uncertainty. Repeated predictor patterns may also limit the row-independence assumption.
- No fairness mitigation, SHAP/LIME, alternative age cutoff, SMOTE-NC, or repeated-split robustness is included yet. Do not treat the best test AUC in this first split as a final winner.

## Outputs

`baseline_results/performance.csv`: one row per fitted dataset/model/seed.

`baseline_results/fairness.csv`: attribute-specific metrics, bootstrap intervals and valid-replicate counts. Undefined results appear as blank CSV cells.

Each model folder includes the fitted pipeline, all CV search results, test predictions, and selection metadata. `baseline_results/environment.json` records exact software versions.

## Verification

Checks cover disjoint row partitions (Stage 1), row alignment, finite probabilities within [0,1], fairness sign/ratio conventions using hand-calculated examples, undefined EOD when a subgroup has no positive labels, and finite transformation of unseen categories/missing numerical values.

## Primary documentation

- https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.RandomizedSearchCV.html
- https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline
- https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html

Actual installed versions are recorded separately; results come from the supplied archives, not external published performance claims.
