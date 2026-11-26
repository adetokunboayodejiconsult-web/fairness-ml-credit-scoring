# First-split baseline results

All ten baseline fits completed. Seed 42; 30 random candidates × five CV folds per dataset/model. Thresholds selected on validation data. No mitigation or five-split robustness yet.

| Model | German test AUC | Taiwan test AUC |
|---|---:|---:|
| LogisticRegression | 0.7932 | 0.7772 |
| LDA | 0.7932 | 0.7785 |
| RandomForest | 0.7951 | 0.7945 |
| XGBoost | 0.8298 | 0.7943 |
| LightGBM | 0.8004 | 0.7927 |

Do not interpret these first-split rankings as statistically established differences. Taiwan RF and XGBoost AUCs are particularly close. Fairness metrics and intervals are in baseline_results/fairness.csv. German foreign-worker results are exploratory because the test subgroup contains six observations and only one bad-risk case. Dataset predictor-pattern overlap also limits independence; see README.md.
