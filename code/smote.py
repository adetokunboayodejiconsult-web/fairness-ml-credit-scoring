"""Sensitivity: SMOTE-NC oversampling of the training data in place of class weighting (baselines, split 42)."""
import sys
import numpy as np, pandas as pd
from imblearn.over_sampling import SMOTENC
from mit import *  # noqa

rows, frows = [], []
for dataset in ['german', 'taiwan']:
    x, y, a, idx, cats, nums = load(dataset)
    tr, va, te = idx['train'], idx['validation'], idx['test']
    med = x.loc[tr, nums].median()
    X = x.copy(); X[nums] = X[nums].fillna(med)
    Xtr, ytr = X.loc[tr], y.loc[tr]
    cat_idx = [list(X.columns).index(c) for c in cats]
    Xs, ys = SMOTENC(categorical_features=cat_idx, random_state=42).fit_resample(Xtr, ytr)
    yt = y.loc[te].to_numpy()
    privs = {c: privileged(ytr, a.loc[tr, c]) for c in a.columns}
    for model in MODELS:
        pipe = make_pipeline(dataset, model, cats, nums)
        if model == 'LogisticRegression': pipe.set_params(model__class_weight=None)
        if model == 'LDA': pipe.set_params(model__priors=None)
        if model not in ('LogisticRegression', 'LDA'):
            pipe = weighted_pipeline(pipe, balance=False)
            if 'model__estimator__n_jobs' in pipe.get_params(): pipe.set_params(model__estimator__n_jobs=2)
        m = pipe.fit(Xs, ys)
        pv, pt = m.predict_proba(X.loc[va])[:, 1], m.predict_proba(X.loc[te])[:, 1]
        thr = f1_threshold(y.loc[va], pv); pred = (pt >= thr).astype(int)
        rows.append({'dataset': dataset, 'model': model, 'technique': 'SMOTE-NC', **perf(yt, pt, pred), 'threshold': thr,
                     'train_n_after': len(ys)})
        for c in a.columns:
            frows.append({'dataset': dataset, 'model': model, 'attribute': c, 'privileged': privs[c],
                          **fair_rows(yt, pred, a.loc[te, c].to_numpy(), privs[c], 42, 1000)})
        print(dataset, model, round(rows[-1]['auc'], 4), round(rows[-1]['f1'], 4), flush=True)
pd.DataFrame(rows).to_csv('/tmp/claude-0/work/results/smote_perf.csv', index=False)
pd.DataFrame(frows).to_csv('/tmp/claude-0/work/results/smote_fair.csv', index=False)
print('DONE smote')
