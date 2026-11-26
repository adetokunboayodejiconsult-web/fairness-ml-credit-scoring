"""Run baseline re-check and six mitigation techniques for one dataset and one mitigated attribute.
Usage: python run_mit.py DATASET ATTRIBUTE [--seed 42] [--params-seed 42] [--age-cutoff N] [--out DIR] [--boot 1000]
"""
import argparse, json, os, time, joblib
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np, pandas as pd
from mit import *  # noqa
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds, ErrorRate
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

p = argparse.ArgumentParser()
p.add_argument('dataset'); p.add_argument('attribute')
p.add_argument('--seed', type=int, default=42); p.add_argument('--params-seed', type=int, default=42)
p.add_argument('--age-cutoff', type=int, default=None); p.add_argument('--out', default='/tmp/claude-0/work/results')
p.add_argument('--boot', type=int, default=1000)
p.add_argument('--techniques', default='baseline,RW,DIR,EG,AD,TO,CEO')
p.add_argument('--models', default=','.join(MODELS))
args = p.parse_args()
techs = args.techniques.split(','); models = args.models.split(',')
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
tag = f'{args.dataset}_{args.attribute}_s{args.seed}' + (f'_age{args.age_cutoff}' if args.age_cutoff else '')
perf_path, fair_path = out / f'perf_{tag}.csv', out / f'fair_{tag}.csv'
pred_dir = out / f'pred_{tag}'; pred_dir.mkdir(exist_ok=True)
perf_rows, fair_rows_ = [], []

x, y, a, idx, cats, nums = load(args.dataset, args.seed, args.age_cutoff)
tr, va, te = idx['train'], idx['validation'], idx['test']
Xtr, Xva, Xte = x.loc[tr], x.loc[va], x.loc[te]
ytr, yva, yte = y.loc[tr], y.loc[va], y.loc[te]
yt = yte.to_numpy()
attr = args.attribute
gtr, gva, gte = a.loc[tr, attr].to_numpy(), a.loc[va, attr].to_numpy(), a.loc[te, attr].to_numpy()
privs = {c: privileged(ytr, a.loc[tr, c]) for c in a.columns}
seed = args.seed


def record(model, tech, score, pred, extra=None, t0=None):
    row = {'dataset': args.dataset, 'mitigated_attribute': attr, 'seed': seed, 'model': model, 'technique': tech}
    row.update(perf(yt, score, pred)); row['seconds'] = time.time() - t0 if t0 else np.nan
    if extra: row.update(extra)
    perf_rows.append(row)
    for c in a.columns:
        fr = fair_rows(yt, pred, a.loc[te, c].to_numpy(), privs[c], seed, args.boot)
        fair_rows_.append({'dataset': args.dataset, 'mitigated_attribute': attr, 'seed': seed, 'model': model,
                           'technique': tech, 'attribute': c, 'privileged': privs[c], **fr})
    pd.DataFrame(perf_rows).to_csv(perf_path, index=False); pd.DataFrame(fair_rows_).to_csv(fair_path, index=False)
    pd.DataFrame({'row_id': te, 'y': yt, 'score': score, 'pred': pred}).to_csv(pred_dir / f'{model}_{tech}.csv', index=False)
    print(f'{tag} {model:18} {tech:9} AUC={row["auc"]:.4f} F1={row["f1"]:.4f} '
          f'EOD[{attr}]={fair_rows_[-len(a.columns) + list(a.columns).index(attr)]["EOD"]:.4f} ({row["seconds"]:.0f}s)', flush=True)


def fast(pipe):
    if 'model__estimator__n_jobs' in pipe.get_params():
        pipe.set_params(model__estimator__n_jobs=2)
    return pipe


for model in models:
    base = fast(make_pipeline(args.dataset, model, cats, nums, seed, args.params_seed))
    # ---- baseline (refit with frozen hyperparameters; equals the package fit on seed 42)
    t0 = time.time()
    b = clone(base).fit(Xtr, ytr)
    pv, pt = b.predict_proba(Xva)[:, 1], b.predict_proba(Xte)[:, 1]
    thr = f1_threshold(yva, pv)
    if 'baseline' in techs:
        record(model, 'baseline', pt, (pt >= thr).astype(int), {'threshold': thr}, t0)

    # ---- Reweighing (pre-processing)
    if 'RW' in techs:
        t0 = time.time(); w = reweigh_weights(ytr.to_numpy(), gtr)
        if model == 'LDA':  # no sample weights: weighted resampling
            rng = np.random.default_rng(seed)
            pick = rng.choice(len(Xtr), size=len(Xtr), replace=True, p=w / w.sum())
            m = clone(base).fit(Xtr.iloc[pick], ytr.iloc[pick])
        else:
            m = weighted_pipeline(base).fit(Xtr, ytr, model__sample_weight=w)
        pv2, pt2 = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]; t2 = f1_threshold(yva, pv2)
        record(model, 'RW', pt2, (pt2 >= t2).astype(int), {'threshold': t2}, t0)

    # ---- Disparate Impact Remover (pre-processing, training-fitted repair of numeric predictors)
    if 'DIR' in techs:
        t0 = time.time(); rep = DIRepair(nums).fit(Xtr, gtr)
        Rtr, Rva, Rte = rep.transform(Xtr, gtr), rep.transform(Xva, gva), rep.transform(Xte, gte)
        m = clone(base).fit(Rtr, ytr)
        pv2, pt2 = m.predict_proba(Rva)[:, 1], m.predict_proba(Rte)[:, 1]; t2 = f1_threshold(yva, pv2)
        record(model, 'DIR', pt2, (pt2 >= t2).astype(int), {'threshold': t2}, t0)

    # ---- Exponentiated Gradient (in-processing, equalised odds); not applied to LDA
    if 'EG' in techs and model != 'LDA':
        t0 = time.time()
        p1 = ytr.mean(); costs = {'fp': 0.5 / (1 - p1), 'fn': 0.5 / p1}
        est = PipeWithWeights(weighted_pipeline(base, balance=False))
        eg = ExponentiatedGradient(est, constraints=EqualizedOdds(), objective=ErrorRate(costs=costs), eps=0.01, max_iter=50)
        eg.fit(Xtr, ytr, sensitive_features=gtr)
        sc = eg._pmf_predict(Xte)[:, 1]; pr = eg.predict(Xte, random_state=seed)
        record(model, 'EG', sc, np.asarray(pr).astype(int), {'n_predictors': int((eg.weights_ > 0).sum())}, t0)

    # ---- Threshold Optimizer (post-processing, fitted on validation)
    if 'TO' in techs:
        t0 = time.time()
        to = ThresholdOptimizer(estimator=b, constraints='equalized_odds', objective='balanced_accuracy_score',
                                prefit=True, predict_method='predict_proba')
        to.fit(Xva, yva, sensitive_features=gva)
        sc = to._pmf_predict(Xte, sensitive_features=gte)[:, 1]
        pr = to.predict(Xte, sensitive_features=gte, random_state=seed)
        record(model, 'TO', sc, np.asarray(pr).astype(int), None, t0)

    # ---- Calibrated Equalized Odds (post-processing, fitted on validation)
    if 'CEO' in techs:
        from aif360.sklearn.postprocessing import CalibratedEqualizedOdds
        t0 = time.time()
        iv = pd.MultiIndex.from_arrays([va, gva], names=['row_id', 'g'])
        it = pd.MultiIndex.from_arrays([te, gte], names=['row_id', 'g'])
        ceo = CalibratedEqualizedOdds(prot_attr='g', cost_constraint='weighted', random_state=seed)
        ceo.fit(pd.DataFrame(np.c_[1 - pv, pv], index=iv), pd.Series(yva.to_numpy(), index=iv))
        adj_v = ceo.predict_proba(pd.DataFrame(np.c_[1 - pv, pv], index=iv))[:, 1]
        adj = ceo.predict_proba(pd.DataFrame(np.c_[1 - pt, pt], index=it))[:, 1]
        t2 = f1_threshold(yva, adj_v)  # same validation-F1 rule as the baselines
        record(model, 'CEO', adj, (adj >= t2).astype(int), {'threshold': t2}, t0)

# ---- Adversarial Debiasing: a separate neural classifier with an unmitigated neural control
if 'AD' in techs:
    import tensorflow as tf
    tf.compat.v1.disable_eager_execution()
    from aif360.sklearn.inprocessing import AdversarialDebiasing
    pre = Pipeline([('ct', ColumnTransformer([('n', SimpleImputer(strategy='median'), nums),
                    ('c', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cats)])), ('sc', StandardScaler())])
    Ztr, Zva, Zte = pre.fit_transform(Xtr), pre.transform(Xva), pre.transform(Xte)
    # privileged group coded 1 so that AIF360's adversary sees a binary attribute
    code = lambda g: (g == privs[attr]).astype(int)
    mi = lambda ids, g: pd.MultiIndex.from_arrays([ids, code(g)], names=['row_id', 'g'])
    for debias, name in [(False, 'NN_control'), (True, 'AD')]:
        t0 = time.time()
        tf.compat.v1.reset_default_graph()
        sess_name = f'clf_{name}_{attr}_{seed}'
        ad = AdversarialDebiasing(prot_attr='g', scope_name=sess_name, debias=debias, num_epochs=50,
                                  batch_size=128, adversary_loss_weight=0.1, random_state=seed)
        ad.fit(pd.DataFrame(Ztr, index=mi(tr, gtr)), pd.Series(ytr.to_numpy(), index=mi(tr, gtr)))
        pv2 = ad.predict_proba(pd.DataFrame(Zva, index=mi(va, gva)))[:, 1]
        pt2 = ad.predict_proba(pd.DataFrame(Zte, index=mi(te, gte)))[:, 1]
        t2 = f1_threshold(yva, pv2)
        record('NeuralNetwork', name, pt2, (pt2 >= t2).astype(int), {'threshold': t2}, t0)
print('DONE', tag, flush=True)
