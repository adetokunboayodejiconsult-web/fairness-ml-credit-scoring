"""SHAP and LIME explanation stability: 10 retrains on random 90% training subsamples, Kendall's W.
Conditions: baseline, Reweighing (RW) and Disparate Impact Remover (DIR) for the primary attribute.
Usage: python stability.py DATASET ATTRIBUTE
"""
import sys, time, os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np, pandas as pd, shap
from scipy.stats import rankdata, spearmanr
from lime.lime_tabular import LimeTabularExplainer
from mit import *  # noqa

dataset, attr = sys.argv[1], sys.argv[2]
models = sys.argv[3].split(',') if len(sys.argv) > 3 else MODELS
OUT = Path('/tmp/claude-0/work/stability'); OUT.mkdir(exist_ok=True)
x, y, a, idx, cats, nums = load(dataset)
tr, te = idx['train'], idx['test']
Xtr, Xte, ytr = x.loc[tr], x.loc[te], y.loc[tr]
gtr, gte = a.loc[tr, attr].to_numpy(), a.loc[te, attr].to_numpy()
features = list(x.columns)
rng0 = np.random.default_rng(42)
n_exp = min(300, len(te)); exp_pos = np.sort(rng0.choice(len(te), n_exp, replace=False))
n_lime = min(40, len(te)); lime_pos = np.sort(rng0.choice(len(te), n_lime, replace=False))
R = int(os.environ.get('STAB_R', 10))


def kendall_w(ranks):  # ranks: m raters x n items
    m, n = ranks.shape
    Rj = ranks.sum(axis=0); S = ((Rj - Rj.mean()) ** 2).sum()
    return 12 * S / (m ** 2 * (n ** 3 - n))


def fit_condition(model, cond, Xs, ys, gs):
    base = make_pipeline(dataset, model, cats, nums)
    if 'model__estimator__n_jobs' in base.get_params():
        base.set_params(model__estimator__n_jobs=2)
    rep = None
    if cond == 'baseline':
        m = clone(base).fit(Xs, ys)
    elif cond == 'RW':
        w = reweigh_weights(ys.to_numpy(), gs)
        if model == 'LDA':
            rng = np.random.default_rng(0)
            pick = rng.choice(len(Xs), len(Xs), replace=True, p=w / w.sum())
            m = clone(base).fit(Xs.iloc[pick], ys.iloc[pick])
        else:
            m = weighted_pipeline(base).fit(Xs, ys, model__sample_weight=w)
    else:  # DIR
        rep = DIRepair(nums).fit(Xs, gs)
        m = clone(base).fit(rep.transform(Xs, gs), ys)
    return m, rep


def shap_importance(m, Xe, Xbg):
    if model in ('LogisticRegression', 'LDA'):
        T = m[:-1]; Ze, Zb = T.transform(Xe), T.transform(Xbg)
        est = m.steps[-1][1]
        coef = est.coef_.reshape(1, -1) if est.coef_.ndim == 1 else est.coef_
        ex = shap.LinearExplainer((coef[0], est.intercept_[0]), Zb)
        sv = ex.shap_values(Ze)
        return np.abs(sv).mean(axis=0)  # columns already one per original feature (WoE)
    pre = m.named_steps['pre']; est = m.steps[-1][1].estimator_
    Ze = pre.transform(Xe)
    sv = shap.TreeExplainer(est).shap_values(Ze, check_additivity=False)
    if isinstance(sv, list): sv = sv[1]
    if sv.ndim == 3: sv = sv[:, :, 1]
    names = pre.get_feature_names_out()
    agg = np.zeros((sv.shape[0], len(features)))
    for j, nm in enumerate(names):
        raw = nm.split('__', 1)[1]
        f = raw if raw in features else next(c for c in cats if raw.startswith(c + '_'))
        agg[:, features.index(f)] += sv[:, j]
    return np.abs(agg).mean(axis=0)


def lime_importance(m, rep, Xs, gs):
    cat_idx = [features.index(c) for c in cats]
    Xs_enc = Xs.copy(); enc = {}
    for c in cats:  # LIME needs numeric category codes
        levels = sorted(Xs[c].astype(str).unique()); enc[c] = levels
        Xs_enc[c] = Xs[c].astype(str).map({v: i for i, v in enumerate(levels)})
    Xs_enc = Xs_enc.fillna(Xs_enc.median(numeric_only=True))
    expl = LimeTabularExplainer(Xs_enc.to_numpy(float), feature_names=features, categorical_features=cat_idx,
                                discretize_continuous=True, random_state=0, mode='classification')
    def decode(arr):
        df = pd.DataFrame(arr, columns=features)
        for c in cats:
            lv = enc[c]; df[c] = [lv[int(round(v))] if 0 <= int(round(v)) < len(lv) else lv[0] for v in df[c]]
            if Xs[c].dtype != object: df[c] = df[c].astype(Xs[c].dtype)
        return df
    imp = np.zeros(len(features))
    for pos in lime_pos:
        row = Xte.iloc[[pos]].copy()
        for c in cats:
            v = str(row[c].iloc[0]); row[c] = enc[c].index(v) if v in enc[c] else 0
        row = row.fillna(Xs_enc.median(numeric_only=True))
        g = gte[pos]
        def fn(arr, g=g):
            df = decode(arr)
            if rep is not None: df = rep.transform(df, np.full(len(df), g))
            return m.predict_proba(df)
        e = expl.explain_instance(row.to_numpy(float)[0], fn, num_features=len(features), num_samples=1000)
        for j, wgt in e.as_map()[1]:
            imp[j] += abs(wgt)
    return imp / len(lime_pos)


rows = []
for model in models:
    for cond in ['baseline', 'RW', 'DIR']:
        S, L = [], []
        t0 = time.time()
        for r in range(R):
            rng = np.random.default_rng(1000 + r)
            pick = np.sort(rng.choice(len(Xtr), int(0.9 * len(Xtr)), replace=False))
            Xs, ys, gs = Xtr.iloc[pick], ytr.iloc[pick], gtr[pick]
            m, rep = fit_condition(model, cond, Xs, ys, gs)
            Xe = Xte.iloc[exp_pos]; ge = gte[exp_pos]
            if rep is not None: Xe = rep.transform(Xe, ge)
            Xbg = Xs.sample(min(500, len(Xs)), random_state=r)
            if rep is not None: Xbg = rep.transform(Xbg, gs[[Xs.index.get_loc(i) for i in Xbg.index]])
            S.append(shap_importance(m, Xe, Xbg))
            L.append(lime_importance(m, rep, Xs, gs))
        for method, M in [('SHAP', np.array(S)), ('LIME', np.array(L))]:
            ranks = np.vstack([rankdata(-v) for v in M])
            mean_imp = M.mean(axis=0); order = np.argsort(-mean_imp)
            top5, mid = order[:5], order[5:11]
            rows.append({'dataset': dataset, 'attribute': attr, 'model': model, 'condition': cond, 'method': method,
                         'W_all': kendall_w(ranks), 'W_top5': kendall_w(np.vstack([rankdata(-v[top5]) for v in M])),
                         'W_mid': kendall_w(np.vstack([rankdata(-v[mid]) for v in M])),
                         'top5': ';'.join(features[i] for i in top5),
                         'mean_importance': ';'.join(f'{features[i]}={mean_imp[i]:.5g}' for i in order),
                         'seconds': time.time() - t0})
            print(f'{dataset} {model:18} {cond:8} {method}: W_all={rows[-1]["W_all"]:.3f} W_top5={rows[-1]["W_top5"]:.3f} '
                  f'W_mid={rows[-1]["W_mid"]:.3f} top5={rows[-1]["top5"]} ({rows[-1]["seconds"]:.0f}s)', flush=True)
        pd.DataFrame(rows).to_csv(OUT / f'stability_{dataset}_{attr}_{"-".join(models) if len(models) < 5 else "all"}.csv', index=False)
print('DONE', dataset, flush=True)
