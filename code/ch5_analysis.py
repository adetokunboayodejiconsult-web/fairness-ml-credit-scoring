"""Chapter 5: aggregate results, paired bootstrap of changes, robustness, sensitivity, figures."""
import json, glob, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from scipy.stats import rankdata
def roc_auc_score(y, s):
    y = np.asarray(y); r = rankdata(np.asarray(s)); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def balanced_accuracy_score(y, p):
    y = np.asarray(y); p = np.asarray(p)
    return 0.5 * (np.mean(p[y == 1] == 1) + np.mean(p[y == 0] == 0))
from pathlib import Path
sys.path.insert(0, '/tmp/claude-0/res/x/credit_fairness_v3')
from baseline_components import fairness

W = Path('/tmp/claude-0/work'); OUT = W / 'ch5'; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'font.size': 9, 'axes.edgecolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 200})
SCEN = [('taiwan', 'sex'), ('taiwan', 'age'), ('german', 'age')]
SNAME = {('taiwan', 'sex'): 'Credit card, sex', ('taiwan', 'age'): 'Credit card, age', ('german', 'age'): 'German Credit, age'}
MODELS = ['LogisticRegression', 'LDA', 'RandomForest', 'XGBoost', 'LightGBM']
MN = {'LogisticRegression': 'Logistic Regression', 'LDA': 'LDA', 'RandomForest': 'Random Forest', 'XGBoost': 'XGBoost',
      'LightGBM': 'LightGBM', 'NeuralNetwork': 'Neural network'}
TECH = ['RW', 'DIR', 'EG', 'AD', 'TO', 'CEO']
TN = {'RW': 'Reweighing', 'DIR': 'Disparate Impact Remover', 'EG': 'Exponentiated Gradient', 'AD': 'Adversarial Debiasing',
      'TO': 'Threshold Optimizer', 'CEO': 'Calibrated Equalized Odds'}
STAGE = {'RW': 'Pre', 'DIR': 'Pre', 'EG': 'In', 'AD': 'In', 'TO': 'Post', 'CEO': 'Post'}

perf = pd.concat([pd.read_csv(f) for f in glob.glob(str(W / 'results/perf_*.csv'))])
fair = pd.concat([pd.read_csv(f) for f in glob.glob(str(W / 'results/fair_*.csv'))])
perf.to_csv(OUT / 'all_perf_s42.csv', index=False); fair.to_csv(OUT / 'all_fair_s42.csv', index=False)

def attrs_groups(dataset, seed=42, cutoff=None):
    a = pd.read_csv(f'/tmp/claude-0/res/x/credit_fairness_v3/outputs/{dataset}/protected_attributes.csv', index_col='row_id', keep_default_na=False)
    return a

# ---------- paired bootstrap for change vs baseline (seed 42)
rows = []
for ds, at in SCEN:
    pdir = W / f'results/pred_{ds}_{at}_s42'
    a = attrs_groups(ds)
    priv = fair[(fair.dataset == ds) & (fair.mitigated_attribute == at) & (fair.attribute == at)].privileged.iloc[0]
    for f in sorted(pdir.glob('*.csv')):
        model, tech = f.stem.split('_', 1)
        if tech in ('baseline', 'NN_control'): continue
        base_name = 'NN_control' if model == 'NeuralNetwork' else 'baseline'
        b = pd.read_csv(pdir / f'{model}_{base_name}.csv'); m = pd.read_csv(f)
        assert (b.row_id == m.row_id).all()
        y = b.y.to_numpy(); g = a.loc[b.row_id, at].to_numpy()
        rng = np.random.default_rng(42); dE, dA, dB = [], [], []
        for _ in range(1000):
            ix = rng.integers(0, len(y), len(y))
            if len(np.unique(y[ix])) < 2: continue
            eb = fairness(y[ix], b.pred.to_numpy()[ix], g[ix], priv)[1]; em = fairness(y[ix], m.pred.to_numpy()[ix], g[ix], priv)[1]
            if np.isfinite(eb) and np.isfinite(em): dE.append(em - eb)
            dA.append(roc_auc_score(y[ix], m.score.to_numpy()[ix]) - roc_auc_score(y[ix], b.score.to_numpy()[ix]))
            dB.append(balanced_accuracy_score(y[ix], m.pred.to_numpy()[ix]) - balanced_accuracy_score(y[ix], b.pred.to_numpy()[ix]))
        eb0 = fairness(y, b.pred.to_numpy(), g, priv); em0 = fairness(y, m.pred.to_numpy(), g, priv)
        rows.append({'dataset': ds, 'attribute': at, 'model': model, 'technique': tech,
                     'auc_base': roc_auc_score(y, b.score), 'auc_mit': roc_auc_score(y, m.score),
                     'bacc_base': balanced_accuracy_score(y, b.pred), 'bacc_mit': balanced_accuracy_score(y, m.pred),
                     'eod_base': eb0[1], 'eod_mit': em0[1], 'dpd_base': eb0[0], 'dpd_mit': em0[0], 'dir_base': eb0[2], 'dir_mit': em0[2],
                     'dAUC': roc_auc_score(y, m.score) - roc_auc_score(y, b.score),
                     'dAUC_lo': np.quantile(dA, .025), 'dAUC_hi': np.quantile(dA, .975),
                     'dBACC': balanced_accuracy_score(y, m.pred) - balanced_accuracy_score(y, b.pred),
                     'dEOD': em0[1] - eb0[1], 'dEOD_lo': np.quantile(dE, .025), 'dEOD_hi': np.quantile(dE, .975)})
chg = pd.DataFrame(rows)
chg['eod_reduced'] = chg.dEOD < 0
chg['eod_reduced_sig'] = chg.dEOD_hi < 0
for tol in (0.01, 0.02, 0.03):
    chg[f'balanced_auc_{tol}'] = chg.eod_reduced & (chg.dAUC >= -tol)
    chg[f'balanced_bacc_{tol}'] = chg.eod_reduced & (chg.dBACC >= -tol)
chg['tradeoff'] = np.where(chg.dEOD != 0, chg.dAUC / chg.dEOD, np.nan)
chg.to_csv(OUT / 'changes_s42.csv', index=False)
print(chg.groupby(['dataset', 'attribute', 'technique'])[['dAUC', 'dBACC', 'dEOD', 'eod_reduced', 'eod_reduced_sig', 'balanced_auc_0.02', 'balanced_bacc_0.02']].mean().round(3).to_string())
