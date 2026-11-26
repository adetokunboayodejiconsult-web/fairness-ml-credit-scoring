"""Five-split robustness and sensitivity summaries."""
import glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
exec(open('/tmp/claude-0/work/ch5_analysis.py').read().split("perf = pd.concat")[0])
W = Path('/tmp/claude-0/work'); OUT = W / 'ch5'

def load(dirs):
    P = pd.concat([pd.read_csv(f) for d in dirs for f in glob.glob(str(W / d / 'perf_*.csv'))])
    F = pd.concat([pd.read_csv(f) for d in dirs for f in glob.glob(str(W / d / 'fair_*.csv'))])
    return P, F

def changes(P, F):
    F = F[F.attribute == F.mitigated_attribute]
    M = P.merge(F[['dataset', 'mitigated_attribute', 'seed', 'model', 'technique', 'EOD', 'DPD', 'DIR']],
                on=['dataset', 'mitigated_attribute', 'seed', 'model', 'technique'])
    out = []
    for (ds, at, sd, mdl), g in M.groupby(['dataset', 'mitigated_attribute', 'seed', 'model']):
        bname = 'NN_control' if mdl == 'NeuralNetwork' else 'baseline'
        b = g[g.technique == bname]
        if not len(b): continue
        b = b.iloc[0]
        for r in g[g.technique != bname].itertuples():
            out.append({'dataset': ds, 'attribute': at, 'seed': sd, 'model': mdl, 'technique': r.technique,
                        'auc_base': b.auc, 'eod_base': b.EOD, 'dAUC': r.auc - b.auc, 'dBACC': r.balanced_accuracy - b.balanced_accuracy,
                        'dEOD': r.EOD - b.EOD, 'dDPD': abs(r.DPD) - abs(b.DPD)})
    return pd.DataFrame(out)

P, F = load(['results', 'robust'])
C = changes(P, F); C.to_csv(OUT / 'changes_5splits.csv', index=False)
print('splits per scenario:', C.groupby(['dataset', 'attribute']).seed.nunique().to_dict())
# per technique: mean over models of split-mean change; share of model-split cases with EOD reduced
rows = [['Scenario', 'Technique', 'Mean ΔAUC (SD)', 'Mean Δ balanced accuracy (SD)', 'Mean ΔEOD (SD)', 'EOD reduced', 'Balanced (AUC rule)', 'Balanced (balanced-accuracy rule)']]
for sc in SCEN:
    for t in TECH:
        s = C[(C.dataset == sc[0]) & (C.attribute == sc[1]) & (C.technique == t)]
        n = len(s)
        bal_a = ((s.dEOD < 0) & (s.dAUC >= -0.02)).sum(); bal_b = ((s.dEOD < 0) & (s.dBACC >= -0.02)).sum()
        rows.append([SNAME[sc], TN[t], f'{s.dAUC.mean():+.3f} ({s.dAUC.std():.3f})', f'{s.dBACC.mean():+.3f} ({s.dBACC.std():.3f})',
                     f'{s.dEOD.mean():+.3f} ({s.dEOD.std():.3f})', f'{int((s.dEOD < 0).sum())} of {n}', f'{int(bal_a)} of {n}', f'{int(bal_b)} of {n}'])
T = pd.DataFrame(rows[1:], columns=rows[0]); T.to_csv(OUT / 't54_robust.csv', index=False); print(T.to_string())

# baseline five-split variability of EOD and AUC
B = P.merge(F[F.attribute == F.mitigated_attribute][['dataset', 'mitigated_attribute', 'seed', 'model', 'technique', 'EOD']],
            on=['dataset', 'mitigated_attribute', 'seed', 'model', 'technique'])
B = B[B.technique == 'baseline']
bs = B.groupby(['dataset', 'mitigated_attribute', 'model']).agg(auc_mean=('auc', 'mean'), auc_sd=('auc', 'std'),
                                                              eod_mean=('EOD', 'mean'), eod_sd=('EOD', 'std'), eod_min=('EOD', 'min'), eod_max=('EOD', 'max'), n=('seed', 'nunique'))
bs.to_csv(OUT / 'baseline_5splits.csv'); print(bs.round(3).to_string())

# Figure 5.4: mean ΔEOD with SD across model-split cases
SCOL = {'Pre': BLUE, 'In': ORANGE, 'Post': AQUA}
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.8), sharey=True)
for ax, sc in zip(axes, SCEN):
    for i, t in enumerate(TECH):
        s = C[(C.dataset == sc[0]) & (C.attribute == sc[1]) & (C.technique == t)].dEOD
        ax.errorbar(s.mean(), i, xerr=s.std(), fmt='o', color=SCOL[STAGE[t]], ms=4, elinewidth=1, capsize=0)
    ax.axvline(0, color=MUTED, lw=.7); ax.set_title(SNAME[sc], fontsize=8.5); ax.set_xlabel('Change in EOD')
    ax.grid(color=GRID, lw=.5); ax.set_axisbelow(True)
axes[0].set_yticks(range(len(TECH))); axes[0].set_yticklabels([TN[t] for t in TECH], fontsize=7.5); axes[0].invert_yaxis()
h = [plt.Line2D([0], [0], marker='o', color=c, lw=0) for c in SCOL.values()]
fig.legend(h, ['Pre-processing', 'In-processing', 'Post-processing'], frameon=False, loc='lower center', ncol=3, fontsize=7.5)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(OUT / 'fig54_robust.png', facecolor='white'); plt.close(fig)

# ---------- sensitivity: age cut-off 30 (split 42)
if glob.glob(str(W / 'age30/perf_*.csv')):
    P3, F3 = load(['age30']); C3 = changes(P3, F3)
    s30 = C3.groupby(['dataset', 'technique']).agg(dEOD=('dEOD', 'mean'), dAUC=('dAUC', 'mean'), reduced=('dEOD', lambda v: (v < 0).sum()), n=('dEOD', 'size'))
    b30 = F3[(F3.technique == 'baseline') & (F3.attribute == 'age')].groupby('dataset').EOD.agg(['mean', 'min', 'max'])
    s30.to_csv(OUT / 'age30_changes.csv'); b30.to_csv(OUT / 'age30_baseline_eod.csv')
    print('AGE30 baseline EOD\n', b30.round(3)); print(s30.round(3))
# ---------- sensitivity: SMOTE-NC
sp = pd.read_csv(W / 'results/smote_perf.csv'); sf = pd.read_csv(W / 'results/smote_fair.csv')
base = pd.read_csv('/tmp/claude-0/res/x/credit_fairness_v3/baseline_results/performance.csv')
bf = pd.read_csv('/tmp/claude-0/res/x/credit_fairness_v3/baseline_results/fairness.csv')
cmp_ = sp.merge(base[['dataset', 'model', 'auc', 'f1']], on=['dataset', 'model'], suffixes=('_smote', '_cw'))
e = bf[bf.metric == 'EOD_default'][['dataset', 'model', 'attribute', 'estimate']].rename(columns={'estimate': 'EOD_cw'})
cmpf = sf[['dataset', 'model', 'attribute', 'EOD']].merge(e, on=['dataset', 'model', 'attribute'])
cmp_.to_csv(OUT / 'smote_cmp.csv', index=False); cmpf.to_csv(OUT / 'smote_fair_cmp.csv', index=False)
print(cmp_[['dataset', 'model', 'auc_cw', 'auc_smote', 'f1_cw', 'f1_smote']].round(3).to_string())
print(cmpf.groupby(['dataset', 'attribute'])[['EOD_cw', 'EOD']].mean().round(3))
