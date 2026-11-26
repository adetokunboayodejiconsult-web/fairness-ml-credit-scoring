"""Table 5.4 and Figure 5.5: explanation stability."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
exec(open('/tmp/claude-0/work/ch5_analysis.py').read().split("perf = pd.concat")[0])
S = pd.concat([pd.read_csv('/tmp/claude-0/work/stability/stability_german_age_all.csv'),
               pd.read_csv('/tmp/claude-0/work/stability/stability_taiwan_sex_all.csv')])
S.to_csv(OUT / 'stability_all.csv', index=False)
CN = {'baseline': 'Baseline', 'RW': 'Reweighing', 'DIR': 'Disparate Impact Remover'}
DN = {'taiwan': 'Credit card', 'german': 'German Credit'}
rows = [['Dataset', 'Model', 'Condition', 'SHAP W (all)', 'SHAP W (top 5)', 'SHAP W (mid)', 'LIME W (all)', 'LIME W (top 5)', 'LIME W (mid)']]
for ds in ['taiwan', 'german']:
    for m in MODELS:
        for c in ['baseline', 'RW', 'DIR']:
            s = S[(S.dataset == ds) & (S.model == m) & (S.condition == c)].set_index('method')
            if len(s) < 2: continue
            rows.append([DN[ds], MN[m], CN[c]] + [f'{s.loc[meth, k]:.3f}' for meth in ['SHAP', 'LIME'] for k in ['W_all', 'W_top5', 'W_mid']])
T = pd.DataFrame(rows[1:], columns=rows[0]); T.to_csv(OUT / 't55_stab.csv', index=False)
# summary by dataset, method, condition
summ = S.groupby(['dataset', 'method', 'condition'])[['W_all', 'W_top5', 'W_mid']].agg(['mean', 'min', 'max'])
summ.to_csv(OUT / 'stab_summary.csv'); print(summ.round(3).to_string())
# shift in ranking: Spearman correlation between baseline and mitigated mean importance
sh = []
for (ds, m, meth), g in S.groupby(['dataset', 'model', 'method']):
    imp = {r.condition: dict(kv.split('=') for kv in r.mean_importance.split(';')) for r in g.itertuples()}
    if 'baseline' not in imp: continue
    feats = list(imp['baseline'])
    for c in ['RW', 'DIR']:
        if c in imp:
            rho = spearmanr([float(imp['baseline'][f]) for f in feats], [float(imp[c][f]) for f in feats]).correlation
            top_b = g[g.condition == 'baseline'].top5.iloc[0].split(';'); top_c = g[g.condition == c].top5.iloc[0].split(';')
            sh.append({'dataset': ds, 'model': m, 'method': meth, 'condition': c, 'spearman': rho, 'top5_overlap': len(set(top_b) & set(top_c)),
                       'top1_same': top_b[0] == top_c[0]})
SH = pd.DataFrame(sh); SH.to_csv(OUT / 'stab_shift.csv', index=False)
print(SH.groupby(['dataset', 'method', 'condition'])[['spearman', 'top5_overlap', 'top1_same']].agg(['mean', 'min']).round(3).to_string())
print(S.groupby(['dataset', 'method']).top5.agg(lambda v: v.value_counts().index[0]))
# Figure 5.5
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
CC = {'baseline': MUTED, 'RW': BLUE, 'DIR': ORANGE}
for ax, ds in zip(axes, ['taiwan', 'german']):
    for i, meth in enumerate(['SHAP', 'LIME']):
        for j, c in enumerate(['baseline', 'RW', 'DIR']):
            for k, col in enumerate(['W_top5', 'W_mid']):
                v = S[(S.dataset == ds) & (S.method == meth) & (S.condition == c)][col]
                x = i * 2 + k * .9 + (j - 1) * .22
                ax.scatter([x] * len(v), v, s=10, color=CC[c], alpha=.85, label=CN[c] if (i == 0 and k == 0) else None)
    ax.set_xticks([0, .9, 2, 2.9]); ax.set_xticklabels(['SHAP\ntop 5', 'SHAP\nmid-ranked', 'LIME\ntop 5', 'LIME\nmid-ranked'], fontsize=7.5)
    ax.set_title(DN[ds] if ds == 'german' else 'Default of Credit Card Clients', fontsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=.5); ax.set_axisbelow(True); ax.set_ylim(0, 1.02)
axes[0].set_ylabel("Kendall's W (10 retrains)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc='lower center', ncol=3, fontsize=7.5)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(OUT / 'fig55_stab.png', facecolor='white'); plt.close(fig)
