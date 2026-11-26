"""Chapter 5 tables and figures from the saved results."""
import glob, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve
exec(open('/tmp/claude-0/work/ch5_analysis.py').read().split('# ---------- paired bootstrap')[0].split("perf = pd.concat")[0])

W = Path('/tmp/claude-0/work'); OUT = W / 'ch5'
PKG = Path('/tmp/claude-0/res/x/credit_fairness_v3')
perf = pd.read_csv(OUT / 'all_perf_s42.csv'); fair = pd.read_csv(OUT / 'all_fair_s42.csv')
chg = pd.read_csv(OUT / 'changes_s42.csv')
ATN = {'sex': 'Sex', 'age': 'Age', 'education': 'Education', 'marriage': 'Marital status', 'foreign_worker': 'Foreign worker'}
PRIVN = {'female': 'women', 'older': '25 and over', 'higher': 'graduate or university', 'not_married': 'not married', 'no': 'not a foreign worker'}

# ---------- Table 5.1 baseline performance (package results, seed 42) + five-split AUC mean (SD)
base = pd.read_csv(PKG / 'baseline_results/performance.csv')
rob = pd.concat([pd.read_csv(f) for f in glob.glob(str(W / 'robust/perf_*.csv'))]) if glob.glob(str(W / 'robust/perf_*.csv')) else pd.DataFrame()
t51 = [['Dataset', 'Model', 'AUC-ROC', 'Gini', 'KS', 'Precision', 'Recall', 'F1', 'Brier', 'AUC, five splits']]
for ds, dsn in [('taiwan', 'Credit card'), ('german', 'German Credit')]:
    for m in MODELS:
        r = base[(base.dataset == ds) & (base.model == m)].iloc[0]
        five = ''
        if len(rob):
            # seed 42 from main run + seeds 43-46 baselines (primary attribute file to avoid duplicates)
            prim = 'sex' if ds == 'taiwan' else 'age'
            v = list(rob[(rob.dataset == ds) & (rob.model == m) & (rob.technique == 'baseline') & (rob.mitigated_attribute == prim)].auc) + [r.auc]
            five = f'{np.mean(v):.3f} ({np.std(v, ddof=1):.3f})' if len(v) == 5 else f'{np.mean(v):.3f} (n={len(v)})'
        t51.append([dsn, MN[m], f'{r.auc:.3f}', f'{r.gini:.3f}', f'{r.ks:.3f}', f'{r.precision:.3f}', f'{r.recall:.3f}', f'{r.f1:.3f}', f'{r.brier:.3f}', five])
pd.DataFrame(t51[1:], columns=t51[0]).to_csv(OUT / 't51.csv', index=False)

# ---------- Figure 5.1 ROC curves (baseline, seed 42)
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
cols = [BLUE, ORANGE, AQUA, YELLOW, VIOLET]
for ax, ds, title in [(axes[0], 'taiwan', 'Default of Credit Card Clients'), (axes[1], 'german', 'German Credit')]:
    for m, c in zip(MODELS, cols):
        p = pd.read_csv(PKG / f'baseline_results/{ds}_42_{m}/test_predictions.csv')
        fpr, tpr, _ = roc_curve(p.actual_default, p.probability_default)
        auc = base[(base.dataset == ds) & (base.model == m)].auc.iloc[0]
        ax.plot(fpr, tpr, color=c, lw=1.4, label=f'{MN[m]} ({auc:.3f})')
    ax.plot([0, 1], [0, 1], color=MUTED, lw=.8, ls=':')
    ax.set_title(title, fontsize=9); ax.set_xlabel('False positive rate'); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.5, loc='lower right')
axes[0].set_ylabel('True positive rate')
fig.tight_layout(); fig.savefig(OUT / 'fig51_roc.png', facecolor='white'); plt.close(fig)

# ---------- Table 5.2 baseline fairness (seed 42) with 95% CI from the package
bf = pd.read_csv(PKG / 'baseline_results/fairness.csv')
t52 = [['Dataset', 'Attribute (privileged)', 'Model', 'DPD', 'EOD [95% CI]', 'DIR']]
for ds, dsn in [('taiwan', 'Credit card'), ('german', 'German Credit')]:
    for at in bf[bf.dataset == ds].attribute.unique():
        for m in MODELS:
            s = bf[(bf.dataset == ds) & (bf.attribute == at) & (bf.model == m)].set_index('metric')
            pv = s.privileged_train.iloc[0]
            e = s.loc['EOD_default']
            t52.append([dsn, f'{ATN[at]} ({PRIVN[pv]})', MN[m], f"{s.loc['DPD_signed_approval'].estimate:.3f}",
                        f'{e.estimate:.3f} [{e.ci_low:.3f}, {e.ci_high:.3f}]', f"{s.loc['DIR_approval'].estimate:.3f}"])
pd.DataFrame(t52[1:], columns=t52[0]).to_csv(OUT / 't52.csv', index=False)

# ---------- Figure 5.2 baseline EOD with CI
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3), gridspec_kw={'width_ratios': [2, 1]})
for ax, ds, title, ats in [(axes[0], 'taiwan', 'Default of Credit Card Clients', ['sex', 'age', 'education', 'marriage']),
                           (axes[1], 'german', 'German Credit', ['age', 'foreign_worker'])]:
    for j, m in enumerate(MODELS):
        for i, at in enumerate(ats):
            e = bf[(bf.dataset == ds) & (bf.attribute == at) & (bf.model == m) & (bf.metric == 'EOD_default')].iloc[0]
            xpos = i + (j - 2) * .14
            ax.errorbar(xpos, e.estimate, yerr=[[e.estimate - e.ci_low], [e.ci_high - e.estimate]], fmt='o', ms=3.5,
                        color=cols[j], elinewidth=1, capsize=0, label=MN[m] if i == 0 else None)
    ax.set_xticks(range(len(ats))); ax.set_xticklabels([ATN[a] for a in ats]); ax.set_title(title, fontsize=9)
    ax.yaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_ylim(0, 0.8)
axes[0].set_ylabel('Equalised odds difference')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc='lower center', ncol=5, fontsize=7)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(OUT / 'fig52_eod.png', facecolor='white'); plt.close(fig)

# ---------- Table 5.3 mitigation summary (seed 42): mean change across models per technique and scenario
t53 = [['Scenario', 'Technique', 'Stage', 'Models', 'Mean ΔAUC', 'Mean Δ balanced accuracy', 'Mean ΔEOD', 'EOD reduced', 'Balanced (AUC rule)']]
for sc in SCEN:
    for t in TECH:
        s = chg[(chg.dataset == sc[0]) & (chg.attribute == sc[1]) & (chg.technique == t)]
        n = len(s)
        t53.append([SNAME[sc], TN[t], STAGE[t], str(n), f'{s.dAUC.mean():+.3f}', f'{s.dBACC.mean():+.3f}', f'{s.dEOD.mean():+.3f}',
                    f'{int(s.eod_reduced.sum())} of {n}', f"{int(s['balanced_auc_0.02'].sum())} of {n}"])
pd.DataFrame(t53[1:], columns=t53[0]).to_csv(OUT / 't53.csv', index=False)

# ---------- Figure 5.3 trade-off scatter (seed 42)
SC = {'Pre': BLUE, 'In': ORANGE, 'Post': AQUA}
MK = {'RW': 'o', 'DIR': 's', 'EG': '^', 'AD': 'D', 'TO': 'v', 'CEO': 'P'}
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9), sharey=False)
for ax, sc in zip(axes, SCEN):
    s = chg[(chg.dataset == sc[0]) & (chg.attribute == sc[1])]
    for t in TECH:
        q = s[s.technique == t]
        ax.scatter(q.dEOD, q.dBACC, marker=MK[t], s=22, color=SC[STAGE[t]], edgecolor='white', linewidth=.5, label=TN[t])
    ax.axvline(0, color=MUTED, lw=.7); ax.axhline(0, color=MUTED, lw=.7)
    ax.axhline(-0.02, color=MUTED, lw=.7, ls=':')
    ax.set_title(SNAME[sc], fontsize=8.5); ax.set_xlabel('Change in EOD'); ax.grid(color=GRID, lw=.5); ax.set_axisbelow(True)
axes[0].set_ylabel('Change in balanced accuracy')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc='lower center', ncol=3, fontsize=7)
fig.tight_layout(rect=(0, .14, 1, 1)); fig.savefig(OUT / 'fig53_tradeoff.png', facecolor='white'); plt.close(fig)
print(pd.DataFrame(t53[1:], columns=t53[0]).to_string())
print(pd.DataFrame(t51[1:], columns=t51[0]).to_string())
