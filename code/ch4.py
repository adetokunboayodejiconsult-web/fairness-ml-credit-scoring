"""Chapter 4 descriptive analysis: summary statistics, group default rates, correlations, figures."""
import zipfile, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

OUT = Path('/tmp/claude-0/work/ch4'); OUT.mkdir(exist_ok=True)
DATA = Path('/tmp/claude-0/res/x/credit_fairness_v3/outputs')
BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'font.size': 10,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 200})

# ---------- raw data
z = zipfile.ZipFile('/mnt/user-data/uploads/default_of_credit_card_clients.zip')
tw = pd.read_excel(z.open('default of credit card clients.xls'), header=1)
z = zipfile.ZipFile('/mnt/user-data/uploads/statlog_german_credit_data__2_.zip')
gr = pd.read_csv(z.open('german.data'), sep=r'\s+', header=None, names=[f'A{i}' for i in range(1, 21)] + ['target_raw'])
gr['default'] = (gr.target_raw == 2).astype(int)
twx = pd.read_csv(DATA / 'taiwan/features.csv', index_col='row_id')
twa = pd.read_csv(DATA / 'taiwan/protected_attributes.csv', index_col='row_id')
tw['default'] = tw['default payment next month']
for c in ['credit_utilisation', 'months_delayed', 'payment_to_bill_ratio']:
    tw[c] = twx[c].to_numpy()

res = {}
# ---------- Table 4.1 numeric summary statistics
def summ(df, cols, labels):
    rows = []
    for c, l in zip(cols, labels):
        v = df[c].dropna()
        rows.append({'Variable': l, 'N': len(v), 'Mean': v.mean(), 'SD': v.std(), 'Min': v.min(),
                     'Median': v.median(), 'Max': v.max()})
    return pd.DataFrame(rows)
t41 = summ(tw, ['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'PAY_AMT1', 'credit_utilisation', 'months_delayed', 'payment_to_bill_ratio'],
           ['Credit limit (NT$)', 'Age (years)', 'Bill amount, September (NT$)', 'Payment amount, September (NT$)',
            'Credit utilisation', 'Months delayed', 'Payment-to-bill ratio'])
t41.to_csv(OUT / 't41_taiwan_numeric.csv', index=False)
t42 = summ(gr, ['A2', 'A5', 'A8', 'A11', 'A13', 'A16', 'A18'],
           ['Duration (months)', 'Credit amount (DM)', 'Instalment rate (% of income)', 'Present residence (years)',
            'Age (years)', 'Existing credits at bank', 'People liable for maintenance'])
t42.to_csv(OUT / 't42_german_numeric.csv', index=False)

# payment-to-bill ratio distribution detail (heavy tail)
ptb = tw.payment_to_bill_ratio.dropna()
res['ptb'] = {'missing': int(tw.payment_to_bill_ratio.isna().sum()), 'p99': float(ptb.quantile(.99)),
              'share_gt1': float((ptb > 1).mean())}
res['util'] = {'share_gt1': float((tw.credit_utilisation > 1).mean()), 'share_neg': float((tw.credit_utilisation < 0).mean())}
res['months_delayed_zero'] = float((tw.months_delayed == 0).mean())
res['bill_neg_any'] = int((tw[[f'BILL_AMT{i}' for i in range(1, 7)]] < 0).any(axis=1).sum())

# ---------- Table 4.3 protected groups: n, share and default rate (full data)
def grp(df, col, mapping, label, ds):
    out = []
    g = df[col].map(mapping) if mapping else df[col]
    for k, sub in df.groupby(g):
        out.append({'Dataset': ds, 'Attribute': label, 'Group': k, 'n': len(sub), 'Share (%)': 100 * len(sub) / len(df),
                    'Default rate (%)': 100 * sub['default'].mean()})
    return out
rows = []
rows += grp(tw, 'SEX', {1: 'Male', 2: 'Female'}, 'Sex', 'Credit card')
rows += grp(tw.assign(ag=np.where(tw.AGE < 25, 'Under 25', '25 and over')), 'ag', None, 'Age', 'Credit card')
rows += grp(tw.assign(ed=np.where(tw.EDUCATION.isin([1, 2]), 'Graduate school or university', 'High school or other')), 'ed', None, 'Education', 'Credit card')
rows += grp(tw.assign(m=np.where(tw.MARRIAGE == 1, 'Married', 'Not married')), 'm', None, 'Marital status', 'Credit card')
rows += grp(gr.assign(ag=np.where(gr.A13 < 25, 'Under 25', '25 and over')), 'ag', None, 'Age', 'German Credit')
rows += grp(gr, 'A20', {'A201': 'Foreign worker', 'A202': 'Not a foreign worker'}, 'Foreign worker', 'German Credit')
t43 = pd.DataFrame(rows); t43.to_csv(OUT / 't43_groups.csv', index=False)

# raw coding counts reported in text
res['edu_codes'] = tw.EDUCATION.value_counts().sort_index().to_dict()
res['mar_codes'] = tw.MARRIAGE.value_counts().sort_index().to_dict()
res['pay0'] = tw.PAY_0.value_counts().sort_index().to_dict()
res['A9'] = gr.A9.value_counts().to_dict()
res['age_tw'] = [int(tw.AGE.min()), int(tw.AGE.max()), int((tw.AGE < 25).sum()), int((tw.AGE < 30).sum())]
res['age_gr'] = [int(gr.A13.min()), int(gr.A13.max()), int((gr.A13 < 25).sum()), int((gr.A13 < 30).sum())]

# ---------- Table 4.4 correlations with default (point-biserial = Pearson with 0/1)
cc = ['LIMIT_BAL', 'AGE', 'PAY_0', 'PAY_2', 'BILL_AMT1', 'PAY_AMT1', 'PAY_AMT2', 'credit_utilisation', 'months_delayed', 'payment_to_bill_ratio']
corr_tw = tw[cc + ['default']].corr()['default'].drop('default')
cg = ['A2', 'A5', 'A8', 'A11', 'A13', 'A16', 'A18']
corr_gr = gr[cg + ['default']].corr()['default'].drop('default')
corr_tw.to_csv(OUT / 'corr_tw.csv'); corr_gr.to_csv(OUT / 'corr_gr.csv')
# inter-predictor collinearity
bills = tw[[f'BILL_AMT{i}' for i in range(1, 7)]].corr().values
res['bill_corr_range'] = [float(bills[np.triu_indices(6, 1)].min()), float(bills[np.triu_indices(6, 1)].max())]
pays = tw[['PAY_0'] + [f'PAY_{i}' for i in range(2, 7)]].corr().values
res['pay_corr_range'] = [float(pays[np.triu_indices(6, 1)].min()), float(pays[np.triu_indices(6, 1)].max())]
res['corr_A2_A5'] = float(gr[['A2', 'A5']].corr().iloc[0, 1])
res['corr_age_limit'] = float(tw[['AGE', 'LIMIT_BAL']].corr().iloc[0, 1])
# proxies: association of predictors with protected attributes
res['limit_by_age'] = tw.groupby(tw.AGE < 25).LIMIT_BAL.mean().to_dict()
res['limit_by_sex'] = tw.groupby('SEX').LIMIT_BAL.mean().to_dict()
res['credit_amount_by_age_gr'] = gr.groupby(gr.A13 < 25).A5.mean().to_dict()
res['duration_by_age_gr'] = gr.groupby(gr.A13 < 25).A2.mean().to_dict()
res['corr_tw'] = corr_tw.round(3).to_dict(); res['corr_gr'] = corr_gr.round(3).to_dict()
json.dump(res, open(OUT / 'facts.json', 'w'), indent=1, default=str)

# ---------- Figure 4.1 class distribution
fig, ax = plt.subplots(figsize=(6.4, 2.8))
names = ['Default of Credit Card Clients', 'German Credit']
nd = [23364 / 300, 700 / 10]
for i, (n0, n1, tot) in enumerate([(23364, 6636, 30000), (700, 300, 1000)]):
    ax.barh(i, 100 * n0 / tot, color=BLUE, height=.5, edgecolor='white', linewidth=2)
    ax.barh(i, 100 * n1 / tot, left=100 * n0 / tot, color=ORANGE, height=.5, edgecolor='white', linewidth=2)
    ax.text(100 * n0 / tot / 2, i, f'Non-default {n0:,} ({100*n0/tot:.1f}%)', ha='center', va='center', color='white', fontsize=9)
    ax.text(100 * n0 / tot + 100 * n1 / tot / 2, i, f'{n1:,}\n({100*n1/tot:.1f}%)', ha='center', va='center', color='white', fontsize=8)
ax.set_yticks([0, 1]); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('Share of records (%)')
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
          labels=['Non-default / good risk', 'Default / bad risk'], frameon=False, loc='upper center', bbox_to_anchor=(.35, -.32), ncol=2)
fig.tight_layout(); fig.savefig(OUT / 'fig41_class.png', facecolor='white'); plt.close(fig)

# ---------- Figure 4.2 default rate by protected group
sub = t43.copy()
fig, ax = plt.subplots(figsize=(6.2, 4.8))
labels = [f'{r.Dataset}: {r.Attribute}\n{r.Group}' for r in sub.itertuples()]
ypos = np.arange(len(sub))[::-1]
colors = [BLUE if r.Dataset == 'Credit card' else ORANGE for r in sub.itertuples()]
ax.barh(ypos, sub['Default rate (%)'], color=colors, height=.6)
for yp, v in zip(ypos, sub['Default rate (%)']):
    ax.text(v + .6, yp, f'{v:.1f}%', va='center', fontsize=8, color=INK, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
ax.set_yticks(ypos); ax.set_yticklabels([f'{r.Attribute}: {r.Group}' for r in sub.itertuples()], fontsize=8)
ax.axvline(22.12, color=BLUE, lw=1, ls='--'); ax.axvline(30, color=ORANGE, lw=1, ls='--')
ax.set_xlabel('Default rate (%)', labelpad=2); ax.set_xlim(0, 45); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
          labels=['Credit card data (dashed line: overall 22.1%)', 'German Credit (dashed line: overall 30.0%)'],
          frameon=False, loc='upper center', bbox_to_anchor=(.35, -.12), fontsize=8, ncol=1)
fig.tight_layout(); fig.savefig(OUT / 'fig42_groups.png', facecolor='white'); plt.close(fig)

# ---------- Figure 4.3 correlation heatmap, credit card data
lab = {'LIMIT_BAL': 'Credit limit', 'AGE': 'Age', 'PAY_0': 'Repayment status Sep', 'PAY_2': 'Repayment status Aug',
       'BILL_AMT1': 'Bill Sep', 'PAY_AMT1': 'Payment Sep', 'PAY_AMT2': 'Payment Aug', 'credit_utilisation': 'Credit utilisation',
       'months_delayed': 'Months delayed', 'payment_to_bill_ratio': 'Payment-to-bill ratio', 'default': 'Default'}
M = tw[cc + ['default']].corr()
cmap = LinearSegmentedColormap.from_list('div', [BLUE, '#f2f1ee', '#e34948'])
fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(M.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(M))); ax.set_yticks(range(len(M)))
ax.set_xticklabels([lab[c] for c in M.columns], rotation=45, ha='right', fontsize=8)
ax.set_yticklabels([lab[c] for c in M.columns], fontsize=8)
for i in range(len(M)):
    for j in range(len(M)):
        v = M.values[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6.5, color='white' if abs(v) > .6 else INK)
ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02); cb.set_label('Pearson correlation')
fig.tight_layout(); fig.savefig(OUT / 'fig43_corr.png', facecolor='white'); plt.close(fig)

# ---------- Figure 4.4 age distributions with cut-offs
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
for ax, v, t, col in [(axes[0], tw.AGE, 'Default of Credit Card Clients', BLUE), (axes[1], gr.A13, 'German Credit', ORANGE)]:
    ax.hist(v, bins=range(18, 82, 2), color=col, edgecolor='white', linewidth=.8)
    ax.axvline(25, color=INK, lw=1.2); ax.axvline(30, color=INK, lw=1, ls=':')
    ax.set_title(t, fontsize=9); ax.set_xlabel('Age (years)'); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
axes[0].set_ylabel('Number of records')
fig.legend(handles=[plt.Line2D([0], [0], color=INK, lw=1.2), plt.Line2D([0], [0], color=INK, lw=1, ls=':')],
           labels=['Main cut-off (25 years)', 'Sensitivity cut-off (30 years)'], frameon=False, loc='lower center', ncol=2, fontsize=8)
fig.subplots_adjust(bottom=.3)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(OUT / 'fig44_age.png', facecolor='white'); plt.close(fig)
print(json.dumps(res, indent=1, default=str)); print(t41.round(3).to_string()); print(t42.round(3).to_string()); print(t43.round(2).to_string())
