"""Stage 3: bias mitigation on the frozen first-split baselines.

Reuses the package's data, splits, selected hyperparameters and fairness() definition.
"""
import importlib.util, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve, precision_score,
                             recall_score, f1_score, brier_score_loss, accuracy_score, balanced_accuracy_score)
warnings.filterwarnings('ignore')

PKG = Path('/tmp/claude-0/res/x/credit_fairness_v3')
sys.path.insert(0, str(PKG))
from baseline_components import fairness, BalancedClassifier  # noqa: E402
spec = importlib.util.spec_from_file_location('runb', PKG / '02_run_baselines.py')
runb = importlib.util.module_from_spec(spec); spec.loader.exec_module(runb)

DATA = PKG / 'outputs'; BASE = PKG / 'baseline_results'
PROTO = json.loads((DATA / 'protocol.json').read_text())
MODELS = ['LogisticRegression', 'LDA', 'RandomForest', 'XGBoost', 'LightGBM']


def load(dataset, seed=42, age_cutoff=None):
    d = DATA / dataset
    x = pd.read_csv(d / 'features.csv', index_col='row_id')
    y = pd.read_csv(d / 'target.csv', index_col='row_id')['default']
    a = pd.read_csv(d / 'protected_attributes.csv', index_col='row_id', keep_default_na=False)
    if age_cutoff is not None:  # sensitivity: rebuild age groups from raw age
        raw_age = raw_ages(dataset)
        a['age'] = np.where(raw_age < age_cutoff, 'younger', 'older')
    split = pd.read_csv(d / f'split_{seed}.csv', index_col='row_id')['split']
    idx = {s: split.index[split == s] for s in ['train', 'validation', 'test']}
    spec_ = PROTO['datasets'][dataset]
    return x, y, a, idx, spec_['categorical_predictors'], spec_['numeric_predictors']


def raw_ages(dataset):
    import zipfile
    if dataset == 'taiwan':
        z = zipfile.ZipFile('/mnt/user-data/uploads/default_of_credit_card_clients.zip')
        return pd.read_excel(z.open('default of credit card clients.xls'), header=1)['AGE'].to_numpy()
    z = zipfile.ZipFile('/mnt/user-data/uploads/statlog_german_credit_data__2_.zip')
    d = pd.read_csv(z.open('german.data'), sep=r'\s+', header=None)
    return d[12].to_numpy()


def best_params(dataset, model, seed=42):
    return json.loads((BASE / f'{dataset}_{seed}_{model}' / 'selection.json').read_text())['best_params']


def make_pipeline(dataset, model, cats, nums, seed=42, params_seed=42):
    pipe, _ = runb.models(cats, nums, seed)[model]
    pipe = clone(pipe)
    pipe.set_params(**best_params(dataset, model, params_seed))
    return pipe


class WeightedBalanced(ClassifierMixin, BaseEstimator):
    """Inverse-frequency class weights multiplied by externally supplied sample weights."""
    def __init__(self, estimator, balance=True):
        self.estimator = estimator; self.balance = balance
    def fit(self, X, y, sample_weight=None):
        w = compute_sample_weight('balanced', y) if self.balance else np.ones(len(y))
        if sample_weight is not None:
            w = w * np.asarray(sample_weight)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y, sample_weight=w)
        self.classes_ = self.estimator_.classes_
        return self
    def predict(self, X): return self.estimator_.predict(X)
    def predict_proba(self, X): return self.estimator_.predict_proba(X)


def weighted_pipeline(pipe, balance=True):
    """Swap the tree BalancedClassifier for a version that accepts sample weights."""
    pipe = clone(pipe)
    last = pipe.steps[-1][1]
    if isinstance(last, BalancedClassifier):
        pipe.steps[-1] = ('model', WeightedBalanced(clone(last.estimator), balance=balance))
    elif not balance and hasattr(last, 'class_weight'):
        pipe.set_params(model__class_weight=None)
    return pipe


class PipeWithWeights(ClassifierMixin, BaseEstimator):
    """Route sample_weight to the final pipeline step (used by Exponentiated Gradient)."""
    def __init__(self, pipe):
        self.pipe = pipe
    def fit(self, X, y, sample_weight=None):
        self.pipe_ = clone(self.pipe)
        kw = {} if sample_weight is None else {'model__sample_weight': np.asarray(sample_weight)}
        self.pipe_.fit(X, y, **kw)
        self.classes_ = self.pipe_.classes_
        return self
    def predict(self, X): return self.pipe_.predict(X)
    def predict_proba(self, X): return self.pipe_.predict_proba(X)


def f1_threshold(yv, pv):
    precision, recall, thresholds = precision_recall_curve(yv, pv)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros_like(precision[:-1]), where=(precision[:-1] + recall[:-1]) > 0)
    return float(thresholds[np.argmax(f1)])


def perf(yt, score, pred):
    auc = roc_auc_score(yt, score); fpr, tpr, _ = roc_curve(yt, score)
    return {'auc': auc, 'gini': 2 * auc - 1, 'ks': float(np.max(tpr - fpr)),
            'precision': precision_score(yt, pred, zero_division=0), 'recall': recall_score(yt, pred, zero_division=0),
            'f1': f1_score(yt, pred, zero_division=0), 'brier': brier_score_loss(yt, np.clip(score, 0, 1)),
            'accuracy': accuracy_score(yt, pred), 'balanced_accuracy': balanced_accuracy_score(yt, pred),
            'default_rate_predicted': float(np.mean(pred))}


def privileged(y_tr, groups_tr):
    r = (1 - y_tr).groupby(groups_tr).mean()
    return str(r.idxmax()) if r.nunique() > 1 else None


def fair_rows(yt, pred, groups, priv, seed, n_boot=1000):
    point = fairness(yt, pred, groups, priv)
    out = {}
    names = ['DPD', 'EOD', 'DIR']
    if n_boot:
        rng = np.random.default_rng(seed)
        boot = np.array([fairness(yt[ix], pred[ix], groups[ix], priv) for ix in
                         (rng.integers(0, len(yt), len(yt)) for _ in range(n_boot))])
    for j, m in enumerate(names):
        out[m] = point[j]
        if n_boot:
            valid = boot[:, j][np.isfinite(boot[:, j])]
            ci = np.quantile(valid, [.025, .975]) if len(valid) and np.isfinite(point[j]) else [np.nan, np.nan]
            out[m + '_lo'], out[m + '_hi'], out[m + '_valid'] = ci[0], ci[1], len(valid)
    return out


# ---------- Disparate Impact Remover (Feldman et al. repair, level 1.0), training-fitted ----------
class DIRepair:
    """Fits group-specific empirical quantile functions on the training data and maps every value to
    the median of the group quantile functions at its within-group rank. Applied to numeric predictors."""
    def __init__(self, cols, n_q=101):
        self.cols = cols; self.n_q = n_q
    def fit(self, X, g):
        self.qs_ = np.linspace(0, 1, self.n_q); self.tab_ = {}
        for c in self.cols:
            v = X[c].astype(float)
            med = v.median()
            groups = {k: np.quantile(v[g == k].fillna(med), self.qs_) for k in np.unique(g)}
            target = np.median(np.vstack(list(groups.values())), axis=0)
            self.tab_[c] = (groups, target, med)
        return self
    def transform(self, X, g):
        X = X.copy()
        for c in self.cols:
            groups, target, med = self.tab_[c]
            v = X[c].astype(float).to_numpy(); missing = np.isnan(v)
            new = v.copy()
            for k, qf in groups.items():
                m = (g == k) & ~missing
                if not m.any():
                    continue
                # within-group rank via the training quantile function, then repaired value
                lo = np.interp(v[m], qf, self.qs_, left=0, right=1)
                new[m] = np.interp(lo, self.qs_, target)
            X[c] = new
        return X


def reweigh_weights(y, g):
    """AIF360 Reweighing weights W(a,y) = P(a)P(y)/P(a,y) on the training data."""
    df = pd.DataFrame({'y': np.asarray(y), 'g': np.asarray(g)})
    n = len(df); w = np.empty(n)
    for (gv, yv), sub in df.groupby(['g', 'y']):
        w[sub.index] = (df.g.eq(gv).mean() * df.y.eq(yv).mean()) / (len(sub) / n)
    return w
