"""Fold-fitted transforms and class balancing for the baseline experiment."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.utils.class_weight import compute_sample_weight


class WoEEncoder(TransformerMixin, BaseEstimator):
    """Train-only quantile bins; log(non-default share/default share).

    Additive smoothing=0.5; missing numerical values use the fit-set median.
    Unseen categories map to neutral WoE=0. Bin count is a declared design choice.
    """
    def __init__(self, categorical=(), n_bins=10, smoothing=0.5):
        self.categorical=categorical
        self.n_bins=n_bins
        self.smoothing=smoothing

    def _codes(self, X, col):
        if col in self.categorical:
            return X[col].fillna('__missing__').astype(str).to_numpy()
        v=pd.to_numeric(X[col]).fillna(self.medians_[col]).to_numpy()
        return np.digitize(v,self.edges_[col]).astype(str)

    def fit(self, X, y):
        self.columns_=list(X.columns)
        self.medians_,self.edges_,self.maps_={},{},{}
        y=np.asarray(y)
        for c in self.columns_:
            if c not in self.categorical:
                self.medians_[c]=float(X[c].median())
                self.edges_[c]=np.unique(np.quantile(X[c].fillna(self.medians_[c]),np.linspace(0,1,self.n_bins+1)[1:-1]))
            codes=self._codes(X,c)
            levels=np.unique(codes); k=len(levels); s=self.smoothing
            self.maps_[c]={g:np.log((((codes==g)&(y==0)).sum()+s)/((y==0).sum()+s*k))-
                              np.log((((codes==g)&(y==1)).sum()+s)/((y==1).sum()+s*k)) for g in levels}
        return self

    def transform(self, X):
        return np.column_stack([[self.maps_[c].get(g,0.) for g in self._codes(X,c)] for c in self.columns_])


class BalancedClassifier(ClassifierMixin, BaseEstimator):
    """Compute inverse-frequency weights separately on each fit's labels."""
    def __init__(self, estimator):
        self.estimator=estimator

    def fit(self, X, y):
        self.estimator_=clone(self.estimator)
        self.estimator_.fit(X,y,sample_weight=compute_sample_weight('balanced',y))
        self.classes_=self.estimator_.classes_
        return self

    def predict(self,X):
        return self.estimator_.predict(X)

    def predict_proba(self,X):
        return self.estimator_.predict_proba(X)


def fairness(y,pred,groups,privileged):
    """DPD=approval(unpriv)-approval(priv); DIR same rates' ratio.
    EOD=max absolute default TPR/FPR gaps. Undefined rates remain NaN.
    """
    y,pred,groups=np.asarray(y),np.asarray(pred),np.asarray(groups)
    levels=np.unique(groups)
    if len(levels)!=2 or privileged not in levels:
        return np.array([np.nan]*3)
    unprivileged=next(g for g in levels if g!=privileged)
    rates=[]
    for g in [unprivileged,privileged]:
        mask=groups==g
        rates.append([np.mean(pred[mask]==0) if mask.any() else np.nan,
                      np.mean(pred[mask&(y==1)]==1) if (mask&(y==1)).any() else np.nan,
                      np.mean(pred[mask&(y==0)]==1) if (mask&(y==0)).any() else np.nan])
    u,p=np.asarray(rates)
    eod=np.max(np.abs(u[1:]-p[1:]))
    return np.array([u[0]-p[0],eod,u[0]/p[0] if p[0]>0 else np.nan])
