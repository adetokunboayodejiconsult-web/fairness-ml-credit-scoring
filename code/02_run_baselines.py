"""Run all five baseline models. Defaults: first split, 30 searches x 5 folds.
Use --seeds 42 43 44 45 46 for the five-split baseline robustness run.
"""
import argparse
import json
import time
from pathlib import Path
import importlib.metadata as md
import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, uniform
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV,StratifiedKFold
from sklearn.metrics import roc_auc_score,roc_curve,precision_recall_curve,precision_score,recall_score,f1_score,brier_score_loss,accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from baseline_components import WoEEncoder,BalancedClassifier,fairness


def models(categories,numeric,seed):
    def linear(est):
        return Pipeline([('woe',WoEEncoder(categorical=tuple(categories))),('scale',StandardScaler()),('model',est)])
    def tree(est):
        pre=ColumnTransformer([('numeric',SimpleImputer(strategy='median'),numeric),
            ('category',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categories)])
        return Pipeline([('pre',pre),('model',BalancedClassifier(est))])
    return {
      'LogisticRegression':(linear(LogisticRegression(class_weight='balanced',max_iter=3000,solver='lbfgs')),
                            {'model__C':loguniform(.001,100)}),
      'LDA':(linear(LinearDiscriminantAnalysis(priors=[.5,.5],solver='lsqr')),
             {'model__shrinkage':uniform(0,1)}),
      'RandomForest':(tree(RandomForestClassifier(random_state=seed,n_jobs=1)),
         {'model__estimator__n_estimators':[100,200,300], 'model__estimator__max_depth':[5,10,None],
          'model__estimator__min_samples_leaf':[2,5,10,20], 'model__estimator__max_features':['sqrt',.5,1.0]}),
      'XGBoost':(tree(XGBClassifier(random_state=seed,n_jobs=1,tree_method='hist',eval_metric='logloss')),
         {'model__estimator__n_estimators':[100,200,300], 'model__estimator__max_depth':[2,3,5],
          'model__estimator__learning_rate':loguniform(.02,.2), 'model__estimator__subsample':[.8,1.],
          'model__estimator__colsample_bytree':[.8,1.], 'model__estimator__reg_lambda':loguniform(.1,10)}),
      'LightGBM':(tree(LGBMClassifier(random_state=seed,n_jobs=1,verbosity=-1,deterministic=True,force_col_wise=True)),
         {'model__estimator__n_estimators':[100,200,300], 'model__estimator__num_leaves':[7,15,31],
          'model__estimator__learning_rate':loguniform(.02,.2),'model__estimator__min_child_samples':[10,20,50],
          'model__estimator__reg_lambda':loguniform(.1,10)})}


def run(args):
    root=args.data; out=args.output; out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'protocol.json').read_text())
    results=[]; fairrows=[]
    for dataset in ['german','taiwan']:
        d=root/dataset
        x=pd.read_csv(d/'features.csv',index_col='row_id')
        y=pd.read_csv(d/'target.csv',index_col='row_id')['default']
        a=pd.read_csv(d/'protected_attributes.csv',index_col='row_id',keep_default_na=False)
        spec=protocol['datasets'][dataset]
        for seed in args.seeds:
            split=pd.read_csv(d/f'split_{seed}.csv',index_col='row_id')['split']
            tr,va,te=[split.index[split==s] for s in ['train','validation','test']]
            assert set(x.index)==set(y.index)==set(a.index)==set(split.index)
            for name,(pipeline,grid) in models(spec['categorical_predictors'],spec['numeric_predictors'],seed).items():
                dest=out/f'{dataset}_{seed}_{name}';dest.mkdir(exist_ok=True)
                print(f'START {dataset} seed={seed} {name}: 30 candidates x 5 CV folds',flush=True)
                started=time.time()
                search=RandomizedSearchCV(pipeline,grid,n_iter=30,scoring='roc_auc',
                    cv=StratifiedKFold(5,shuffle=True,random_state=seed),random_state=seed,
                    n_jobs=args.jobs,pre_dispatch=args.jobs,error_score='raise',return_train_score=False)
                search.fit(x.loc[tr],y.loc[tr])
                best=search.best_estimator_
                pv=best.predict_proba(x.loc[va])[:,1]
                precision,recall,thresholds=precision_recall_curve(y.loc[va],pv)
                f1=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],
                             out=np.zeros_like(precision[:-1]),where=(precision[:-1]+recall[:-1])>0)
                threshold=float(thresholds[np.argmax(f1)]) # ties choose smallest threshold
                pt=best.predict_proba(x.loc[te])[:,1]; pred=(pt>=threshold).astype(int)
                yt=y.loc[te].to_numpy()
                assert np.isfinite(pt).all() and ((pt>=0)&(pt<=1)).all()
                auc=roc_auc_score(yt,pt); fpr,tpr,_=roc_curve(yt,pt)
                row={'dataset':dataset,'seed':seed,'model':name,'n_test':len(te),'cv_auc':search.best_score_,
                     'threshold':threshold,'auc':auc,'gini':2*auc-1,'ks':float(np.max(tpr-fpr)),
                     'precision':precision_score(yt,pred,zero_division=0),'recall':recall_score(yt,pred,zero_division=0),
                     'f1':f1_score(yt,pred),'brier':brier_score_loss(yt,pt),'accuracy':accuracy_score(yt,pred),
                     'elapsed_seconds':time.time()-started}
                results.append(row)
                pd.DataFrame(results).to_csv(out/'performance.csv',index=False)
                pd.DataFrame({'row_id':te,'actual_default':yt,'probability_default':pt,'predicted_default':pred}).to_csv(dest/'test_predictions.csv',index=False)
                pd.DataFrame(search.cv_results_).to_csv(dest/'search_results.csv',index=False)
                (dest/'selection.json').write_text(json.dumps({'best_params':search.best_params_,'threshold':threshold,'best_cv_auc':search.best_score_},indent=2))
                joblib.dump(best,dest/'pipeline.joblib')
                for attr in a:
                    r=(1-y.loc[tr]).groupby(a.loc[tr,attr]).mean()
                    priv=str(r.idxmax()) if r.nunique()>1 else None
                    groups=a.loc[te,attr].to_numpy()
                    point=fairness(yt,pred,groups,priv)
                    rng=np.random.default_rng(seed)
                    boot=np.array([fairness(yt[ix],pred[ix],groups[ix],priv) for ix in
                                   (rng.integers(0,len(yt),len(yt)) for _ in range(1000))])
                    for j,metric in enumerate(['DPD_signed_approval','EOD_default','DIR_approval']):
                        valid=boot[:,j][np.isfinite(boot[:,j])]
                        ci=np.quantile(valid,[.025,.975]) if len(valid) and np.isfinite(point[j]) else [np.nan,np.nan]
                        fairrows.append({'dataset':dataset,'seed':seed,'model':name,'attribute':attr,
                          'privileged_train':priv,'metric':metric,'estimate':point[j],
                          'ci_low':ci[0],'ci_high':ci[1],'valid_bootstrap':len(valid),'requested_bootstrap':1000})
                pd.DataFrame(fairrows).to_csv(out/'fairness.csv',index=False)
                print(f'DONE {dataset} {name}: AUC={auc:.4f}, F1={row["f1"]:.4f}, seconds={row["elapsed_seconds"]:.1f}',flush=True)
    (out/'environment.json').write_text(json.dumps({p:md.version(p) for p in
                 ['numpy','pandas','scipy','scikit-learn','xgboost','lightgbm','joblib']},indent=2))
    print('ALL REQUESTED BASELINES COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('outputs'))
    p.add_argument('--output',type=Path,default=Path('baseline_results'))
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--jobs',type=int,default=4)
    run(p.parse_args())
