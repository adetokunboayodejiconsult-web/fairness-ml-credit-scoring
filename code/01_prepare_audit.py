"""Stage 1 only: deterministic preparation and audit; no model fitting.
Usage: python 01_prepare_audit.py --input-dir ../upload --output-dir outputs
"""
import argparse
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(root):
    datasets, hashes = {}, {}
    for path in sorted(root.glob('*.zip')):
        with ZipFile(path) as z:
            if 'german.data' in z.namelist():
                d = pd.read_csv(z.open('german.data'), sep=r'\s+', header=None,
                                names=[f'A{i}' for i in range(1,21)]+['target_raw'])
                assert set(d.target_raw.unique()) == {1,2}
                datasets['german'] = d
            elif 'default of credit card clients.xls' in z.namelist():
                datasets['taiwan'] = pd.read_excel(z.open('default of credit card clients.xls'), header=1)
            else:
                continue
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert set(datasets) == {'german', 'taiwan'}, 'Both original UCI archives are required.'
    return datasets, hashes


def prepare(name, raw, cutoff):
    d = raw.copy()
    if name == 'taiwan':
        d['EDUCATION'] = d.EDUCATION.replace({0:4,5:4,6:4})
        d['MARRIAGE'] = d.MARRIAGE.replace({0:3})
        y = d['default payment next month'].astype(int)
        a = pd.DataFrame({'sex':d.SEX.map({1:'male',2:'female'}),
                          'age':np.where(d.AGE < cutoff,'younger','older'),
                          'education':np.where(d.EDUCATION.isin([1,2]),'higher','other'),
                          'marriage':np.where(d.MARRIAGE == 1,'married','not_married')})
        x = d.drop(columns=['ID','SEX','AGE','EDUCATION','MARRIAGE','default payment next month'])
        bills = [f'BILL_AMT{i}' for i in range(1,7)]
        assert (d.LIMIT_BAL > 0).all()
        x['credit_utilisation'] = d[bills].mean(axis=1)/d.LIMIT_BAL
        pay_status = ['PAY_0']+[f'PAY_{i}' for i in range(2,7)]
        x['months_delayed'] = (d[pay_status] > 0).sum(axis=1)
        # September payment / August bill through May payment / April bill.
        # April payment has no March bill in this dataset: only five pairs.
        ratios = pd.concat([d[f'PAY_AMT{i}']/d[f'BILL_AMT{i+1}'].where(d[f'BILL_AMT{i+1}']>0)
                            for i in range(1,6)],axis=1)
        x['payment_to_bill_ratio'] = ratios.mean(axis=1)
        categories = pay_status
        primary = 'sex'  # Provisional choice: thesis does not name the primary attribute.
    else:
        y = (d.target_raw == 2).astype(int)
        a = pd.DataFrame({'age':np.where(d.A13 < cutoff,'younger','older'),
                          'foreign_worker':d.A20.map({'A201':'yes','A202':'no'})})
        x = d.drop(columns=['A9','A13','A20','target_raw'])
        categories = [c for c in x if x[c].dtype == object]
        primary = 'age'
    assert set(y.unique()) == {0,1}
    assert not a.isna().any().any()
    return x, a, y, categories, primary


def run(root, out, cutoff=25):
    out.mkdir(parents=True,exist_ok=True)
    datasets, hashes = load_data(root)
    summary, group_rows, split_rows = [], [], []
    protocol = {'stage':'preparation only; no fitted models or performance estimates',
                'age_cutoff':cutoff,'seeds':[42,43,44,45,46],
                'primary_attributes_provisional':{'taiwan':'sex','german':'age'},
                'target':'1=default/bad risk; 0=non-default/good risk',
                'favourable_decision_for_future_DPD_DIR':'predicted non-default (0)',
                'input_sha256':hashes,'datasets':{}}
    for name, raw in datasets.items():
        x,a,y,cats,primary = prepare(name,raw,cutoff)
        dest=out/name; dest.mkdir(exist_ok=True)
        x.to_csv(dest/'features.csv',index_label='row_id')
        a.to_csv(dest/'protected_attributes.csv',index_label='row_id')
        y.rename('default').to_csv(dest/'target.csv',index_label='row_id')
        raw.drop(columns=['ID'],errors='ignore').describe(include='all').to_csv(dest/'raw_descriptives.csv')
        summary.append({'dataset':name,'records':len(raw),'defaults':int(y.sum()),
                        'default_percent':float(y.mean()*100),'raw_missing_cells':int(raw.isna().sum().sum()),
                        'duplicate_records_excluding_ID':int(raw.drop(columns=['ID'],errors='ignore').duplicated().sum()),
                        'predictors_before_encoding':x.shape[1],
                        'constructed_missing_cells':int(x.isna().sum().sum())})
        protocol['datasets'][name]={'categorical_predictors':cats,
                                   'numeric_predictors':[c for c in x if c not in cats]}
        strata=y.astype(str)+'_'+a[primary]
        for seed in protocol['seeds']:
            tr, hold=train_test_split(np.arange(len(y)),test_size=.30,random_state=seed,stratify=strata)
            va,te=train_test_split(hold,test_size=.50,random_state=seed,stratify=strata.iloc[hold])
            assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
            assert len(tr)+len(va)+len(te)==len(y)
            split=pd.Series(index=y.index,dtype='object',name='split')
            privileged={}
            for attr in a:
                rates=(1-y.iloc[tr]).groupby(a[attr].iloc[tr]).mean()
                privileged[attr]=None if rates.nunique()==1 else str(rates.idxmax())
            for label,ids in [('train',tr),('validation',va),('test',te)]:
                split.iloc[ids]=label
                split_rows.append({'dataset':name,'seed':seed,'split':label,'n':len(ids),'defaults':int(y.iloc[ids].sum())})
                for attr in a:
                    for group in sorted(a[attr].unique()):
                        selected=[i for i in ids if a.loc[i,attr]==group]
                        group_rows.append({'dataset':name,'seed':seed,'split':label,'attribute':attr,
                            'group':group,'n':len(selected),'defaults':int(y.iloc[selected].sum()),
                            'default_rate':float(y.iloc[selected].mean()),
                            'privileged_from_train':privileged[attr],
                            'both_outcomes_present':y.iloc[selected].nunique()==2})
            split.to_csv(dest/f'split_{seed}.csv',index_label='row_id')
        # Replicated predictor patterns can span splits even with distinct row IDs.
        split=pd.read_csv(dest/'split_42.csv',index_col='row_id')['split']
        fingerprints=pd.util.hash_pandas_object(x,index=False)
        crossing=pd.DataFrame({'fingerprint':fingerprints,'split':split}).groupby('fingerprint')['split'].nunique()
        protocol['datasets'][name]['feature_patterns_crossing_split_42']=int((crossing>1).sum())
    pd.DataFrame(summary).to_csv(out/'data_audit.csv',index=False)
    pd.DataFrame(group_rows).to_csv(out/'group_audit.csv',index=False)
    pd.DataFrame(split_rows).to_csv(out/'split_audit.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    versions={p:md.version(p) for p in ['numpy','pandas','scikit-learn','xlrd']}
    (out/'environment.json').write_text(json.dumps(versions,indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
    print('Predictor patterns crossing splits:',{n:v['feature_patterns_crossing_split_42'] for n,v in protocol['datasets'].items()})


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs'))
    parser.add_argument('--age-cutoff',type=int,default=25)
    args=parser.parse_args()
    run(args.input_dir,args.output_dir,args.age_cutoff)
