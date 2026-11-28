"""Paired participant bootstrap AUROC difference (B minus A)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def compare(a,b,n=5000,seed=42):
    required=['participant','split','tb_label','score']
    for d in [a,b]:
        if not set(required)<=set(d) or d[required].isna().any().any() or d.participant.duplicated().any():
            raise ValueError('Require unique participant IDs and complete participant,split,tb_label,score fields.')
        if not d.tb_label.isin([0,1]).all() or not np.isfinite(d.score).all():
            raise ValueError('Labels must be binary and scores finite.')
    rows=[]
    for k,split in enumerate(['test_in','test_country']):
        aa=a[a.split.eq(split)];bb=b[b.split.eq(split)]
        if set(aa.participant)!=set(bb.participant):
            raise ValueError(f'{split}: participant sets differ; investigate exclusions before comparing.')
        d=aa.merge(bb,on='participant',validate='one_to_one',suffixes=('_a','_b')).sort_values('participant')
        if not d.tb_label_a.eq(d.tb_label_b).all():raise ValueError('TB labels disagree.')
        y=d.tb_label_a.to_numpy();sa=d.score_a.to_numpy();sb=d.score_b.to_numpy()
        if set(y)!={0,1}:raise ValueError('Each test split must contain both classes.')
        neg=np.flatnonzero(y==0);pos=np.flatnonzero(y==1);rng=np.random.default_rng(seed+k);draws=[]
        for _ in range(n):
            i=np.r_[rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)]
            draws.append(roc_auc_score(y[i],sb[i])-roc_auc_score(y[i],sa[i]))
        lo,hi=np.quantile(draws,[.025,.975]);auca=roc_auc_score(y,sa);aucb=roc_auc_score(y,sb)
        rows.append(dict(split=split,n=len(y),auroc_a=auca,auroc_b=aucb,difference_b_minus_a=aucb-auca,ci_low=lo,ci_high=hi,includes_zero=bool(lo<=0<=hi),bootstrap_resamples=n,seed=seed+k))
    return pd.DataFrame(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--a',required=True);p.add_argument('--b',required=True);p.add_argument('--out',required=True);p.add_argument('--resamples',type=int,default=5000);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.resamples<100:p.error('Use at least 100 resamples.')
    r=compare(pd.read_csv(args.a,dtype={'participant':str}),pd.read_csv(args.b,dtype={'participant':str}),args.resamples,args.seed)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);r.to_csv(args.out,index=False);print(r.to_string(index=False))
