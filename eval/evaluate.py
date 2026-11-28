"""T24/T25: evaluate one model's participant-level predictions, without retraining.

python evaluate.py --predictions inputs/predictions.csv --config inputs/config.json \
    --metrics inputs/metrics.csv --scores inputs/scores.csv \
    --splits inputs/splits.csv --excluded inputs/excluded_participants.csv --out results
"""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, roc_curve

SPLITS = ['val', 'test_in', 'test_country']
METRICS = ['auroc', 'sensitivity', 'specificity']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(d, cols, name):
    if set(cols) - set(d.columns):
        raise ValueError(f'{name}: missing columns {sorted(set(cols)-set(d.columns))}')
    if d[cols].isna().any().any():
        raise ValueError(f'{name}: missing required values')
    for c in cols:
        if d[c].astype(str).str.strip().eq('').any():
            raise ValueError(f'{name}: blank {c}')


def load_predictions(path, held_out='MG'):
    d = pd.read_csv(path, dtype={'participant': str})
    require(d, ['participant','country','tb_label','split','n_clips','score','prediction'], 'predictions')
    if d.participant.duplicated().any():
        raise ValueError('One row per participant required; duplicate IDs or split leakage found.')
    if not d.split.isin(['train']+SPLITS).all():
        raise ValueError('Unexpected split name.')
    for c in ['tb_label','score','prediction','n_clips']:
        d[c] = pd.to_numeric(d[c], errors='raise')
        if not np.isfinite(d[c]).all():
            raise ValueError(f'Nonfinite {c}')
    if not d.tb_label.isin([0,1]).all() or not d.prediction.isin([0,1]).all():
        raise ValueError('TB labels/predictions must be 0 or 1.')
    if not d.score.between(0,1).all():
        raise ValueError('Scores must be TB-positive scores in [0,1].')
    if (d.n_clips < 1).any() or (d.n_clips % 1 != 0).any():
        raise ValueError('n_clips must be positive integers.')
    for split in SPLITS:
        if set(d.loc[d.split == split, 'tb_label']) != {0,1}:
            raise ValueError(f'{split} must contain both TB classes.')
    if not d.loc[d.split=='test_country','country'].eq(held_out).all():
        raise ValueError('Unexpected held-out country.')
    if d.loc[d.split!='test_country','country'].eq(held_out).any():
        raise ValueError('Held-out country occurs outside test_country.')
    return d


def operating_metrics(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    if set(np.unique(y)) != {0,1}:
        raise ValueError('Both classes required.')
    pred = scores >= threshold
    tp = int(np.sum((y==1)&pred)); fn = int(np.sum((y==1)&~pred))
    tn = int(np.sum((y==0)&~pred)); fp = int(np.sum((y==0)&pred))
    sensitivity = tp/(tp+fn); specificity = tn/(tn+fp)
    return {'sensitivity':sensitivity, 'specificity':specificity,
            'accuracy':(tp+tn)/len(y), 'balanced_accuracy':(sensitivity+specificity)/2,
            'precision':tp/(tp+fp) if tp+fp else 0., 'f1':2*tp/(2*tp+fp+fn),
            'majority_accuracy':max(tp+fn,tn+fp)/len(y),
            'tn':tn,'fp':fp,'fn':fn,'tp':tp}


def select_threshold(y, scores, target=.9):
    """Largest observed threshold giving >=target sensitivity. Ties stay together."""
    y, scores = np.asarray(y), np.asarray(scores)
    if not 0 < target <= 1 or set(np.unique(y)) != {0,1}:
        raise ValueError('Target must be in (0,1] and validation must have both classes.')
    positives = np.sort(scores[y==1])[::-1]
    return float(positives[math.ceil(target*len(positives))-1])


def bootstrap(y, scores, thresholds, n_boot=5000, seed=42):
    """Resample participant rows within class; fixed model and thresholds.

    Same resampled participants used for both operating points. No resampling
    of coughs or refitting model/threshold. Returns B x thresholds x metrics.
    """
    if n_boot < 100:
        raise ValueError('Use at least 100 bootstrap replicates; default 5000.')
    y, scores = np.asarray(y), np.asarray(scores)
    if set(np.unique(y)) != {0,1}:
        raise ValueError('Both classes required for bootstrap.')
    rng = np.random.default_rng(seed)
    neg, pos = np.flatnonzero(y==0), np.flatnonzero(y==1)
    draws = np.empty((n_boot, len(thresholds), 3))
    for b in range(n_boot):
        idx = np.r_[rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)]
        yy, ss = y[idx], scores[idx]
        auc = float(roc_auc_score(yy,ss))
        for j,t in enumerate(thresholds):
            m = operating_metrics(yy,ss,t)
            draws[b,j] = [auc,m['sensitivity'],m['specificity']]
    return draws


def check_inputs(d, args, config):
    original_threshold = float(config['threshold'])
    if not np.isfinite(original_threshold) or not 0 <= original_threshold <= 1:
        raise ValueError('Invalid config threshold.')
    if not np.array_equal((d.score>=original_threshold).astype(int), d.prediction):
        raise ValueError('prediction does not match score >= config threshold.')
    checks = {'unique_participant_rows':True,'thresholded_labels_match':True,
              'held_out_country_separation':True}
    if args.scores:
        s = pd.read_csv(args.scores,dtype={'participant':str})
        require(s,['participant','split','score'],'scores')
        if s.participant.duplicated().any() or set(s.participant)!=set(d.participant):
            raise ValueError('Scores and predictions have different participant sets.')
        j=d.merge(s,on='participant',validate='one_to_one',suffixes=('_p','_s'))
        if not j.split_p.eq(j.split_s).all() or not np.allclose(j.score_p,j.score_s,rtol=0,atol=1e-12):
            raise ValueError('Scores and predictions disagree.')
        checks['scores_match_predictions'] = True
    if bool(args.splits) != bool(args.excluded):
        raise ValueError('Provide both --splits and --excluded for cohort checks.')
    if args.splits:
        s=pd.read_csv(args.splits,dtype={'participant':str})
        e=pd.read_csv(args.excluded,dtype={'participant':str})
        for name,t in [('splits',s),('excluded',e)]:
            require(t,['participant','split'],name)
            if t.participant.duplicated().any() or not t.split.isin(['train']+SPLITS).all():
                raise ValueError(f'{name}: duplicate participant or unknown split.')
        if (set(d.participant) & set(e.participant)) or ((set(d.participant) | set(e.participant)) != set(s.participant)):
            raise ValueError('Predictions + excluded do not exactly partition assigned participants.')
        j=pd.concat([d[['participant','split']],e[['participant','split']]]).merge(s,on='participant',validate='one_to_one',suffixes=('_p','_s'))
        if not j.split_p.eq(j.split_s).all():
            raise ValueError('Split assignments disagree.')
        expected=config.get('input_sha256',{}).get('splits.csv')
        if expected and digest(args.splits)!=expected:
            raise ValueError('splits.csv hash differs from config; obtain the correct version.')
        checks['assigned_equals_included_plus_excluded'] = True
        checks['splits_hash_matches_config'] = bool(expected)
    verified = []
    if args.metrics:
        supplied = pd.read_csv(args.metrics)
        if supplied.split.duplicated().any() or set(supplied.split)!=set(SPLITS):
            raise ValueError('metrics.csv must contain exactly val, test_in, test_country.')
        for split in SPLITS:
            sub=d[d.split==split]; y=sub.tb_label.to_numpy(); ss=sub.score.to_numpy()
            actual={'n_participants':len(sub),'n_positive':int(sum(y)),
                    'auroc':float(roc_auc_score(y,ss)), 'threshold':original_threshold,
                    **operating_metrics(y,ss,original_threshold)}
            row=supplied[supplied.split==split].iloc[0]
            for k,v in actual.items():
                if k not in row or not np.isclose(v,float(row[k]),atol=1e-10,rtol=1e-8):
                    raise ValueError(f'Existing metric mismatch: {split}/{k}')
                verified.append({'split':split,'metric':k,'supplied':float(row[k]),'recomputed':v,'passed':True})
        checks['all_supplied_metrics_reproduced'] = True
    return checks,verified


def make_plots(d, results, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'val':'#777777','test_in':'#2274A5','test_country':'#D65F38'}
    fig,ax=plt.subplots(figsize=(7,5))
    for split in SPLITS:
        sub=d[d.split==split]; fpr,tpr,_=roc_curve(sub.tb_label,sub.score)
        auc=roc_auc_score(sub.tb_label,sub.score)
        ax.plot(fpr,tpr,label=f'{split} (AUROC {auc:.3f})',color=colors[split])
    ax.plot([0,1],[0,1],color='#bbbbbb',ls='--',label='Chance ranking')
    ax.set(xlabel='False-positive rate (1 - specificity)',ylabel='Sensitivity',
           title='MFCC + logistic regression: participant ROC curves',xlim=(0,1),ylim=(0,1.02))
    ax.legend(loc='lower right');fig.tight_layout();fig.savefig(out/'roc_curves.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    max_count = int(results[['tn','fp','fn','tp']].to_numpy().max())
    for i,op in enumerate(['original','validation_sens90']):
        for j,split in enumerate(SPLITS):
            r=results[(results.operating_point==op)&(results.split==split)].iloc[0]
            mat=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int);ax=axes[i,j]
            ax.imshow(mat,cmap='Blues',vmin=0,vmax=max_count)
            for a in range(2):
                for b in range(2):ax.text(b,a,str(mat[a,b]),ha='center',va='center',fontsize=15,color='white' if mat[a,b]>max_count*.55 else 'black')
            ax.set_xticks([0,1],['Negative','Positive']);ax.set_yticks([0,1],['Negative','Positive'])
            ax.set_xlabel('Predicted TB');ax.set_ylabel('True TB')
            ax.set_title(f'{split}\n{op}: threshold {r.threshold:.4f}',fontsize=10)
    fig.suptitle('Same model, two classification thresholds',fontsize=15)
    fig.tight_layout();fig.savefig(out/'confusion_matrices_both_thresholds.png',dpi=180);plt.close(fig)


def run(args):
    if args.n_bootstrap<100 or not 0<args.target_sensitivity<=1:
        raise ValueError('Invalid bootstrap count or sensitivity target.')
    d=load_predictions(args.predictions,args.held_out_country)
    config=json.loads(Path(args.config).read_text())
    checks,verified=check_inputs(d,args,config)
    val=d[d.split=='val']
    threshold90=select_threshold(val.tb_label,val.score,args.target_sensitivity)
    original=float(config['threshold'])
    thresholds=[original,threshold90]; ops=['original','validation_sens90']
    rows=[]; bootstrap_frames=[]
    for i,split in enumerate(SPLITS):
        sub=d[d.split==split];y=sub.tb_label.to_numpy();scores=sub.score.to_numpy()
        draws=bootstrap(y,scores,thresholds,args.n_bootstrap,args.seed+i)
        for j,(op,t) in enumerate(zip(ops,thresholds)):
            ci=np.quantile(draws[:,j,:],[.025,.975],axis=0)
            row={'operating_point':op,'split':split,'threshold':t,'n_participants':len(sub),
                 'n_positive':int(sum(y)),'n_negative':int(sum(y==0)),
                 'auroc':float(roc_auc_score(y,scores)),**operating_metrics(y,scores,t)}
            for k,name in enumerate(METRICS):
                row[name+'_ci_low']=float(ci[0,k]);row[name+'_ci_high']=float(ci[1,k])
            rows.append(row)
            boot=pd.DataFrame(draws[:,j,:],columns=METRICS)
            boot.insert(0,'replicate',np.arange(args.n_bootstrap));boot.insert(0,'split',split);boot.insert(0,'operating_point',op)
            bootstrap_frames.append(boot)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    results=pd.DataFrame(rows);results.to_csv(out/'metrics_with_ci.csv',index=False)
    results[results.operating_point=='original'].to_csv(out/'T24_original_threshold.csv',index=False)
    results[results.operating_point=='validation_sens90'].to_csv(out/'T25_validation_sens90.csv',index=False)
    pd.concat(bootstrap_frames).to_csv(out/'bootstrap_replicates.csv.gz',index=False,compression='gzip')
    if verified:pd.DataFrame(verified).to_csv(out/'verification_against_yuchen.csv',index=False)
    # Training rows are used only for input integrity checks, never reported as test performance.
    evaluation=d[d.split.isin(SPLITS)].copy()
    evaluation['prediction_original']=(evaluation.score>=original).astype(int)
    evaluation['prediction_sens90']=(evaluation.score>=threshold90).astype(int)
    evaluation.to_csv(out/'participant_evaluation.csv',index=False)
    cohort=d.groupby('split').agg(included=('participant','size'),tb_positive=('tb_label','sum'),usable_clips=('n_clips','sum')).reindex(['train']+SPLITS)
    if args.excluded:
        e=pd.read_csv(args.excluded);cohort['excluded']=e.groupby('split').size().reindex(cohort.index,fill_value=0)
        cohort['assigned']=cohort.included+cohort.excluded
    cohort.to_csv(out/'cohort_audit.csv')
    metadata={'model':args.model_name,
        'pooling_from_config':config.get('pooling'), 'model_parameters':config.get('logistic_regression'),
        'model_selection_from_config':config.get('selection'),
        'original_threshold':original,'sensitivity_target':args.target_sensitivity,
        'validation_selected_threshold':threshold90,'decision_rule':'score >= threshold',
        'threshold_selection_rule':'Highest observed validation threshold with sensitivity >= target',
        'held_out_country':args.held_out_country,'input_checks':checks,
        'bootstrap':{'replicates':args.n_bootstrap,'base_seed':args.seed,
            'split_seeds':{s:args.seed+i for i,s in enumerate(SPLITS)},
            'method':'class-stratified participant bootstrap; 2.5th/97.5th percentiles',
            'thresholds':'fixed in all bootstrap replicates'},
        'input_sha256':{name:digest(getattr(args,name)) for name in ['predictions','config','metrics','scores','splits','excluded'] if getattr(args,name)},
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__},
        'limitations':['Intervals condition on fitted model, fixed threshold and observed class counts.',
            'Training/model-selection/threshold-selection uncertainty is not included.',
            'Validation results are descriptive and potentially optimistic because validation selected the model and thresholds.',
            'No augmented model is included; this analysis cannot establish augmentation benefits.',
            'Input checks cannot prove training code avoided test data.'],
        'reference_model_note':'This run evaluates only the supplied predictions; paired comparisons require another aligned score file.'}
    (out/'evaluation_metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    if not args.no_plots:make_plots(d,results,out)
    print(results[['operating_point','split','threshold','auroc','sensitivity','specificity','tn','fp','fn','tp']].to_string(index=False))
    return results,metadata


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-name',required=True,help='Explicit run label, e.g. B3 or HeAR_aug')
    p.add_argument('--predictions',required=True);p.add_argument('--config',required=True)
    p.add_argument('--metrics');p.add_argument('--scores');p.add_argument('--splits');p.add_argument('--excluded')
    p.add_argument('--out',default='results');p.add_argument('--n-bootstrap',type=int,default=5000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--target-sensitivity',type=float,default=.9,choices=[.9],help='T25 uses a fixed 90%% validation sensitivity target.')
    p.add_argument('--held-out-country',default='MG');p.add_argument('--no-plots',action='store_true')
    return p


if __name__=='__main__':
    p=parser()
    try:run(p.parse_args())
    except (ValueError,KeyError) as e:p.exit(2,f'ERROR: {e}\n')
