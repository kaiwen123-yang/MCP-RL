"""E06. Re-score stored test probabilities with identical foot-window masks."""
from p03.e06_train import getdata, B,D,NEW,REUSE,KEYS,FOLDS,SEEDS,TARGETS,sha,head,put,read,FLAGS
import os,json,csv,time
from pathlib import Path
import numpy as np

RUN=B/'MCP-RL-p03-4f176f633517/work/p03/P03-dev-E06'
OUT=Path('work/p03/P03-dev-E06-score')
SLICES=('all','transition','revisit','revisit_switch','soft_loaded','revisit_loaded','private_common')
ARMS=tuple(REUSE)+tuple(NEW)

def bins(p,y,run,mask):
    g=run[mask].astype(int)
    pred=p[mask].astype('d')
    label=y[mask].astype('d')
    slot=g*10+np.minimum(9,(pred*10).astype(int))
    return np.stack([np.bincount(slot,weights=w,minlength=240).reshape(24,10)
                    for w in [None,pred,label,(pred-label)**2]],-1)
def metric(q):
    n,ph,rate,ss=q.sum(axis=-2)
    if not n:return None
    return dict(n=int(n),positives=int(rate),brier=float(ss/n),observed=float(rate/n),
                predicted=float(ph/n),ece10=float(abs(q[:,1]-q[:,2]).sum()/n),bias=float((ph-rate)/n))
def avg(seq):
    good=[r for r in seq if r is not None]
    if not good:return None
    return {k:float(np.mean([r[k] for r in good])) for k in ('brier','observed','predicted','ece10','bias')}
def main():
    assert os.environ.get('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    OUT.mkdir(parents=True,exist_ok=False)
    z,audit=getdata()
    summ=read(RUN/'summary.json')
    assert summ['state']=='done' and sha(RUN/'fits.json')==summ['fit_digest']
    fits=read(RUN/'fits.json')
    assert len(fits)==162 and len({r['digest'] for r in fits if r['new']})==108
    run=z['run'];spec=np.array([r['specimen'] for r in audit])
    parents=np.array([r['parent'] for r in audit])
    names=sorted(set(parents))
    pp=[np.where(parents==parent)[0] for parent in names]
    idx=[np.where(spec==fold)[0] for fold in FOLDS]
    assert len(names)==4 and all(len(ids)==6 for ids in pp)
    masks=np.zeros((4,len(SLICES),len(run),4),bool)
    both=(z['ptr'][:,KEYS.index('support')]>=0)&(z['ptr'][:,KEYS.index('private')]>=0)
    for t in range(4):
        rev=z['revisit'][:,t//2];sw=z['transition'][:,t]
        loaded=z['y'][:,2*(t//2)+1]>0
        masks[t]=np.stack([np.ones_like(rev),sw,rev,rev&sw,z['soft'][:,t//2]&loaded,rev&loaded,both])
    assert masks[3,4].sum()==73170
    # A row belongs to exactly one held fold per seed. No threshold or bin fit.
    shape=(len(ARMS),3,4,len(SLICES),24,10,4)
    cube=np.zeros(shape,'d')
    holds={}
    for h in FOLDS:
        te=np.load(RUN/f'index-{h}.npy')
        assert np.array_equal(te,np.flatnonzero(spec[run]==h))
        holds[h]=te
    for a,arm in enumerate(ARMS):
        for s,seed in enumerate(SEEDS):
            pred=np.full(z['y'].shape,np.nan,'f')
            for h in FOLDS:
                r,=[x for x in fits if (x['arm'],x['seed'],x['hold'])==(arm,seed,h)]
                assert sha(Path(r['checkpoint']))==r['digest'] and sha(RUN/r['prob'])==r['prob_sha256']
                te=holds[h];values=np.load(RUN/r['prob'])
                assert np.allclose(np.mean((values.astype('d')-z['y'][te])**2,axis=(0,2)),r['brier'],atol=1e-7,rtol=0.)
                pred[te]=values
            assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
            rr=np.broadcast_to(run[:,None],(len(run),4))
            for t in range(4):
                for j in range(len(SLICES)):
                    cube[a,s,t,j]=bins(pred[:,t],z['y'][:,t],rr,masks[t,j])
        put(OUT/'status.json',dict(state='scoring',completed=a+1,source=head()))
    counts=cube.sum(axis=-2)
    assert (counts[:,:,:,:,:,:1]==counts[:1,:1,:,:,:,:1]).all()
    assert (counts[:,:,:,:,:,2]==counts[:1,:1,:,:,:,2]).all()
    f=OUT/'calibration.npz'
    np.savez_compressed(f,values=cube,axes=['arm','seed','target','subset','run','bin','field'],
            fields=['count','sum_probability','sum_positive','sum_squared_error'],arms=ARMS,subsets=SLICES,
            targets=TARGETS,seeds=SEEDS,parents=parents,specimen=spec,cases=[d['case'] for d in audit],
            bins=np.linspace(0,1,11))
    summary={}; parent_table={};individual=[]
    for t,target in enumerate(TARGETS):
        summary[target]={};parent_table[target]={}
        for j,label in enumerate(SLICES):
            bucket=summary[target][label]={}
            parent_table[target][label]={}
            for a,arm in enumerate(ARMS):
                pooled=[];folds=[];per=[];runs=[]
                for s,seed in enumerate(SEEDS):
                    q=cube[a,s,t,j]
                    pooled.append(metric(q.sum(0)))
                    folds.extend([metric(q[i].sum(0)) for i in idx])
                    per.append([metric(q[i].sum(0)) for i in pp])
                    cur=[metric(r) for r in q]
                    runs.extend([avg([cur[i] for i in ids]) for ids in pp])
                    for i,score in enumerate(cur):
                        individual.append(dict(arm=arm,seed=seed,target=target,subset=label,hold=spec[i],
                            parent=parents[i],case=audit[i]['case'],**(score or {'n':0,'positives':0})))
                rec=dict(n=int(masks[t,j].sum()),n_positive=int((masks[t,j]&z['y'][:,t].astype(bool)).sum()),
                         pooled=avg(pooled),parent_mean=avg([r for seq in per for r in seq]),
                         run_parent_mean=avg(runs),fold_mean=avg(folds))
                if j==0:assert abs(rec['fold_mean']['brier']-summ['macro_brier'][arm][t])<1e-7
                bucket[arm]=rec
                parent_table[target][label][arm]={name:dict(n=int(masks[t,j,np.isin(run,pp[k])].sum()),
                            metrics=avg([seq[k] for seq in per])) for k,name in enumerate(names)}
    with (OUT/'by_run.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(individual[0]));writer.writeheader();writer.writerows(individual)
    put(OUT/'metrics.json',summary);put(OUT/'by_parent.json',parent_table)
    compact={t:{j:{arm:[v['n'],v['n_positive'],v['pooled']['brier'],v['pooled']['ece10'],
            v['parent_mean']['brier'],v['parent_mean']['ece10'],v['fold_mean']['brier'],v['run_parent_mean']['brier']]
            for arm,v in block.items() if v['pooled']} for j,block in groups.items()} for t,groups in summary.items()}
    put(OUT/'table.json',compact)
    result=dict(id=OUT.name,state='done',source=head(),fits=summ['fit_digest'],predictions=162,models=108,reused=54,
        windows=len(run),foot_windows=4*len(run),records=len(individual),parents=names,targets=TARGETS,
        column_order=['n','positive','pooled_brier','pooled_ece10','parent_brier','parent_ece10','fold_brier','run_parent_brier'],
        hashes={k:sha(OUT/k) for k in ['calibration.npz','by_run.csv','metrics.json','by_parent.json','table.json']},
        completed=time.time(),passed=False,formal=False,**FLAGS)
    put(OUT/'summary.json',result);put(OUT/'status.json',result)
    print(json.dumps(result))
if __name__=='__main__':main()
