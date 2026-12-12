"""Read out direct 5kHz load predictions with event, risk and opportunity denominators."""
import os,csv,json
from collections import defaultdict
from pathlib import Path
from itertools import combinations
import numpy as np
from p03.e07_train import get,read,sha,put,head,B,SEEDS,FOLDS,ARMS,CUTS,FLAGS
RUN=B/'MCP-RL-p03-f73acdfa1ff3/work/p03/P03-dev-E07'
OUT=Path('work/p03/P03-dev-E07-score-r1')
def scores(y,p):
    if not len(y):return None
    result=dict(n=len(y),mae_ms=float(abs(y-p[:,2]).mean()),bias_ms=float((p[:,2]-y).mean()))
    for j,h in enumerate((350,400)):
        target=y<=h
        prob=p[:,j]; ix=np.minimum((prob*10).astype(int),9)
        gap=np.bincount(ix,weights=prob-target,minlength=10)
        result.update({f'brier{h}':float(((target-prob)**2).mean()),f'ece{h}':float(abs(gap).sum()/len(ix)),
                       f'p{h}':float(prob.mean()),f'rate{h}':float(target.mean())})
    return result
def avg(values):
    v=[z for z in values if z is not None]
    if not v:return None
    return {k:float(np.mean([r[k] for r in v])) for k in v[0] if k!='n'}
def main():
    assert os.getenv('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    OUT.mkdir(parents=True,exist_ok=False)
    info=read(RUN/'summary.json'); assert sha(RUN/'fits.json')==info['fit_sha'] and info['models']==108
    fits=read(RUN/'fits.json')
    assert len({r['weight_sha'] for r in fits})==108 and all(r['delta']>0 for r in fits)
    rec,x=get();n=len(rec)
    for h in FOLDS:
        donors=np.load(RUN/f'donors-{h}.npy')
        assert np.all((x['fold'][donors]>0)&(x['fold'][donors]!=h))
        assert np.all(x['track'][donors]!=x['track']) and np.all(x['diagonal'][donors]==x['diagonal'])
    y=x['load_ms'];nxt=np.array([r['next_issue_ms'] for r in rec])
    confirmed=np.array([r['confirmed_ms'] for r in rec])
    main=x['fold']>0; transfer=~main
    # F03 has 36 alternative trajectories. Collapse identical primary transport
    # reads to the 12 no_wait events for the main transfer diagnostic.
    unique=transfer & (np.array([r['arm'] for r in rec])=='no_wait')
    assert unique.sum()==12
    tables={};rr=[];pairs={};coverage={};all_preds={}
    for name in ARMS:
        by_seed=[]
        for seed in SEEDS:
            pp=np.zeros((n,len(CUTS),3,3),'d');count=np.zeros(n,int)
            for h in FOLDS:
                r,=[e for e in fits if e['arm']==name and e['fold']==h and e['seed']==seed]
                ix=np.load(RUN/f'index-{h}.npy')
                assert np.array_equal(np.where((x['fold']==h)|transfer)[0],ix)
                assert sha(RUN/r['pred'])==r['pred_sha'] and sha(RUN/r['checkpoint'])==r['weight_sha']
                pp[ix]+=np.load(RUN/r['pred']);count[ix]+=1
            assert np.all(count[main]==1) and np.all(count[transfer]==4)
            pp/=count[:,None,None,None]
            assert np.isfinite(pp).all() and pp[:,:,:,:2].min()>=0 and pp[:,:,:,:2].max()<=1
            by_seed.append(pp)
        all_preds[name]=np.stack(by_seed)
    for name in ['full','no_load','no_action']:
        # Before issue, every proposed action gets its own forecast. All
        # actual sibling outcomes from a parent see the same forecast menu.
        for j in range(4):
            mask=transfer&(x['parent']==str(j))
            p=all_preds[name][:,mask,0]
            assert np.max(abs(p-p[:,:1]))<1.e-5
    for k,cut in enumerate(CUTS):
        target=y>cut
        timing=(nxt>=cut+20)
        allowed=main&target&timing
        selections={'risk':main&target,'lead20':allowed,'lead40':main&target&(nxt>=cut+40),
                    'confirmed_pending':main&target&(confirmed>cut),'F03_first':unique&target,
                    'F03_all':transfer&target,'F03_lead20':unique&target&timing}
        counts=dict(n=int(main.sum()),already_load=int((main&~target).sum()),already_next=int((main&(nxt<=cut)).sum()),
                    committed_before_or_at_cut=int(sum(r['commit_ms']<=cut for r in rec if r['domain']=='W63')),
                    n_risk=int((main&target).sum()),lead20=int(allowed.sum()),lead40=int(selections['lead40'].sum()),
                    earlier_than_first_action=bool(cut==0))
        coverage[str(cut)]=counts
        for title,m in selections.items():
            group=tables[f'{cut}-{title}']={}
            if not m.any():continue
            parents=sorted(set(x['parent'][m]))
            for name,raw in all_preds.items():
                # Conditional evaluation indexes the recorded proposal off-line.
                p=raw[:,np.arange(n),k,x['act']]
                if cut==0 and name in ('full','no_load'):
                    marginal=raw[:,:,k].mean(2)
                    group[name+'_uniform_menu']=dict(n=int(m.sum()),
                        pooled=avg([scores(y[m],v[m]) for v in marginal]),
                        by_parent=avg([scores(y[s],v[s]) for j in parents for s in [m&(x['parent']==j)] for v in marginal]))
                parent_scores=[]
                for parent in parents:
                    z=m&(x['parent']==parent)
                    for h,seed in enumerate(SEEDS):
                        record=scores(y[z],p[h,z]);parent_scores.append(record)
                        rr.append(dict(cut_ms=cut,subset=title,parent=parent,arm=name,seed=seed,**record))
                group[name]=dict(n=int(m.sum()),groups=len(parents),by_parent=avg(parent_scores),
                                 pooled=avg([scores(y[m],v[m]) for v in p]))
        if cut>0:
            for name,raw in all_preds.items():
                pre=raw[:,np.arange(n),0,x['act']]
                now=raw[:,np.arange(n),k,x['act']]
                old=((pre[:,:,0]-(y<=350))**2).mean(0)
                new=((now[:,:,0]-(y<=350))**2).mean(0)
                gain=old-new
                pairs[f'{cut}-{name}']=dict(n=int(allowed.sum()),better=int((gain[allowed]>0).sum()),
                   worse=int((gain[allowed]<0).sum()),tied=int((gain[allowed]==0).sum()),
                   mean_delta_brier350=float(-gain[allowed].mean()),prior_brier350=float(old[allowed].mean()),
                   updated_brier350=float(new[allowed].mean()),
                   mean_delta_mae_ms=float((abs(now[:,:,2]-y)-abs(pre[:,:,2]-y))[:,allowed].mean()))
    stress={}
    for name,p in all_preds.items():
        cases=[]
        for j in range(4):
            ids=np.flatnonzero(unique&(x['parent']==str(j)))
            ids=ids[np.argsort(x['act'][ids])]
            assert len(ids)==3 and np.array_equal(x['act'][ids],[0,1,2])
            pred=p[:,ids[0],0,:,2].mean(0)
            actual=y[ids]
            pairs3=[(a,b) for a,b in combinations(range(3),2) if abs(actual[a]-actual[b])>2.]
            cases.append(dict(parent=j,observed=actual.tolist(),predicted=pred.tolist(),pairs_gt_2ms=len(pairs3),
               correct_direction=sum(bool((pred[a]-pred[b])*(actual[a]-actual[b])>0) for a,b in pairs3),
               fastest_regret_ms=float(actual[pred.argmin()]-actual.min())))
        stress[name]=cases
    with (OUT/'parent_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    put(OUT/'tables.json',tables);put(OUT/'transfer.json',stress);put(OUT/'paired_update.json',pairs)
    result=dict(id=OUT.name,state='done',source=head(),models=len(fits),W63=int(main.sum()),F03=int(transfer.sum()),
        coverage=coverage,checksums={s:sha(OUT/s) for s in ('tables.json','transfer.json','parent_seed.csv','paired_update.json')},
        scope='Risk is direct load not yet observed. Lead uses next issue only; original chosen action already fixed after zero. '
              '20/40ms are timing budgets, not controller deployment or intervention. F03 first is 12 no-wait branches, 4 parents. '
              'Errors are averaged over individual seeds. F03 transfer averages the four fold predictions within seed.',
        passed=False,**FLAGS)
    put(OUT/'summary.json',result);print(json.dumps(result))
if __name__=='__main__':main()
