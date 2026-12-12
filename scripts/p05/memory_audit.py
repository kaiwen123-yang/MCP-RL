"""Independent descriptive action audit. Load files only, never refit or choose a predictor on an evaluation split."""
from p05.common import *
import numpy as np
def evaluate(t,p):
    n=len(t);g=np.arange(n)
    allowed=t[:,:,0]<=110.
    possible=allowed.any(1)
    err=np.where(allowed,t[:,:,1],np.inf)
    optimum=err.min(1);best=err.argmin(1)
    if isinstance(p,int):
        act=np.full(n,p);take=np.ones(n,bool)
    else:
        cand=p[:,:,0]<=110.
        take=cand.any(1);act=np.where(cand,p[:,:,1],np.inf).argmin(1)
    ok=allowed[g,act]&take;over=take&~ok;gap=t[g,act,1]-optimum
    hit=ok&(gap<=1.)
    counts=dict(n=n,has_option=int(possible.sum()),any_selection=int(take.sum()),
        unnecessary_rejection=int((possible&~take).sum()),correct_rejection=int((~possible&~take).sum()),
        avoidable_excess=int((possible&over).sum()),unavoidable_if_chosen=int((~possible&take).sum()),
        above=int(over.sum()),chosen_feasible=int(ok.sum()),within_1N=int(hit.sum()),
        matched=int((ok&(best==act)).sum()),max_over_N=float(np.maximum(0,t[g,act,0]-110)[take].max()),
        mean_feasible_regret_N=float(gap[ok].mean())if ok.any()else None)
    return counts,dict(gap=gap,chosen=take,ok=ok,above=over,hit=hit)
def audit():
    data,r=complete(PREFIX+'soil-data')
    allrows=[];pairs=[];equiv={}
    for part in ('inrange','transfer','extreme'):
        obs=[]
        for f in sorted(data.glob(part+'-*.npz')):
            check(sha(f)==r['files'][f.name],'truth')
            with np.load(f,allow_pickle=False)as z:
                check(z['valid'].all(),'invalid truth')
                obs.append(z['y'])
        t=np.concatenate(obs)
        check(t.shape==(131072,5,3),'held-out denominator')
        for i,depth in enumerate(r['actions_mm']):
            a,_=evaluate(t,i);allrows.append(dict(part=part,arm='fixed-'+str(depth),seed=0,**a))
        for seed in (8411,8412,8413):
            samples={}
            for arm in ('geo','age','stats','trace'):
                path,b=complete(PREFIX+f'mem-{arm}-{seed}');file=path/'forecasts.npz'
                check(b['roundtrip'] and b['config']['dataset']==sha(data/'receipt.json')and sha(file)==b['files']['forecasts.npz'],'source')
                same=[b['config']['init'],b['sample_grid_check']]
                check(equiv.setdefault(seed,same)==same,'pairing')
                with np.load(file,allow_pickle=False)as pred:a,s=evaluate(t,pred[part])
                check(a['above']==b['scores'][part]['selected_above_limit']and a['within_1N']==b['scores'][part]['within_1N'],'scoring drift')
                a.update(peak_mae_N=b['scores'][part]['peak_mae_N'])
                allrows.append(dict(part=part,arm=arm,seed=seed,**a));samples[arm]=s
            for a,b in [('trace','stats'),('trace','geo'),('stats','age'),('age','geo')]:
                u,v=samples[a],samples[b];both=u['chosen']&v['chosen'];feas=u['ok']&v['ok']
                pairs.append(dict(part=part,seed=seed,left=a,right=b,both_choose=int(both.sum()),
                    left_only_above=int((both&u['above']&~v['above']).sum()),
                    right_only_above=int((both&v['above']&~u['above']).sum()),both_feasible=int(feas.sum()),
                    left_only_near=int((feas&u['hit']&~v['hit']).sum()),right_only_near=int((feas&v['hit']&~u['hit']).sum()),
                    mean_delta_gap_N=float(np.mean(u['gap'][feas]-v['gap'][feas]))))
    return dict(no_new_training=True,threshold_N=110,seed_pairing=equiv,rows=allrows,paired=pairs)
if __name__=='__main__':print(json.dumps(audit(),allow_nan=False))
