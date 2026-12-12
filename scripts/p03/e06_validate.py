"""Independent held-probability and donor audit. Stable subset is post hoc."""
import os,json,csv
from pathlib import Path
import numpy as np
from p03.e06_score import RUN,ARMS,KEYS,SEEDS,FOLDS,getdata,read,put,head,sha,FLAGS,B
OUT=Path('work/p03/P03-dev-E06-check')
S=B/'MCP-RL-p03-7a1f707c70fd/work/p03/P03-dev-E06-score'
def main():
    assert os.getenv('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    OUT.mkdir(parents=True,exist_ok=False)
    z,docs=getdata()
    names=np.array([d['parent'] for d in docs])[z['run']]
    spec=np.array([d['specimen'] for d in docs])[z['run']]
    parent_ids=np.unique(names)
    old=read(S/'metrics.json')
    assert sha(S/'metrics.json')==read(S/'summary.json')['hashes']['metrics.json']
    bank=[]
    for h in FOLDS:
        for a in ('support','near'):
            d=RUN/f'{a}_decoy-{h}-donors.npz'
            assert sha(d)==read(RUN/f'donor-audit-{h}.json')[a+'_decoy']['sha256']
            with np.load(d) as t:
                hit=t['hit'];donor=t['donor'];level=t['level']
            p=z['ptr'][:,KEYS.index(a)].ravel()
            assert np.array_equal(hit,np.flatnonzero(p>=0)) and np.all(p[donor]>=0)
            assert (spec[donor//4]!=h).all() and (z['run'][hit//4]!=z['run'][donor//4]).all()
            same_leg=(p[hit]%4==p[donor]%4)&(hit%4==donor%4)
            phase=z['phase'].ravel()
            age=np.digitize(z['maps'][:,KEYS.index(a),:,1].ravel(),[1.,2.,4.,8.,16.])
            exact=same_leg&(phase[hit]==phase[donor])&(age[hit]==age[donor])
            assert exact[level==0].all()
            bank.append(dict(hold=h,arm=a,hit=len(hit),full_match=int(exact.sum()),non_training=0,same_record=0))
    result={};rows=[]
    for a in ARMS:
        preds=[]
        for seed in SEEDS:
            p=np.full(z['y'].shape,np.nan,dtype=np.float64)
            for h in FOLDS:
                prefix=f'{a}-{seed}-{h}'
                ref=read(RUN/(prefix+'.json'))
                assert sha(RUN/ref['prob'])==ref['prob_sha256']
                p[spec==h]=np.load(RUN/ref['prob'])
            assert np.isfinite(p).all()
            preds.append(p)
        for j,label in enumerate(('load40','load160')):
            t=2*j+1
            y=z['y'][:,t]
            rev=z['revisit'][:,j]
            change=z['transition'][:,t]
            err=np.mean(np.stack([(p[:,t]-y)**2 for p in preds]),axis=0)
            for tag,m in [('all',np.ones_like(rev)),('revisit',rev),('transition',change),
                          ('revisit_switch',rev&change),('revisit_stable',rev&~change)]:
                vals={}
                for name in parent_ids:
                    mask=m&(names[:,None]==name)
                    assert mask.any()
                    vals[name]=float(err[mask].mean())
                    rows.append(dict(arm=a,target=label,subset=tag,parent=name,n=int(mask.sum()),brier=vals[name]))
                avg=float(np.mean(list(vals.values())))
                if tag!='revisit_stable':
                    r=old[label][tag][a]
                    assert r['n']==int(m.sum()) and abs(r['parent_mean']['brier']-avg)<1e-12
                result.setdefault(label,{}).setdefault(tag,{})[a]=dict(n=int(m.sum()),parent_brier=avg)
    with (OUT/'contrasts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summary=dict(id=OUT.name,source=head(),ok=True,passed=False,verified_estimates=18*4*2,
                 checks=bank,rows=len(rows),results=result,post_hoc='revisit_stable = revisit excluding transition',
                 input=sha(S/'metrics.json'),predictions=162,**FLAGS)
    put(OUT/'summary.json',summary)
    print('verified',len(rows),'parent subsets')
if __name__=='__main__':main()
