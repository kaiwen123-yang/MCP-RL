"""Offline signed-group audit for the hard-floor benchmark. Never runs a controller."""
from .common import *
from . import m
from collections import Counter
from statistics import median
from pathlib import Path
import csv,numpy as np
SOURCE='a4438584ae014759186ec6be82864d41b65ba431'
HOME=BASE/('MCP-RL-p04-'+SOURCE[:12])/'work/p04'
RESULT=ROOT/'results/terrain_memory/p14/062-velocity'
def audit():
    rows,_=m.load();ledger=read(HOME/m.LABEL/'status.json')
    assert ledger['source']==SOURCE and read(HOME/m.LABEL/'boundary.json')['controller']==read(m.PLAN)['binary']
    data=[];obs=[];origins=set()
    for key,r in rows.items():
        if key==m.END:continue
        p=HOME/key;z=read(p/'result.json');arm=read(p/'control.json')['arms']
        assert z['source']==SOURCE and ledger['tasks'][key]['result']==sha(p/'result.json')
        assert z['digest']==sha(p/'control.json') and len(arm)==r['positions']
        if r['args'][0]=='fresh':
            assert read(p/'entry-check.json')['qualified']
            state=np.load(p/'integration.npz')['q0']
            origins.add(state.tobytes())
        for x in arm:
            data.append(x)
            if x['stage']=='inner':continue
            f=p/('run-'+x['key'])/'rollout.npz'
            assert sha(f)==x['digest']
            if x['stage']=='ablate':continue
            with np.load(f) as file:
                a,u,ref,e,b=[file[k] for k in ('state','command','ref','events','checks')]
                n=x['ticks']
                assert n==x['n']==len(ref)==len(a) and np.all(b[:,15]==10) and x['warnings']==0
                assert np.array_equal(file['initial'][1:38],a[0])
                if x['stage']!='replay':assert np.array_equal(file['initial'],state)
                assert np.isfinite(a).all() and np.isfinite(u).all()
                box=np.array([[-1.0472,1.0472],[-1.5708,3.4907],[-2.7227,-.83776]]*4)
                box[[7,10]]=[-.5236,4.5379]
                for mat in (a[:,7:19],u):assert np.all(mat>=box[:,0])and np.all(mat<=box[:,1])
                torque=60*(u-a[:,7:19])-5*a[:,25:37]
                assert np.max(abs(torque-file['applied']))<1e-8
                assert np.all(abs(torque)<np.tile([23.7,23.7,45.43],4)+1e-7)
                assert b[:,7].max()<=1.0000001 and b[:,8:10].min()>=0
                direction=np.column_stack((np.cos(ref[:,1]),np.sin(ref[:,1])))
                v=np.diff(a[:,:2],axis=0)
                size=(n-1)//50*50
                pred=v[:size].reshape(-1,50,2).sum(1)*10
                tar=(direction*ref[:,0,None])[:size].reshape(-1,50,2).mean(1)
                rmse=np.sqrt(np.mean(np.sum((pred[32:]-tar[32:])**2,axis=1)))
                assert abs(rmse-x['rmse'])<1e-10
                lift=np.flatnonzero(e[:,1])
                assert len(lift)>0 and np.all(b[lift,14]==3)
                for ix in lift:
                    swing=e[ix,3:7].astype(bool)
                    assert swing.sum()==2 and ix>=2
                    weight=15.206408*9.81
                    assert np.all(b[ix-2:ix+1,10:14][:,~swing]>=.1*weight-1e-8)
                    assert b[ix,10:14][~swing].sum()>=.65*weight-1e-8
                fz=file['forces'][:,2::3]
                air=e[lift,3:7].astype(bool)
                assert np.all((fz[lift-1]*~air).sum(1)>=.8*weight-1e-8)
                assert np.all((fz[lift-1]*air).sum(1)<=.2*weight+1.e-8)
                target_stable=np.abs(ref[:,0]-x['speed'])<1e-5
                forward=np.sum(a[:,19:21]*direction,axis=1)
                obs.append(dict(parent=x['parent'],stage=x['stage'],speed=x['speed'],task=x['task'],
                    mean_at_command=float(forward[target_stable].mean()),whole_ticks=n,
                    gap_over2ms=int((b[:,4]>2000).sum()),worst_us=float(b[:,4].max()),
                    no_contact_ticks=int((e[:,7:11].sum(1)==0).sum()),max_support_interval=float(np.max(np.diff(lift))*.002),
                    acts=int(len(lift)),saturated=int(np.sum(e[:,0]>0)),all_limits_verified=True))
    assert len(origins)==8 and len(data)==256 and len(obs)==208
    def table(file,lines):
        keys=sorted(set.union(*(set(r) for r in lines)))
        with (RESULT/file).open('w')as f:
            wr=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
            wr.writeheader();wr.writerows(lines)
    table('M-256.csv',data);table('M-208-audit.csv',obs)
    d=dict(at=now(),source=SOURCE,distinct_new_origins=len(origins),groups=m.summarize(data),
           verified=len(obs),ticks=sum(r['whole_ticks']for r in obs),lifts=sum(r['acts']for r in obs),
           over2ms=sum(r['gap_over2ms']for r in obs),max_us=max(r['worst_us']for r in obs),
           hashes={f.name:sha(f)for f in RESULT.glob('M-*.csv')})
    (RESULT/'M-audit.json').write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print({k:v for k,v in d.items()if k not in ('groups','hashes')})
    for stage in ('fresh','long'):
        for speed in (.9,1.2):
            t=[v for v in obs if v['stage']==stage and v['speed']==speed]
            print(stage,speed,'mean plateau',median(v['mean_at_command']for v in t),'max support interval',max(v['max_support_interval']for v in t),'zero-contact ticks',sum(v['no_contact_ticks']for v in t))
if __name__=='__main__':audit()
