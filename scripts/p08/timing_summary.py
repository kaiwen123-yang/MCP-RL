"""Paired, offline value comparisons. All real outcome labels are from native branches.
The ternary ridge gate is fitted only on other 16-parent blocks. It has no authority."""
from pathlib import Path
import hashlib,sys,json
from collections import Counter
import numpy as np
CARDS=['short_brake','hidden_hold']
OPTIONS=['instant','early','fresh']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def report(w):
    q=read(w/'P08-timing/status.json')
    out={};bad={};absent={};n=physical=passed=0;times=Counter()
    for k,r in q['tasks'].items():
        if r['stage']!='done':continue
        i=int(k.split('-')[-1]);d=w/k
        if sha(d/'result.json')!=r['result']:raise ValueError(k)
        a=read(d/'result.json')
        if a['source']!=q['source'] or a['id']!=k or a['blocked']:raise ValueError(k)
        n+=1;physical+=a['physical'];passed+=a['successes']
        if a['status']!='complete':
            absent[i]=a['reason'];continue
        if sha(d/'panel.json')!=a['panel']:raise ValueError(k+' panel drift')
        panel=read(d/'panel.json')
        rows=[]
        for card in CARDS:
            tab=panel['arms'][card];h=tab['instant']['h']
            score={name:v['score'] for name,v in tab.items()}
            if 'x' not in h or any('tick' not in tab[u]['h'] for u in tab if u!='fixed'):
                bad[i]=card+' unavailable choice';break
            for u in ('fresh','early'):
                e=tab[u]['h'];times[str(e['request_ms'])+'->'+str(e['actual_ms'])]+=1
            # No card, specimen, world number, eventual observation or other outcome features.
            rows.append(dict(card=card,x=h['x'][1:],score=score,success={u:r['success'] for u,r in tab.items()},
                 learned_wait=h['greedy_wait'],fresh_minus_old=score['fresh']-score['oldz'],
                 bit_fresh_minus_old=score['flag']-score['both'],
                 wait_background=score['oldz']-score['instant'],
                 total_wait=score['fresh']-score['instant']))
        if len(rows)==2:out[i]=rows
    def effect(x):
        x=np.asarray(x)
        if not len(x):return None
        r=dict(parents=len(x),mean=float(x.mean()),positive=int((x>0).sum()),negative=int((x<0).sum()))
        if len(x)>=8:
            rng=np.random.default_rng(8151215)
            r['cluster95_descriptive']=np.quantile(rng.choice(x,(5000,len(x))).mean(1),[.025,.975]).tolist()
        return r
    comparison={}
    for field in ('fresh_minus_old','bit_fresh_minus_old','wait_background','total_wait'):
        comparison[field]={'equal_parent':effect([sum(v[field] for v in pair)/2 for pair in out.values()]),
            **{c:effect([p[j][field] for p in out.values()])for j,c in enumerate(CARDS)}}
    folds=[];advantages=[];matched=[];oracle=[]
    # No label-adaptive stopping: issue cross-fit estimates only once all slots have exited.
    if n==48:
        for fold in range(3):
            train=[v for i,p in out.items() if (i-900)//16!=fold for v in p]
            test=[v for i,p in out.items() if (i-900)//16==fold for v in p]
            if len(train)<16 or not test:continue
            def xy(data):
                return np.array([v['x']for v in data]),np.array([[v['score'][u]for u in OPTIONS]for v in data])
            x,y=xy(train);z,o=xy(test)
            sd=x.std(0).clip(.01);mu=x.mean(0)
            x=(x-mu)/sd;z=(z-mu)/sd
            target=y-y[:,0:1];avg=target.mean(0)
            beta=np.linalg.solve(x.T@x+8.*np.eye(x.shape[1]),x.T@(target-avg))
            choice=(avg+z@beta).argmax(1);fixed=int(y.mean(0).argmax())
            reward=o[np.arange(len(o)),choice];prob=np.bincount(choice,minlength=3)/len(choice)
            def parent(v):return v.reshape(-1,2).mean(1).tolist()
            advantages.extend(parent(reward-o[:,fixed]));matched.extend(parent(reward-o@prob))
            oracle.extend(parent(o.max(1)-o[:,fixed]))
            folds.append(dict(fold=fold,train=len(train)//2,test=len(test)//2,constant=OPTIONS[fixed],
                choices=np.bincount(choice,minlength=3).tolist(),
                selected_success=sum(int(v['success'][OPTIONS[c]])for c,v in zip(choice,test)),
                fixed_success=sum(int(v['success'][OPTIONS[fixed]])for v in test)))
    return dict(registered=48,registered_positions=672,settled=n,physical=physical,passed_physical=passed,
        no_entry=absent,other_unpaired=bad,complete_pairs=len(out),wait_ms=dict(times),
        paired_effects=comparison,folds=folds,shadow_minus_train_best=effect(advantages),
        shadow_minus_equal_wait_distribution=effect(matched),oracle_minus_train_best=effect(oracle),
        raw=out,issues=q['issues'],status_at=q['at'],scope='Development only. Physical totals include fixed 6201. Paired analyses require both cards. Cross-fit choices are offline. Bootstrap treats fitted rules as fixed, not a deployment CI.')
if __name__=='__main__':print(json.dumps(report(Path(sys.argv[1])),allow_nan=False))
