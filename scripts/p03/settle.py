"""Pair endpoints, preserving missing candidates and failed branches."""
import os,sys,subprocess,time,json
from pathlib import Path
import numpy as np
from p03.evidence import root,POOL,PPO,sha
from p02x.resident import put,read,head,FLAGS

def ppo():
    runs={}; arms={}
    for name in PPO:
        p=root(2)/'work/p03/P03-dev-E02'/name
        if not (p/'assessment.json').exists():continue
        r=read(p/'assessment.json')
        rec=read(p/'receipt.json')
        assert r['source']==rec['source'] and r['source'].startswith('c48eac517843')
        assert r['artifact_sha256']==sha(p/'evaluation/evaluation.npz')
        assert r['checkpoint']==rec['checkpoint']['sha256']==sha(p/rec['checkpoint']['name'])
        assert r['requested']==384 and rec['update']==512 and rec['optimizer_end']==16384
        runs[name]=dict(completed=r['completed'],summary=r['summary'],checkpoint=r['checkpoint'],
                        train_falls=rec['total_falls'],train_limit=rec['total_joint_limit_events'])
        arms[name]=np.load(p/'evaluation/evaluation.npz')
    pairs={}
    for seed in ['7311','7312']:
        if not all(a+'-'+seed in arms for a in ['straight','speed']):continue
        x,y=[arms[a+'-'+seed] for a in ['straight','speed']]
        for key in ('request','q0','groups','phases'):
            assert np.array_equal(x[key],y[key])
        rows={}
        for i,group in enumerate(x['groups']):
            idx=np.arange(i*64,i*64+64)
            both=idx[(x['first'][idx]==600)&(y['first'][idx]==600)]
            row=dict(n=64,both=len(both),straight_finished=int((x['first'][idx]==600).sum()),
                     speed_finished=int((y['first'][idx]==600).sum()))
            if len(both):
                dx,dy=[abs(z['pose'][-1,both,1]-z['q0'][both,1]) for z in (x,y)]
                ex,ey=[abs(z['vel'][:,both,0]-z['request'][:,both]).mean(0) for z in (x,y)]
                row.update(delta_abs_dy_m_mean=float((dx-dy).mean()),
                    delta_speed_mae_m_s_mean=float((ex-ey).mean()),
                    lower_drift=int((dx<dy).sum()),both_better=int(((dx<dy)&(ex<ey)).sum()))
            rows[str(group)]=row
        pairs[seed]=rows
    return dict(runs=runs,pairs=pairs,complete=len(pairs)==2,
                scope='Straight minus speed. Paired differences only on common full histories. Training seed is the repeat.')
def gait():
    rows=[];info={}
    for i in range(4):
        path=root(4)/'work/p03/F03'/f'parent-{i}'
        if not (path/'result.json').exists():continue
        d=read(path/'result.json')
        info[str(i)]=dict(status=d['status'],total=len(d['branches']),
            valid=sum(b.get('valid',False) for b in d['branches'].values()),
            technical=sum(bool(b.get('technical_error')) for b in d['branches'].values()))
        for rule,row in d.get('comparisons',{}).items():
            if row['eligible']:
                for label,b in d['branches'].items():
                    if '-'+rule+'-' in label:
                        assert sha(path/label/'clock.npz')==b['clock_sha256']
            rows.append(dict(parent=i,continuation=rule,**row))
    methods={}
    valid=[r for r in rows if r['eligible']]
    for key in sorted(set().union(*(r['methods'] for r in valid))):
        scored=[r for r in valid if 'regret' in r['methods'][key]]
        gap=[r['methods'][key]['regret']-r['stable_fixed_regret'] for r in scored]
        methods[key]=dict(n=len(scored),missing=len(valid)-len(scored),
            mean_delta_vs_quick=float(np.mean(gap)) if gap else None,lower=sum(v<-.001 for v in gap),
            higher=sum(v>.001 for v in gap))
    return dict(parents=info,expected=12,comparable=len(valid),methods=methods,rows=rows,
          scope='Four parent states in two specimen groups. All prefix budget comparisons are offline.',complete=len(valid)==12)
def main():
    kind=sys.argv[1];assert kind in ('ppo','gait')
    jobs=['E02-'+s for s in PPO] if kind=='ppo' else ['F03-'+str(i) for i in range(4)]
    key='P03-dev-settle-'+kind
    if len(sys.argv)==2:
        while True:
            wait=[]
            for j in jobs:
                p=POOL/('P03-dev-'+j+'.json')
                if not p.exists() or read(p)['state']!='ended':wait.append(j)
            if not wait:break
            sessions=subprocess.run(['tmux','-L','p03dev','ls','-F','#{session_name}'],text=True,capture_output=True)
            if not set(sessions.stdout.splitlines())&({'E02'} if kind=='ppo' else set(wait)):break
            time.sleep(45)
        os.execvp('bash',['bash','scripts/p03/launch.sh',key,'1','2','0','1','p03.settle',kind,'analyze'])
    assert os.environ.get('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    out=Path('work/p03')/key;out.mkdir(exist_ok=False)
    d=(ppo if kind=='ppo' else gait)()
    put(out/'summary.json',dict(d,source=head(),passed=False,**FLAGS))
if __name__=='__main__':main()
