from pathlib import Path
from .common import *
from . import z
import numpy as np, hashlib, collections, os
ZROOT=BASE/'MCP-RL-p04-e1e86e2fb6b4/work/p04'
def verify():
    count=ticks=0;prefix=0;shifts=[];ages=[];numerical=[];actives=[];worse=[];better=[]
    data=[]
    for i in z.PARENTS:
        root=ZROOT/z.job(i)
        d=read(root/'data.json')
        check(sha(root/'data.json')==read(root/'result.json')['digest'],'row verification')
        check(len(d['arms'])==64,'matrix')
        data.append(d)
        for h in range(4):
            rows={v['name']:v for v in d['arms'] if v['field']==h}
            check(len(rows)==16,'missing method')
            commands={}
            for name,v in rows.items():
                p=root/(v['key']+'.npz')
                check(v['aligned'] and sha(p)==v['trajectory_sha256'],'truthful trajectory')
                with np.load(p)as s:
                    u=s['command']
                    assert hashlib.sha256(u.tobytes()).hexdigest()==v['ctrl_hash'] and len(u)==v['ticks']
                    commands[name]=u;count+=1;ticks+=len(u)
                    check(abs(s['checks'][:,5].sum(dtype=float)-v['slip_m'])<1e-5,'trace slip')
                    check(abs(s['checks'][:,6].sum(dtype=float)-v['work_J'])<.005,'work')
                    if name=='closed':check(v['post']==0 and v['consumed']<0,'late rewrite')
                    if v['score_parity'] is not None:numerical.append(v['score_parity'])
            a,b=rows['return'],rows['screen']
            check(a['decision']==b['decision'] and a['proposal']==b['proposal'] and a['pre']==b['pre'],'common proposal')
            k=a['decision'];u,v=commands['return'],commands['screen']
            n=min(len(u),len(v))
            check(k>=0 and np.array_equal(u[:k],v[:k]),'feedback prefix')
            prefix+=1
            diff=np.flatnonzero(np.any(u[:n]!=v[:n],1))
            if len(diff):
                shifts.append(int(diff[0]-k))
                actives.append([i,h,int(diff[0]-k),a['post'],b['post'],a['qualified'],b['qualified']])
            ages.append([a['commit_tick_us'],a['review_us']])
            if a['qualified'] != rows['M']['qualified']:
                (better if a['qualified'] else worse).append([i,h])
    joint=z.compare(data)
    clock=np.array(ages)
    result=dict(trajectories=count,ticks=ticks,prefix_equal=prefix,shifts_ticks=shifts,
             rewrites=actives,score_absolute_max=max(numerical),controller_us_quantiles=np.quantile(clock,[.5,.95,.99,1],axis=0).tolist(),
             clock_columns=['control_tick_us','before_send_review_us'],net_gains_vs_M=better,new_losses_vs_M=worse,
             qualified={k:v['qualified']for k,v in joint['methods'].items()})
    check(count==1536 and prefix==96,'complete')
    p=ROOT/'results/terrain_memory/p14/round-20261226/z';p.mkdir(exist_ok=True,parents=True)
    (p/'actuation_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='rewrites'})
if __name__=='__main__':verify()
