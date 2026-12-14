"""Check release-state pairing *before* the second turn across independent GPU eval jobs."""
import csv,json,subprocess
from night_native import dst,cmd
src=r'''
import numpy as np,json,hashlib
from pathlib import Path as P
root=P('/root/autodl-tmp/MCP-RL-p04-eff2a6beb48d/work/p04')
read=lambda f:json.loads(f.read_bytes())
table={};out=[]
for d in sorted(root.glob('P04-dev-S6-*/receipt.json')):
    r=read(d);table.setdefault((r['arm'],r['seed']),{})[r['panel']]=(d.parent,r)
def load(pair):
    f,r=pair; folder='recordings' if r['physics_steps'] else 'original'
    fn=f/folder/'commands.npz'
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==r['files'][folder+'/commands.npz']
    with np.load(fn)as z:return {k:z[k]for k in ('request','omega','restart','stop','q0','v0','pose','vel','first','bias','down_N','cue')}
for (arm,seed),rows in table.items():
    if len(rows)!=3:continue
    x=load(rows['now'])
    for case in ('lag30','straight'):
        y=load(rows[case])
        assert all(np.array_equal(x[k],y[k])for k in ('request','restart','stop','q0','v0','bias','down_N','cue'))
        ids=np.flatnonzero(x['stop']>=0);cut=x['restart'][ids]
        assert len(ids)==320 and np.all((x['omega'][:,ids]==y['omega'][:,ids])|(np.arange(600)[:,None]>=cut))
        good=(x['first'][ids]>=cut)&(y['first'][ids]>=cut)
        j=ids[good];k=cut[good]-1
        pos=x['pose'][k,j];p=y['pose'][k,j]
        dp=1000*np.linalg.norm(pos[:,:2]-p[:,:2],axis=1)
        dv=np.linalg.norm(x['vel'][k,j,:2]-y['vel'][k,j,:2],axis=1)
        different=(pos!=p).any(axis=1)
        out.append(dict(seed=seed,arm=arm,alt=case,eligible=len(k),different=int(different.sum()),
            over1mm=int((dp>1.).sum()),over10mm=int((dp>10.).sum()),over50mm=int((dp>50.).sum()),
            dp_med_mm=float(np.median(dp)),dp_p95_mm=float(np.percentile(dp,95)),dp_max_mm=float(dp.max()),
            velocity_diff_med=float(np.median(dv)),velocity_diff_p95=float(np.percentile(dv,95)),
            world324_mm=float(dp[j==324][0]) if (j==324).any() else None))
print(json.dumps(out,allow_nan=False))
'''
if __name__=='__main__':
    rows=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=src.encode()))
    with (dst/'pre-turn.csv').open('w',encoding='utf8',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
    print('paired rows',len(rows))
