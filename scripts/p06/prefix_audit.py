"""Post hoc equal-distance check. Crossings on the 2 ms position grid, no controller re-execution."""
from night_native import dst,cmd
import csv,subprocess,json
cases=[d for d in csv.DictReader((dst/'native.csv').open(encoding='utf8')) if d['phase'] in ('I','A') and d['success']=='1'and d['arm']in ('base','early','early_fixed','blind','fixed','continuous','combined','transition')]
prog=r'''
from pathlib import Path as P
import hashlib,numpy as np,json
out=[]
for meta in meta_list:
    f=P('/root/autodl-tmp')/meta['source']
    assert hashlib.sha256((f/'result.json').read_bytes()).hexdigest()==meta['sha256']
    r=json.loads((f/'result.json').read_bytes())
    assert hashlib.sha256((f/'signals.npz').read_bytes()).hexdigest()==r['clock_sha256']
    with np.load(f/'signals.npz')as z:y=z['raw_fz'].astype(float);trace=z['trace']
    with np.load(f/'trajectory.npz')as z:pose=z['control']
    assert np.allclose(pose[:,1:4],trace[:,3:6],rtol=1e-6,atol=1e-6)
    a,b=r['window'];cut=b-a;sign=-1 if meta['route']=='reverse' else 1
    dist=sign*(trace[cut:,3]-trace[cut,3])
    u=np.concatenate([np.load(p)['signal'].astype('d')for p in sorted(f.glob('actuation-*.npz'))])
    assert len(u)==len(y)==10*len(trace) and np.array_equal(u[:,27:37:3].astype('f'),y.astype('f'))
    total=np.abs(u[:,1:13]*u[:,13:25]).sum(1)*.0002
    assert abs(total.sum()-r['work_J'])<.0005
    slip=((y>1.)*np.linalg.norm(u[:,37:].reshape(-1,4,3)[:,:,:2],axis=2)).sum(1)*.2
    force=y[cut*10:];work=total[cut*10:];loaded=slip[cut*10:]
    integ=np.cumsum(np.vstack((np.zeros((1,4)),force)),axis=0)
    for target in (.6,.7,.8,'full'):
        v={k:meta[k]for k in ('phase','parent','card','arm')}
        ix=np.flatnonzero(dist>=target) if target!='full' else [len(dist)]
        v.update(target=target,hit=int(len(ix)>0))
        if len(ix):
            j=int(ix[0]);h=j*10
            v.update(ms=j*2,dist_m=float(dist[j] if j<len(dist) else r['directed_progress_m']),
                post_J=float(work[:h].sum()),path_above1N_mm=float(loaded[:h].sum()),
                post_peak_N=float(force[:h].max()),post20_Ns=float((integ[100:h+1]-integ[:h+1-100]).max()*.0002),
                z_min_m=float(trace[cut:cut+j,5].min()),z_end_m=float(trace[min(cut+j,len(trace)-1),5]),
                xy_speed_m_s=float(np.linalg.norm(trace[min(cut+j,len(trace)-1),6:8])),
                tail_J=float(work[h-2500:h].sum()),tail_path_above1N_mm=float(loaded[h-2500:h].sum()))
        out.append(v)
print(json.dumps(out,allow_nan=False))
'''
if __name__=='__main__':
    rows=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=('meta_list='+repr(cases)+'\n'+prog).encode()))
    with (dst/'prefix.csv').open('w',encoding='utf8',newline='')as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for d in rows for k in d)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    print(len(rows),'distance and horizon entries')
