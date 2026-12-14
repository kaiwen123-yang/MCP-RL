"""Reconcile closed S6 and J6 records. No rollout, policy call or D57 write."""
import subprocess,sys,csv,json
from pathlib import Path
dst=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06/night'
cmd="export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''; nice -n 15 /root/autodl-tmp/MCP-RL-p04-eff2a6beb48d/work/envs/d57/bin/python -B -"
remote=r'''
import numpy as np,json,hashlib
from pathlib import Path as P
B=P('/root/autodl-tmp')
J=B/'MCP-RL-w61-joint/work/w61/pool/jobs'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def job(key):
    x=read(J/('P04-dev-'+key+'.json'))
    assert x['state']=='ended' and x['exit_code']==0
    return P(x['runtime'])/'work/p04'/x['job']
def record(f,phase,i,k,origin,d):
    s=f/'result.json'
    r=read(s)
    assert r['success']==origin['success'],(s,r['success'],origin['success'])
    card,arm=k.split('-',1)
    w=r['window']
    ref=(w[1]-w[0])*10
    h=r.get('clock_audit') or {}
    t=h.get('fourth') or {}
    z=r.get('prewrite_refusal') or {}
    entry=d['spec']['domain']
    out=dict(phase=phase,parent=i,card=card,arm=arm,success=int(r['success']),full=int(r['completed']),
        failure=r.get('failure_class') or r.get('stop') or (None if r['success'] else 'other'),
        medium=entry['medium'],route=entry['route'],mu=entry.get('hard_mu'),load=entry.get('load_kg'),
        t_end_ms=round((r['steps']-ref)*.2,2),peak_N=r.get('peak_force_N'),slip_mm=r.get('slip_m',0)*1000,
        J=r.get('work_J'),progress_m=r.get('directed_progress_m'),fourth_ms=t.get('confirmed_ms'),margin=z.get('min_rad'),
        still=r.get('still200'),source=str(f.relative_to(B)),sha256=sha(s))
    if r['success'] and phase in ('A','I','M','G'):
        src=f/'signals.npz'
        assert sha(src)==r['clock_sha256']
        with np.load(src) as x:y=x['raw_fz'].astype('d')
        assert len(y)==r['steps'] and abs(float(y.max())-r['peak_force_N'])<1.e-3
        post=y[ref:];integ=np.cumsum(np.vstack((np.zeros((1,4)),post)),axis=0)
        out.update(post_peak_N=float(post.max()),post_peak_ms=round(((int(post.argmax())//4)+1)*.2,2),
            peak_ms=round(((int(y.argmax())//4)+1-ref)*.2,2),
            peak4_Ns=float((integ[20:]-integ[:-20]).max())*.0002,
            peak20_Ns=float((integ[100:]-integ[:-100]).max())*.0002,total_Ns=float(integ[-1].sum())*.0002)
        if phase in ('I','A'):
            a=np.concatenate([np.load(p)['signal'].astype('d') for p in sorted(f.glob('actuation-*.npz'))])
            assert len(a)==len(y) and np.array_equal(a[:,27:37:3].astype('f'),y.astype('f'))
            work=np.abs(a[:,1:13]*a[:,13:25]).sum(1)*.0002
            assert abs(work.sum()-r['work_J'])<.0005
            out.update(post_J=float(work[ref:].sum()),post_J_m=float(work[ref:].sum()/r['directed_progress_m']))
            ap=f/'adaptive.npz'
            if ap.exists():
                assert sha(ap)==r['adaptive']['evidence']
                with np.load(ap) as z:
                    out.update(cap_edits=len(z['caps']),decel_edits=int((z['decel'][:,11:14]!=0).any(1).sum()))
    return out
rows=[];miss=[];cases={};cards=['short_brake','hidden_hold']
for phase,parents in [('M',[5,49,*range(72,80)]),('I',[5,49,*range(80,92)]),('A',[5,49,*range(92,104)]),('G',range(12))]:
    for i in parents:
        suffix='%02d'%i
        task=dict(M=('J6-panel-'if i==5 else 'J6-rest-'),I=('J6I-'if i==80 else 'J6I-r1-'),A='J6A-',G='S6-ground-')[phase]+suffix
        f=job(task);d=read(f/'result.json')
        if not d['rows']:
            miss.append(dict(phase=phase,parent=i,unissued=d.get('unissued',d.get('planned')),reason=d.get('reason'),detail=str(d.get('error'))[-140:]))
            continue
        trial={k:(f/k,r)for k,r in d['rows'].items()}
        if phase=='M':
            for k,r in d['reused'].items():
                assert sha(P(r['path'])/'result.json')==r['sha']
                trial[k]=(P(r['path']),r)
            assert len(trial)==16
        if i in (5,49) and phase in ('I','A'):
            for card in cards:
                for method,ref,label in [('base','M','later')]+([('fixed','I','combined'),('early_fixed','I','blind')] if phase=='A' else []):
                    trial[card+'-'+method]=cases[(ref,i,card+'-'+label)]
            if phase=='A':
                e=job('J6A-early-'+suffix)
                for k,r in read(e/'result.json')['rows'].items():trial[k]=(e/k,r)
        for k,(g,v) in trial.items():
            cases[(phase,i,k)]=(g,v)
            rows.append(record(g,phase,i,k,v,d))
print(json.dumps([rows,miss],allow_nan=False))
'''
if __name__=='__main__':
    rows,miss=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=remote.encode()))
    dst.mkdir(exist_ok=True)
    for filename,data in [('native.csv',rows),('entry.csv',miss)]:
        with (dst/filename).open('w',encoding='utf8',newline='')as f:
            wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in data for k in x)),lineterminator='\n')
            wr.writeheader();wr.writerows(data)
        print(filename,len(data))
