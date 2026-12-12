"""Read-only block-by-block dose, response and cost accounting for fixed T512 policy."""
from p03.next_pool import *
from p03.e11_run import ARMS,key
from p03 import e11_work,e11_signal
import numpy as np
DEVICE=BASE/'MCP-RL-p03-e1743a5548f0'
PRIOR=job('E09-bandwidth-7321-512')
CONDITIONS=('prior',*ARMS)
def label(arm):return job('E11score-'+arm)
def path(arm):return OUT/label(arm)
def input_key(arm):return PRIOR if arm=='prior' else key(arm)
def score(arm):
    check(os.getenv('W61_SLOTS') and arm in CONDITIONS,'lease')
    k=input_key(arm)
    t=lease(k)
    check(t['state']=='ended' and t['exit_code']==0,'source not closed')
    src=Path(t['runtime'])/'work/p03'/k
    raw=read(src/'summary.json')
    files=raw['files'] if arm=='prior' else {'native500.npz':raw['native_sha'],'commands.npz':raw['metrics']['artifact_sha256']}
    check(all(sha(src/j)==v for j,v in files.items()),'source artifact')
    dest=path(arm);dest.mkdir(exist_ok=False)
    signal=e11_signal.analyze(src,save_cases=True,output=dest)
    save(dest/'signal.json',signal)
    work=e11_work.analyze(src,output=dest)
    save(dest/'work.json',work)
    row=dict(id=dest.name,method=arm,source=k,hash=sha(src/'summary.json'),
             checkpoint=raw['checkpoint'],new_steps=0,updates=0,passed=False,
             signal=signal,work=work['all'],torque=work['torque_source'],issues=signal['alignment'],
             derived={j:sha(dest/j) for j in ('signal.json','work.json','work500.npz','e11_signal_cases.npz')})
    save(dest/'summary.json',row)
    print(arm,signal['performance']['counts'],signal['late']['peaks_at25'],signal['late']['two_after'])
def matched(a,b):
    d={}
    with np.load(path(a)/'e11_signal_cases.npz') as x,np.load(path(b)/'e11_signal_cases.npz') as y:
        for field in ('world','stop','restart'):check(np.array_equal(x[field],y[field]),'different cases')
        for field in ('full','before','settled','speed','progress','joint','dense_joint'):
            left=x[field];right=y[field]
            d[field]=dict(both=int((left&right).sum()),left_only=int((left&~right).sum()),right_only=int((right&~left).sum()),
                          neither=int((~left&~right).sum()))
        for field in ('pre_m','post_m','late_m','late__ctrl_frac25','late__ctrl_step','late__q_frac25'):
            if field not in x:continue
            val=y[field]-x[field]
            good=x['full']&y['full']&np.isfinite(val)
            d[field]=dict(matched=int(good.sum()),right_minus_left=float(np.median(val[good])) if good.any() else None)
    with np.load(path(a)/'work500.npz') as x,np.load(path(b)/'work500.npz') as y:
        for field in ('work_J','work_J_per_m','slip_mm','slip_m_per_m','progress_m'):
            u,v=x[field][:,2],y[field][:,2]
            if u.ndim==2:u,v=u[:,1],v[:,1]
            good=np.isfinite(u)&np.isfinite(v)&x['valid']&y['valid']
            d[field]=dict(matched=int(good.sum()),right_minus_left=float(np.median(v[good]-u[good])) if good.any() else None)
    return d
def finish():
    check(os.getenv('W61_SLOTS'),'W61')
    out=OUT/job('E11-compare');out.mkdir(exist_ok=False)
    allrows={};missing={}
    for arm in CONDITIONS:
        r=lease(label(arm))
        if r.get('state')!='ended' or r.get('exit_code')!=0:
            missing[arm]=r.get('state','unissued');continue
        d=read(path(arm)/'summary.json')
        check(all(sha(path(arm)/f)==s for f,s in d['derived'].items()),'derivative drift')
        p=d['signal']
        allrows[arm]=dict(checkpoint=d['checkpoint'],source=sha(path(arm)/'summary.json'),scope='independent instrumented reference' if arm=='prior' else 'intervention',
            counts=p['performance'],peaks=p['late']['peaks_at25'],ctrl25=p['late']['ctrl']['frac25'],
            two_loads=p['late']['two_raw'],after_unload=p['late']['two_after'],torque=d['torque'],cost=d['work']['windows']['restart_plus_0p2_to_1p2'])
    check(len(set(d['checkpoint'] for d in allrows.values()))<=1,'reward or actor drift')
    rows={}
    for a,b in [('identity',b) for b in ARMS[1:]]+[('delay10','mean2'),('delay20','mean3')]:
        if a in allrows and b in allrows:rows[a+'__'+b]=matched(a,b)
    save(out/'summary.json',dict(planned=6,reference=1,rows=allrows,missing=missing,matched=rows,passed=False,
        definition='Right minus left, divided by the same scheduled 320 stop cases. Continuous comparisons require common completed cases, cost uses [0.2,1.2)s and 10% BW per foot. Ratios require half the requested travel. 500Hz work and sphere-point slip are sampled proxies. One actor, no formal qualification.',**FLAGS))
def ready(k,z,rows):
    arm=z['args'][0]
    if arm=='finish':
        if all(r['state'] in END for j,r in rows.items() if j!=k):return 'ready','accounted'
        return 'pending',None
    t=lease(input_key(arm))
    if t.get('state')=='ended':
        if t.get('exit_code')!=0:return 'blocked','interrupted source'
        if any(read(p)['state']=='waiting' and read(p).get('demand',{}).get('gpu_mib',0)>0 for p in POOL.glob('P03-dev-*.json')):return 'pending',None
        return 'ready',dict(source=input_key(arm))
    if arm!='prior' and read(DEVICE/'work/p03/E11queue/status.json')['rows'][key(arm)]['state'] in END:return 'blocked','source not available'
    return 'pending',None
if __name__=='__main__':
    a=sys.argv[1]
    if a=='serve':
        q={label(arm):spec('e11_review',[arm],ram=4) for arm in CONDITIONS}
        q[job('E11-compare')]=spec('e11_review',['finish'])
        serve('E11score',q,ready,1)
    elif a=='finish':finish()
    else:score(a)
