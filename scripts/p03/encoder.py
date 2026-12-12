"""P03-dev-E01. Rolling forecast, never an intervention or a material comparison."""
from pathlib import Path
import hashlib, json, os, time, subprocess, re
import numpy as np
import torch
from torch import nn

ROOT=Path.cwd()
OUT=ROOT/'work/p03/P03-dev-E01'
LAGS=np.array([1,3,6,11,21,41,81,161,321,641,1281,2561])
ARMS=['posture','current','local80','temporal','delayed','full']
SEEDS=[7301,7302,7303]
STEPS=320
TARGETS=['contact40','load40','contact160','load160']
FLAGS=dict(deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,formal=False)
def put(name,row):
    p=OUT/name
    f=p.with_suffix('.partial')
    f.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False,sort_keys=True))
    f.replace(p)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def raw():
    jobs=ROOT.parent/'MCP-RL-w63/work/w63/jobs'
    w=sorted(jobs.glob('p2-ac-m63080[1-4]-s6309[12]-[AB]/A[01]C[01]'))
    assert len(w)==64
    for p in w:
        m,s,g=re.fullmatch(r'p2-ac-m(\d+)-s(\d+)-([AB])',p.parent.name).groups()
        yield [p/'trajectory.npz'],dict(parent=m+'-'+s,specimen=int(m),case=g,group='W63',prefix=None)
    for key,pat in [('67a201f1c76a','L4X_*'),('f334773a0820','L4S_*'),('0b8f599a9453','L5U_*')]:
        base=ROOT.parent/('MCP-RL-p02x-'+key)/'work/p02x/artifacts'
        for p in sorted(base.glob(pat+'/63080*-6309?')):
            prefix=json.loads((p/'prefix.json').read_text())
            kind=p.parent.name[:3]
            files=[p/'prefix/trajectory.npz',p/('transport' if kind=='L4X' else 'query')/'trajectory.npz']
            yield files,dict(parent=p.name,specimen=int(p.name.split('-')[0]),case=p.parent.name,group=kind,
                             prefix=prefix['verified'],prefix_receipt=sha(p/'prefix.json'))

def rows(a,start):
    # Observation at k-1, labels at k+h. Force threshold is an offline proxy only.
    tt=np.rint(a[:,0]*500).astype(int)
    assert np.all(np.diff(tt)==1)
    kin=np.c_[a[:,8:20],a[:,26:38]]
    assert kin.shape[1]==24 and np.isfinite(kin).all()
    f=a[:,76:86:3]
    assert f.shape[1]==4 and np.isfinite(f).all()
    k=np.arange(max(int(LAGS.max()+100),start),len(a)-84,5)
    assert len(k)>0
    x=kin[k[:,None]-LAGS]
    lag=kin[k[:,None]-LAGS-100]
    y=[]
    for h in (20,80):
        y.extend([f[k+h]>1,np.stack([f[k+h+j]>10 for j in range(5)]).all(0)])
    return x,lag,np.stack(y,1).astype('f'),(f[k-1]>10),tt[k]

def extract():
    X=[];Z=[];Y=[];B=[];G=[];M=[]
    for i,(files,r) in enumerate(raw()):
        parts=[]
        for p in files:
            with np.load(p) as z:
                assert str(z['fields']).startswith('t,qpos19,qvel18,applied_ctrl12,total_torque12,foot_xyz12,grf12,')
                parts.append(z['control'])
        x,z,y,b,t=rows(np.concatenate(parts),len(parts[0]) if len(parts)==2 else 0)
        r.update(paths=list(map(str,files)),sha256=list(map(sha,files)),n=len(t),first=int(t[0]),last=int(t[-1]))
        M.append(r)
        for dst,item in zip((X,Z,Y,B,G),(x,z,y,b,np.full(len(t),i))): dst.append(item)
    assert len(M)==96
    put('inputs.json',M)
    return [torch.as_tensor(np.concatenate(v),device='cuda') for v in (X,Z,Y,B,G)], M

def view(x,z,arm):
    v=x.clone()
    if arm=='posture':
        v[:,1:]=0;v[:,:,12:]=0
    elif arm=='current':v[:,1:]=0
    elif arm=='local80':v[:,6:]=0
    elif arm=='temporal':v[:,9:]=0
    elif arm=='delayed':v[:,6:]=z[:,6:]
    return v.flatten(1)

def score(p,y,b,mask):
    p,y,b=p[mask],y[mask],b[mask]
    err=(p-y).square()
    d=dict(n=len(y),brier=err.mean((0,2)).tolist(),accuracy=((p>=.5)==y.bool()).float().mean((0,2)).tolist(),
           prevalence=y.mean((0,2)).tolist())
    for j in [1,3]:
        change=(b!=y[:,j].bool())
        d[TARGETS[j]+'_changed']=int(change.sum())
        d[TARGETS[j]+'_change_brier']=float(err[:,j][change].mean()) if change.any() else None
    return d

def fit(data,M,fold,train,test,seed,arm):
    x,z,y,b,g=data
    it=torch.where(train[g])[0]; ie=torch.where(test[g])[0]
    assert len(it)>0 and len(ie)>0 and not (train&test).any()
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x.size(1)*24,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,16)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
    v=view(x,z,arm)
    sd,mu=torch.std_mean(v[it],dim=0)
    v=(v-mu)/sd.clamp_min(.0001)
    initial=net[0].weight.detach().clone()
    curve=[]
    for j in range(STEPS):
        ii=it[torch.randint(len(it),(1024,),device='cuda')]
        loss=nn.functional.binary_cross_entropy_with_logits(net(v[ii]).view(-1,4,4),y[ii])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if j in (0,79,159,319):curve.append(float(loss))
    with torch.no_grad():
        p=net(v[ie]).reshape(-1,4,4).sigmoid()
        delta=float(torch.linalg.norm(net[0].weight-initial))
        assert delta>0 and torch.isfinite(p).all() and int(opt.state[net[0].weight]['step'])==STEPS
        d=dict(fold=fold,arm=arm,seed=seed,steps=STEPS,curve=curve,delta=delta,ntrain=len(it),ntest=len(ie),
               params=sum(t.numel() for t in net.parameters()),score=score(p,y[ie],b[ie],slice(None)))
        d['by_run']={str(i):score(p,y[ie],b[ie],g[ie]==i) for i in torch.where(test)[0].tolist()}
        path=OUT/(fold+'-'+arm+'-'+str(seed)+'.pt')
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),mu=mu,sd=sd,seed=seed,step=STEPS,
                        rng=torch.cuda.get_rng_state(),fold=fold,arm=arm,inputs=sha(OUT/'inputs.json')),path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        ck=torch.load(path,weights_only=True,map_location='cuda')
        net.load_state_dict(ck['model'])
        assert torch.equal(net(v[ie]).sigmoid().reshape_as(p),p)
        d.update(checkpoint=path.name,digest=sha(path))
        return d

def folds(M):
    domain=np.array([r['group']=='W63' for r in M])
    ok=np.array([r['prefix'] is not False for r in M])
    sp=np.array([r['specimen'] for r in M])
    a=np.array([r['case']=='A' for r in M])
    for w in [True,False]:
        use=(domain==w)&ok
        for m in range(630801,630805 if w else 630804):
            yield ('W63-' if w else 'P02-')+str(m),use&(sp!=m),use&(sp==m)
    # Joint specimen + A/B domain holdout. Never train on either held group.
    for m in range(630801,630805):
        for case in [True,False]:
            yield 'cross-'+str(m)+('-A' if case else '-B'),domain&(sp!=m)&(a!=case),domain&(sp==m)&(a==case)

def main():
    assert os.environ['CODEX_HOOK']=='0' and os.getenv('W61_SLOTS') and torch.cuda.is_available()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=False)
    start=time.time()
    s=dict(job=OUT.name,head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),started=start,
           device=torch.cuda.get_device_name(),torch=torch.__version__,affinity=sorted(os.sched_getaffinity(0)),
           targets=TARGETS,lags_ms=(2*LAGS).tolist(),fits=0,updates=0,state='extract',**FLAGS)
    put('status.json',s)
    data,M=extract()
    s.update(windows=len(data[0]),native_runs=len(M),prefix_rejected=sum(r['prefix'] is False for r in M))
    report=[]
    for fold,tr,te in folds(M):
        assert not ({r['parent'] for r,f in zip(M,tr) if f}&{r['parent'] for r,f in zip(M,te) if f})
        train,test=[torch.as_tensor(mask,device='cuda') for mask in (tr,te)]
        for seed in SEEDS:
            for arm in ARMS:
                r=fit(data,M,fold,train,test,seed,arm)
                put(r['checkpoint']+'.json',r)
                report.append({k:v for k,v in r.items() if k!='by_run'})
                s.update(state='training',fits=len(report),updates=len(report)*STEPS,elapsed=time.time()-start,
                         peak_mib=torch.cuda.max_memory_allocated()/2**20,last=report[-1])
                put('status.json',s)
                print(fold,seed,arm,s['updates'],r['score']['brier'],flush=True)
    summary={}
    for domain in ('W63','P02','cross'):
        summary[domain]={arm:np.mean([r['score']['brier'] for r in report if r['fold'].startswith(domain) and
                         r['arm']==arm],axis=0).tolist() for arm in ARMS}
    assert len(report)==270
    put('fits.json',report)
    put('summary.json',dict(s,state='complete',macro_brier=summary))
    put('status.json',dict(s,state='complete'))

if __name__=='__main__':main()
