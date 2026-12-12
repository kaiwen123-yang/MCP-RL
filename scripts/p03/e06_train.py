"""E06 development: supervised probability fits on recorded closed-loop trajectories."""
import os,time,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from p03.e06_data import KEYS,B,E03,E04
from p03.encoder import sha,TARGETS,SEEDS
from p02x.resident import head,read,put,FLAGS
D=B/'MCP-RL-p03-5602d35426d4/work/p03/P03-dev-E06-data'
OUT=Path('work/p03/P03-dev-E06')
FOLDS=(630801,630802,630803)
# Same parameter count. Geometric and decoy views keep the entire first five fields.
NEW={'support':'support','support_geom':'support','support_decoy':'support',
     'support_private':'private','support_shift':'shift','near':'near','near_geom':'near','near_decoy':'near',
     'old_gate_near':'old_gate_near','old_gate_near_geom':'old_gate_near',
     'old_xy_support':'old_xy_support','old_xy_support_geom':'old_xy_support'}
REUSE={'no_map':(E03,'no_map','old'),'temporal':(E03,'temporal','temporal'),
       'old':(E03,'shared','old'),'old_geom':(E03,'geometry_age','old'),
       'rolling':(E04,'shared','rolling'),'rolling_geom':(E04,'geometry_age','rolling')}
STEPS=320
def getdata():
    assert sha(D/'summary.json')=='9806d0adf76e5f9f02531a042aee934919121f3ad579cc779363687aa52de31d'
    assert sha(D/'audit.json')=='c44fd2ede5ef06620a6ea3d836bf7fd9f50ea3e26a110b4b0f8c66f4c8b0076c'
    assert sha(D/'data.npz')==read(D/'summary.json')['data_sha256']
    assert read(D/'summary.json')['matched']
    audit=read(D/'audit.json')
    seq=[(v['parent'],v['case'],v['calls'],*[v['address'][k]['effective'] for k in ('old','rolling','support','near')]) for v in audit]
    assert hashlib.sha256(json.dumps(seq).encode()).hexdigest()=='a529df2210029ababf0e33d46682fc7f7c304790d7a265eb8ef6d1c4b90f6760'
    with np.load(D/'data.npz') as z:
        return {k:z[k] for k in z.files},audit

def donors(arr,idx,train,hold,label):
    """Training-only fixed random bank, vector payload sampled as a unit.
    Match owner, query leg, query support/velocity phase, and log age band.
    Relax strata only when necessary. Never borrow from the same recording.
    """
    v=arr['maps'][:,idx]
    flat=v.reshape(-1,8)
    h=np.flatnonzero(flat[:,0])
    ptr=arr['ptr'][:,idx].reshape(-1)
    run=arr['run'][h//4]
    assert np.all(ptr[h]>=0)
    age=np.digitize(flat[h,1],[1.,2.,4.,8.,16.])
    leg=h%4;owner=ptr[h]%4;phase=arr['phase'].reshape(-1)[h]
    rng=np.random.default_rng(8060+hold+idx)
    chosen=np.full(len(h),-1,'i');levels=np.full(len(h),-1,'i')
    # Eligibility in the bank comes solely from the training partition.
    bank=train[h//4]
    for lev,code in enumerate([(((owner*4+leg)*4+phase)*6+age),((owner*4+phase)*6+age),
                              (owner*4+phase),owner,np.zeros_like(owner)]):
        ix=np.flatnonzero(chosen<0)
        for c in np.unique(code[ix]):
            pool=h[bank&(code==c)]
            if len(pool)==0:continue
            dest=ix[code[ix]==c]
            for _ in range(6):
                r=rng.choice(pool,len(dest))
                ok=arr['run'][r//4]!=run[dest]
                chosen[dest[ok]]=r[ok];levels[dest[ok]]=lev
                dest=dest[~ok]
                if not len(dest):break
    # Rare category with a single donor recording: sample another training run.
    for j in np.flatnonzero(chosen<0):
        chosen[j]=rng.choice(h[bank&(run!=run[j])]);levels[j]=5
    assert train[chosen//4].all() and np.all(arr['run'][chosen//4]!=run)
    v2=flat.copy();v2[h,5:]=flat[chosen,5:]
    assert np.array_equal(v2[:,:5],flat[:,:5]) and not v2[v2[:,0]==0].any()
    path=OUT/f'{label}-{hold}-donors.npz'
    np.savez_compressed(path,hit=h,donor=chosen,level=levels)
    return v2.reshape(v.shape),dict(sha256=sha(path),matches=np.bincount(levels,minlength=6).tolist(),
        hits=len(h),all_training=True,same_record=0,changed=int(np.any(flat[h,5:]!=flat[chosen,5:],axis=1).sum()))
def inputs(arr,hold,train):
    out={};negative={}
    for arm,key in list(NEW.items())+[(k,v[2]) for k,v in REUSE.items()]:
        idx=KEYS.index(key)
        f=arr['maps'][:,idx].copy()
        if arm=='no_map':f.fill(0)
        elif arm.endswith('_geom'):f[:,:,5:]=0
        elif arm.endswith('_decoy'):f,negative[arm]=donors(arr,idx,train,hold,arm)
        out[arm]=torch.as_tensor(f.reshape(len(f),32),device='cuda')
    put(OUT/f'donor-audit-{hold}.json',negative)
    return out
def model(dim):
    return nn.Sequential(nn.Linear(dim,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,16)).cuda()
def one(arm,seed,hold,x,v,y,tr,te,prior):
    torch.manual_seed(seed)
    z=torch.cat([x,v],1)
    sd,mu=torch.std_mean(z[tr],dim=0)
    z=(z-mu)/sd.clamp_min(.0001)
    net=model(z.shape[1])
    new=arm in NEW
    name=f'{arm}-{seed}-{hold}'
    meta=dict(arm=arm,seed=seed,hold=hold,new=new,ntrain=len(tr),ntest=len(te),
              parameters=sum(p.numel() for p in net.parameters()),updates=STEPS if new else 0)
    if new:
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
        base=net[0].weight.detach().clone()
        curve=[]
        for i in range(STEPS):
            idx=tr[torch.randint(len(tr),(1024,),device='cuda')]
            loss=nn.functional.binary_cross_entropy_with_logits(net(z[idx]).view(-1,4,4),y[idx])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if i in (0,79,159,319):curve.append(float(loss.detach()))
        delta=float((net[0].weight.detach()-base).norm())
        assert delta>0 and int(opt.state[net[0].weight]['step'])==STEPS
        fp=OUT/(name+'.pt')
        torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),mu=mu,sd=sd,seed=seed,arm=arm,
             held=hold,rng=torch.cuda.get_rng_state(),inputs=sha(D/'summary.json')),fp.with_suffix('.tmp'))
        fp.with_suffix('.tmp').replace(fp)
        with torch.no_grad():before=net(z[te])
        meta.update(delta=delta,curve=curve)
    else:
        folder,orig,_=REUSE[arm]
        r=prior[folder,orig,hold,seed]
        fp=folder/r['checkpoint']
        assert sha(fp)==r['digest'] and r['ntrain']==len(tr) and r['ntest']==len(te)
    with torch.no_grad():
        saved=torch.load(fp,map_location='cuda',weights_only=True)
        assert saved['held']==hold and saved['seed']==seed
        # Old checkpoints must reproduce the original input statistics and scores.
        assert torch.equal(mu,saved['mu']) and torch.equal(sd,saved['sd']),name
        net.load_state_dict(saved['net'])
        logit=net(z[te])
        if new:assert torch.equal(logit,before)
        p=logit.view(-1,4,4).sigmoid()
        assert torch.isfinite(p).all()
        brier=(p-y[te]).square().mean((0,2)).tolist()
        if not new:assert np.allclose(brier,r['brier'],atol=1.e-7,rtol=0.),(name,brier,r['brier'])
        path=OUT/(name+'.npy')
        np.save(path,p.cpu().numpy())
        meta.update(brier=brier,checkpoint=str(fp.resolve()),digest=sha(fp),prob=path.name,prob_sha256=sha(path))
        put(OUT/(name+'.json'),meta)
    return meta

def main():
    assert os.getenv('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=False)
    base=dict(id=OUT.name,source=head(),data_source=str(D),device=torch.cuda.get_device_name(),start=time.time(),
              formal=False,targets=TARGETS,arms=NEW,reused=list(REUSE),seeds=SEEDS,folds=FOLDS,**FLAGS)
    put(OUT/'issued.json',base)
    arr,audit=getdata()
    assert sha(E03/'fits.json')=='5d32a18362e51f3271926229449e86db228fa3e79e152bec7842af84e39db493'
    assert sha(E04/'fits.json')=='58b47023fce960717c35dea6cfba9b949ef654b9098c2612e81ed6c7d8e9fd74'
    prior={(path,r['arm'],r['hold'],r['seed']):r for path in (E03,E04) for r in read(path/'fits.json')}
    x=torch.as_tensor(arr['history'],device='cuda')
    y=torch.as_tensor(arr['y'],device='cuda')
    assert x.shape==(40656,231) and y.shape==(40656,4,4)
    fits=[];errors={}
    for hold in FOLDS:
        test=np.array([r['specimen']==hold for r in audit])[arr['run']]
        assert not {r['parent'] for r in audit if r['specimen']==hold}&{r['parent'] for r in audit if r['specimen']!=hold}
        te=torch.where(torch.as_tensor(test,device='cuda'))[0]
        tr=torch.where(torch.as_tensor(~test,device='cuda'))[0]
        np.save(OUT/f'index-{hold}.npy',te.cpu().numpy())
        features=inputs(arr,hold,~test)
        for seed in SEEDS:
            for arm in list(REUSE)+list(NEW):
                key=f'{arm}-{seed}-{hold}'
                try:
                    r=one(arm,seed,hold,x,features[arm],y,tr,te,prior)
                    fits.append(r)
                    print(key,r['brier'],flush=True)
                except Exception:
                    import traceback
                    errors[key]=traceback.format_exc()
                    print(errors[key],flush=True)
                    if len(errors)>=4:raise
                n=sum(t['new'] for t in fits)
                live=dict(base,state='training',completed=len(fits),models=n,updates=n*STEPS,errors=errors,
                          peak_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.time()-base['start'])
                put(OUT/'status.json',live)
    put(OUT/'fits.json',fits)
    assert len(fits)==162 and n==108 and not errors and len(set(t['parameters'] for t in fits))==1
    final=dict(live,state='done',passed=False,verified_controls=54,fit_digest=sha(OUT/'fits.json'),
               macro_brier={a:np.mean([r['brier'] for r in fits if r['arm']==a],0).tolist() for a in features})
    put(OUT/'summary.json',final);put(OUT/'status.json',final)
if __name__=='__main__':main()
