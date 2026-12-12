"""E07: conditional forecast of first direct 40 ms load; no waiting or post-issue information at time zero."""
import os,time,json
from pathlib import Path
import torch
from torch import nn
import numpy as np
from p02x.resident import read,put,head,FLAGS
from p03.e07_data import CUTS,OPTIONS,B,sha
D=B/'MCP-RL-p03-bf43afad4e56/work/p03/P03-dev-E07-data'
OUT=Path('work/p03/P03-dev-E07')
SEEDS=(7401,7402,7403)
FOLDS=(630801,630802,630803,630804)
ARMS={'phase_action':('candidate',),'encoder_now':('candidate','now'),
      'encoder_history':('candidate','now','history'),'motion':('candidate','now','history','motion'),
      'no_load':('candidate','now','history','motion','command'),
      'full':('candidate','now','history','motion','command','load'),
      'decoy':('candidate','now','history','motion','command','decoy'),
      'no_action':('now','history','motion','command','load'),
      'no_command':('candidate','now','history','motion','load')}
STEPS=256
def get():
    assert sha(D/'summary.json')=='c68290e82d43860ae6c7d1eca346711ccf4e87b9f64bbf5ae696429f4cf754e8'
    for f,h in read(D/'summary.json')['hashes'].items():assert sha(D/f)==h
    rec=read(D/'records.json')
    fields={k:np.array([r[k] for r in rec]) for k in ('fold','parent','track','load_ms')}
    fields['act']=np.array([OPTIONS.index(r['observed_action']) for r in rec])
    fields['diagonal']=np.array([r['proposed_pair'][0] for r in rec])
    return rec,fields
def prepare(z,x,hold):
    # Bank matched by diagonal, forecast age and sensor slot, no selection on
    # measured loads, outcomes, commanded mode, parent ID, material or later tick.
    tr=(x['fold']>0)&(x['fold']!=hold)
    n=len(tr)
    rng=np.random.default_rng(7000+hold)
    donors=np.zeros(n,'i')
    for j in [0,1]:
        rows=np.flatnonzero(x['diagonal']==j)
        bank=np.flatnonzero((x['diagonal']==j)&tr)
        while len(rows):
            ids=rng.choice(bank,len(rows))
            ok=x['track'][rows]!=x['track'][ids]
            donors[rows[ok]]=ids[ok]
            rows=rows[~ok]
    assert np.all(tr[donors]) and np.all(x['track'][donors]!=x['track'])
    np.save(OUT/f'donors-{hold}.npy',donors)
    def flat(a):return a.reshape(n*len(CUTS),-1)
    # Each decision has three possible proposals. They exist before the
    # recorded action is looked up. No measured command or commitment at issue.
    phase=np.stack(np.broadcast_arrays(x['diagonal'][:,None],CUTS[None,:]/350.),-1)
    return dict(phase=flat(phase),now=flat(z['enc'][:,:,0]),history=flat(z['enc'][:,:,1:]),
        motion=flat(z['pose']),command=flat(z['policy']),load=flat(z['proxy']),decoy=flat(z['proxy'][donors]))
def fit(block,x,hold,seed,arm,ztest,labels,act,mask,indices):
    torch.manual_seed(seed)
    keys=ARMS[arm]
    def take(key):
        if key=='load' and 'decoy' in keys:return block['decoy']
        v=block[key]
        return v if key=='phase' or key in keys else torch.zeros_like(v)
    obs=torch.cat([take(k) for k in ('phase','now','history','motion','command','load')],1)
    sd,mu=torch.std_mean(obs[mask],dim=0)
    obs=((obs-mu)/sd.clamp_min(.0001)).clamp(-8,8)
    # Proposals are the three canonical options only; no post-hoc actual
    # foot endpoint, hold duration, controller action, or trajectory key.
    menu=torch.eye(3,device='cuda') if 'candidate' in keys else torch.zeros((3,3),device='cuda')
    net=nn.Sequential(nn.Linear(obs.shape[1]+3,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,3)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.002,fused=True)
    base=net[0].weight.detach().clone()
    curve=[]
    m=len(CUTS)
    # One event per draw, then one uniformly selected still-at-risk clock.
    # Last clock may already have completed, all earlier clocks are eligible.
    lengths=mask.reshape(-1,m).sum(1)
    for step in range(STEPS):
        e=indices[torch.randint(len(indices),(512,),device='cuda')]
        j=e*m+(torch.rand(len(e),device='cuda')*lengths[e]).long()
        o=net(torch.cat((obs[j],menu[act[e]]),1))
        loss=nn.functional.binary_cross_entropy_with_logits(o[:,:2],labels[e,:2])
        loss=loss+.5*nn.functional.smooth_l1_loss(o[:,2],labels[e,2],beta=.35)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step in (0,63,127,255):curve.append(float(loss.detach()))
    def predict():
        out=torch.stack([net(torch.cat((obs[ztest],p.expand(len(ztest),3)),1)) for p in menu],1)
        return torch.cat([out[:,:,:2].sigmoid(),(out[:,:,2:3]*80+350)],2).reshape(-1,m,3,3)
    with torch.no_grad():
        delta=float((base-net[0].weight).norm())
        assert int(opt.state[net[0].weight]['step'])==STEPS and delta>0
        before=predict()
        filename=f'{hold}-{seed}-{arm}'
        fp=OUT/(filename+'.pt')
        torch.save(dict(weights=net.state_dict(),mu=mu,sd=sd,optimizer=opt.state_dict(),
             seed=seed,arm=arm,held=hold,step=STEPS,rng=torch.cuda.get_rng_state(),inputs=sha(D/'summary.json')),fp)
        net.load_state_dict(torch.load(fp,map_location='cuda',weights_only=True)['weights'])
        pred=predict()
        assert torch.isfinite(pred).all() and torch.equal(before,pred)
        if arm=='no_action':assert torch.equal(pred[:,:,0],pred[:,:,2])
        path=OUT/(filename+'.npy');np.save(path,pred.cpu().numpy())
    return dict(fold=hold,arm=arm,seed=seed,curve=curve,steps=STEPS,delta=delta,
            ntrain=len(indices),params=sum(p.numel() for p in net.parameters()),
            checkpoint=fp.name,weight_sha=sha(fp),pred=path.name,pred_sha=sha(path))
def main():
    assert os.getenv('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    OUT.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    meta=dict(id=OUT.name,source=head(),device=torch.cuda.get_device_name(),start=time.time(),
         input=str(D),arms=ARMS,seeds=SEEDS,folds=FOLDS,steps=STEPS,cutoffs=CUTS.tolist(),**FLAGS)
    put(OUT/'issued.json',meta)
    rec,x=get()
    z=dict(np.load(D/'sensors.npz'))
    cv=x['fold'];t=x['load_ms']
    assert np.all(np.isfinite(t)) and t.min()>CUTS[-2]
    labels=np.c_[t<=350,t<=400,(t-350)/80]
    def tensor(a):return torch.as_tensor(a,device='cuda')
    label=tensor(labels.astype('f'));act=tensor(x['act'])
    results=[]
    for h in FOLDS:
        train=(cv>0)&(cv!=h);test=(cv==h)|(cv<0)
        assert not set(x['parent'][train])&set(x['parent'][test])
        sel=np.flatnonzero(test);np.save(OUT/f'index-{h}.npy',sel)
        ztest=tensor(np.flatnonzero(np.repeat(test,len(CUTS))))
        mask=tensor((train[:,None]&(t[:,None]>CUTS)).ravel())
        indices=tensor(np.flatnonzero(train))
        b={k:tensor(v.astype('f')) for k,v in prepare(z,x,h).items()}
        for seed in SEEDS:
            for arm in ARMS:
                r=fit(b,x,h,seed,arm,ztest,label,act,mask,indices)
                results.append(r)
                status=dict(meta,models=len(results),updates=len(results)*STEPS,last=r,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.time()-meta['start'])
                put(OUT/'status.json',dict(status,state='training'))
                print(h,seed,arm,r['delta'],flush=True)
    assert len(results)==108 and len(set(r['params'] for r in results))==1
    put(OUT/'fits.json',results)
    report=dict(status,fit_sha=sha(OUT/'fits.json'),state='done',passed=False,scope='W63 blocked OOF, F03 transfer only')
    put(OUT/'summary.json',report);put(OUT/'status.json',report)
if __name__=='__main__':main()
