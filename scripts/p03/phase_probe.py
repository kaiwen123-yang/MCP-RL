"""Open-loop intervention on visible E09 phase, held pose. No new rollout."""
import os,math,time
import numpy as np
import torch
from p03.factor_eval import load_policy,TRAIN,OUT,job,check,sha,read,save
from p03.cmd_common import net,observation
def main():
    check(os.environ['W61_SLOTS'] and os.environ['CODEX_HOOK']=='0','lease')
    torch.set_num_threads(1)
    state,meta=load_policy('E09','track',7321,128)
    policy=net(12)
    policy.load_state_dict(state['actor']);policy.eval()
    path=TRAIN/'work/p03'/job('E09eval-track-7321-128')
    check(sha(path/'commands.npz')==read(path/'summary.json')['panels']['commands']['artifact_sha256'],'source')
    with np.load(path/'commands.npz') as z:x=dict(z)
    T=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float32)
    q,v=T(x['pose']),T(x['vel'])
    q0,v0=T(x['q0']),T(x['v0'])
    phi=T(x['phases'])
    gyro=torch.zeros(len(q0),device='cuda');prev=torch.zeros_like(q0[:,7:])
    cmd=T(np.stack([x[k] for k in ('request','omega','cue')],axis=2))
    r=[]
    with torch.no_grad():
        for j in range(600):
            a,b=(q[j-1],v[j-1]) if j else (q0,v0)
            obs=observation(a[:,7:]-q0[:,7:],b[:,6:],b[:,3:6],gyro,prev,cmd[j],phi,'track')
            act=policy(obs).tanh()
            frozen=obs.clone()
            frozen[:,-3:-1]=torch.stack(((phi-.02*2*math.pi*2.4).sin(),(phi-.02*2*math.pi*2.4).cos()),1)
            alt=policy(frozen).tanh()
            r.append(torch.stack(((act-prev).norm(dim=1),(act-alt).norm(dim=1),(alt-prev).norm(dim=1)),dim=1))
            prev=act
            gyro+=.02*(v[j,:,5]-cmd[j,:,1])
            phi+=.02*2*math.pi*2.4
    ids=np.flatnonzero((x['stop']>=0)&(x['first']==600))
    y=torch.stack(r).cpu().numpy()[x['restart'][ids,None]-10+np.arange(10),ids[:,None]]
    out=OUT/job('E09-phase-probe-7321-128');out.mkdir()
    np.savez_compressed(out/'phase.npz',ids=ids,norms=y)
    save(out/'summary.json',dict(meta,source_npz=sha(path/'commands.npz'),scheduled=320,eligible=len(ids),
         steps=0,ok=True,physics_steps=0,median_norms=np.median(y,axis=(0,1)).tolist(),
         rule='Observed normalized action change, change due to resetting only phase to previous tick, residual vs previous action. Reconstructed actor using archived states. No behavior or causal dynamics inference.'))
if __name__=='__main__':main()
