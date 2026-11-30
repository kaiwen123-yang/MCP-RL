"""Short causal response from a held B0 command, measured support and the previous control solution."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from w62.material.belief import SpectrumPrior, WorldBelief

ROOT=Path(__file__).resolve().parents[3]
STORE=Path('/root/autodl-tmp/MCP-RL-w62/work/w62/response-a2-v1')
OUT=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/material'
E=ROOT.parent/'MCP-RL-w62-learning/work/w62/snapshots/93c793039076'
LANE=E/'work/w62/learning/w62-e-b0-execution-v1/development'
X=ROOT.parent/'MCP-RL-w62-control/work/w62/runtime-d80f11c1597f/work/w62-results/w62-c0-d80f11c159/episodes'
LEASE=ROOT/'scripts/w61/lease.py'
MS=(20,100,350,640,1300,2000)
WEIGHTS=ROOT.parent/'MCP-RL-w61-material/work/w61/material/weights.pt'


def write(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def collect(item):
    mode,sign=item
    label='plus' if sign>0 else 'minus'
    name=f'w62-a2-response-case-b-m{mode}-{label}-v1'
    folder=STORE/name
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(str(E/p) for p in ('scripts','scripts/w61/learning','src','work/upstreams/mujoco_mpc/python')))
    subprocess.run([sys.executable,str(LEASE),'--runtime',str(E),'--job',name,'--slots','1','--cores','1.25',
        '--ram-gib','2','--scratch-gib','.16','--',sys.executable,'-m','w62.learning.collect','--out',str(folder),'--method',
        'B0-development','--case','B','--role','development','--seed','6201','--duration','3.2','--quota','9999',
        '--variant',f'{mode}:{sign}'],env=env,check=True)
    return folder


def dataset(paths):
    feats=[];labels=[];meta=[];miss={str(h):0 for h in MS};inputs={}
    prior=SpectrumPrior(WEIGHTS,6111)
    for folder in paths:
        p=folder/'trajectory.npz';events=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines()]
        inputs[str(p)]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
        with np.load(p) as f: tr=f['control'].astype(float)
        bank=WorldBelief(prior.normal_spectrum(np.zeros(3)),prior.tau)
        mats=np.concatenate([np.load(f)['foot'] for f in sorted(folder.glob('material-*.npz'))])
        boundary=0
        for i in range(1,len(tr)):
            t=tr[i,0]
            while boundary+39<len(mats) and mats[boundary+39,1]<=t+1e-8:
                r=mats[boundary+39];xyz=r[6:18].reshape(4,3)
                bank.observe(dict(dt=.008,soft=r[2:6].astype(bool),xy=xyz[:,:2],bottom=xyz[:,2]))
                boundary+=40
            event=next((e for e in events if e['start_s']-1e-6<=t<e['end_s']-1e-6),None)
            if event is None:continue
            first=(abs(t-events[0]['start_s'])<1e-6)
            if not first and i%5:continue
            prev=tr[i-1];pos=prev[2:21];vel=prev[21:39];feet=prev[63:75].reshape(4,3)
            history=[]
            for leg,xy in enumerate(feet[:,:2]):
                prediction=bank.response(xy,.0005,.02,leg)
                history.extend([prediction['residual_m']*1000,prediction['cross_fraction']])
            act=np.asarray(event['issued_action'])/np.array([.022,.015,.004,.08])
            state=np.r_[pos[2:],vel,prev[39:51]-pos[7:],prev[87:99]/100,prev[75:87]/100,
                        (feet-pos[:3]).ravel(),history,tr[i,99:103],np.eye(3)[event['mode']],act,t-event['start_s']]
            for h in MS:
                j=i+round(h/2)-1
                if j>=len(tr):miss[str(h)]+=1;continue
                end=tr[j];dt=h/1000
                # Movement, work and slip proxies are measured from the actual plant trajectory.
                work=np.abs(tr[i:j+1,51:63]*tr[i:j+1,27:39]).sum()*.002
                future=np.r_[end[2]-pos[0]-dt*vel[0],end[4]-pos[2]-dt*vel[2],end[21]-vel[0],
                    (end[63:75]-prev[63:75]),(end[87:99]-prev[87:99])/100,end[99:103],work/20]
                feats.append(np.r_[state,dt]);labels.append(future)
                meta.append((folder.name,event['mode'],first,h,target_cost(future,dt,vel[0])))
    return np.asarray(feats),np.asarray(labels),meta,miss,inputs


def target_cost(y,dt,v):
    return -(y[0]+dt*v)+.04*y[-1]+.001*np.linalg.norm(y[15:27])


class Model(nn.Module):
    def __init__(self,n,m):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,m))
    def forward(self,x):return self.net(x)


def array(x):
    return torch.as_tensor(x,dtype=torch.float32,device='cuda')


def main():
    STORE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    training=sorted(LANE.glob('*/trajectory.npz'))
    if len(training)!=6:raise ValueError('Expected the six committed A forced trajectories')
    x,y,m,missing,inputs=dataset([p.parent for p in training])
    short=np.array([q[3]<=350 for q in m]);a,b=array(x[short]),array(y[short])
    xm,xs=a.mean(0),a.std(0).clamp_min(.01);ym,ys=b.mean(0),b.std(0).clamp_min(.015)
    a=(a-xm)/xs;b=(b-ym)/ys
    torch.manual_seed(6247);torch.cuda.manual_seed_all(6247);torch.set_num_threads(1)
    model=Model(a.shape[1],b.shape[1]).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001)
    g=torch.Generator(device='cuda').manual_seed(6247)
    begin=time.monotonic()
    for _ in range(600):
        idx=torch.randint(len(a),(128,),generator=g,device='cuda')
        loss=nn.functional.smooth_l1_loss(model(a[idx]),b[idx])
        opt.zero_grad();loss.backward();opt.step()
    torch.cuda.synchronize();elapsed=time.monotonic()-begin
    cp=STORE/'a2-6247.pt'
    torch.save(dict(state=model.cpu().state_dict(),x_mean=xm.cpu(),x_scale=xs.cpu(),y_mean=ym.cpu(),y_scale=ys.cpu(),
        seed=6247,updates=600,fit_case='A',durations_ms=[20,100,350]),cp)
    model.cuda().eval()
    report=dict(fit_sources=inputs,fit_rows=len(a),updates=600,optimizer='AdamW',gpu=torch.cuda.get_device_name(),
        gpu_training_wall_s=elapsed,gpu_peak_bytes=torch.cuda.max_memory_allocated(),method='direct held B0 policy residual to constant-velocity body motion with prior applied command, previous WBC solution, measured foot forces and world-cell recovery; contact outputs included',
        checkpoint=str(cp),sha256=hashlib.file_digest(cp.open('rb'),'sha256').hexdigest(),physical_steps_by_this_fit=0,
        qualified_for_long_pathwise=False,fit_case='A',test_case='B',heldout_status='waiting_for_qualified_X',deadlines=None)
    write(OUT/'short-response.json',report)
    # Eligibility by controller identity. The stored qualification receipt is definitive when either case ends.
    for case in 'ab':
        r=X/f'w62-c0-d80f11c159-{case}-e60.json'
        while not r.is_file():time.sleep(20)
        if json.loads(r.read_text())['stage_status']!='passed':
            report.update(heldout_status='blocked_common_qualification',case=case)
            write(OUT/'short-response.json',report);return
    with ThreadPoolExecutor(6) as pool:
        held=list(pool.map(collect,[(mode,s) for mode in range(3) for s in (-.75,.75)]))
    xx,yy,meta,excluded,validation=dataset(held)
    with torch.no_grad():prediction=(model((array(xx)-xm)/xs)*ys+ym).cpu().numpy()
    by_horizon={};pairs=[]
    for h in MS:
        keep=np.array([q[3]==h for q in meta])
        if not keep.any():
            by_horizon[str(h)]=dict(available=0,missing=excluded[str(h)]);continue
        e=prediction[keep]-yy[keep]
        by_horizon[str(h)]=dict(available=int(keep.sum()),missing=excluded[str(h)],body_x_rmse_m=float(np.sqrt(np.mean(e[:,0]**2))),
            per_force_coordinate_rmse_N=100*float(np.sqrt(np.mean(e[:,15:27]**2))),contact_accuracy=float(np.mean((prediction[keep,27:31]>.5)==(yy[keep,27:31]>.5))),
            mechanical_work_mae_J=float(np.abs(e[:,-1]).mean()*20),scope='trained horizon' if h<=350 else 'extrapolation')
        for mode in range(3):
            k=[i for i,r in enumerate(meta) if r[1]==mode and r[2] and r[3]==h]
            if len(k)!=2:continue
            actual=np.array([meta[i][4] for i in k])
            est=np.array([target_cost(prediction[i],h/1000,xx[i,17]) for i in k])
            pairs.append(dict(horizon_ms=h,mode=mode,actual_signed_difference=float(actual[1]-actual[0]),
                model_signed_difference=float(est[1]-est[0]),model_choice_regret=float(actual[np.argmin(est)]-np.min(actual)),
                direction_agrees=bool(np.sign(np.diff(actual)[0])==np.sign(np.diff(est)[0]))))
    report.update(heldout_status='completed',heldout_sources=validation,metrics=by_horizon,paired_first_decisions=pairs,
        role_scope='Finite perturbation and two-candidate ranking on forced short trajectories; measured short costs only. No natural terminal value target or long path gradient qualification.',
        evaluation_real_steps=sum(int(json.loads((p/'result.json').read_text())['physical_steps']) for p in held))
    write(OUT/'short-response.json',report)


if __name__=='__main__':main()
