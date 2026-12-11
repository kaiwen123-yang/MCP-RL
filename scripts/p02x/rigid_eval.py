"""Out-of-run rigid speed tracking with a frozen mean policy. No optimizer, no task replays."""
from .resident import DATA,PLAN,read,put,head,FLAGS
from .storage import now,check
from .step_repair import STABLE
from .ladder import sha
import json,math,time,os
import numpy as np

def run():
    import torch
    from torch import nn
    from .gpu import inputs,make,wp,mw,XML
    cfg=read(PLAN/'rigid.json')
    plan=read(PLAN/'evaluation-repair.json')
    rec=read(STABLE/'training/baseline/receipt.json')
    path=STABLE/'training/baseline'/rec['checkpoint']['name']
    check(rec['passed'] and rec['update']==2048 and sha(path)==plan['weight_sha256']==rec['checkpoint']['sha256'],'frozen actor')
    check(sha(XML)==cfg['xml_sha256'] and os.getenv('W61_SLOTS'),'environment')
    torch.set_num_threads(1);wp.init();wp.set_device('cuda:0')
    stream=wp.get_stream();torch.cuda.set_stream(wp.stream_to_torch(stream))
    torch.manual_seed(plan['seed']);rng=np.random.default_rng(plan['seed'])
    groups=plan['groups'];n=plan['matched_per_group'];N=n*len(groups);steps=cfg['episode_decisions']
    seed,_=inputs()
    m,model,d,feet,h,prev,reaction,reset=make(N,seed)
    T=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
    q,v,u=[wp.to_torch(z) for z in (d.qpos,d.qvel,d.ctrl)]
    net=nn.Sequential(nn.Linear(49,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,12)).cuda()
    saved=torch.load(path,map_location='cpu',weights_only=True)
    check(saved['source']==rec['source'] and saved['updates']==2048,'checkpoint identity')
    net.load_state_dict(saved['actor']);net.eval()
    neutral=T(seed[7:19]);scale=T(cfg['action_scale']);lower,upper=T(m.actuator_ctrlrange.T)
    lo,hi=T(m.jnt_range[m.actuator_trnid[:,0]].T)
    phases=rng.uniform(0.,2.*np.pi,n);speeds=rng.uniform(.12,.25,n)
    request=np.tile(speeds,(steps,len(groups)))
    phase=T(np.tile(phases,len(groups)))[:,None]
    for j,g in enumerate(groups):
        if g=='switch':
            request[:,j*n:(j+1)*n]=np.repeat(plan['switch_m_s'],steps//4)[:,None]
    commands=T(request)
    mw.step(model,d);wp.synchronize()
    with wp.ScopedCapture() as cap:
        for _ in range(10):mw.step(model,d)
    reset();wp.synchronize()
    for j,g in enumerate(groups):
        span=slice(j*n,(j+1)*n)
        if g.startswith('yaw'):
            a=math.radians(float(g[3:]))/2.
            # Left-multiply a world-z rotation on the common native initial orientation.
            c,s=math.cos(a),math.sin(a);qw,qx,qy,qz=seed[3:7]
            q[span,3:7]=T([c*qw-s*qz,c*qx-s*qy,c*qy+s*qx,c*qz+s*qw])
        if g.startswith('vy'):v[span,1]+=float(g[2:])
    out=DATA/'artifacts/L6R_rigid_eval';out.mkdir(parents=True,exist_ok=False)
    put(out/'issued.json',dict(source=head(),checkpoint=sha(path),at=now(),N=N,groups=groups,**FLAGS))
    initial=q.clone();last=torch.zeros((N,12),device='cuda')
    pose=torch.empty((steps,N,19),device='cuda');vel=torch.empty((steps,N,18),device='cuda')
    ctrl=torch.empty((steps,N,12),device='cuda')
    first=torch.full((N,),steps,dtype=torch.long,device='cuda')
    why=torch.zeros(N,dtype=torch.int32,device='cuda')
    tm=time.perf_counter()
    with torch.no_grad():
        for j in range(steps):
            obs=torch.cat((q[:,2:7],q[:,7:]-neutral,v[:,:6],v[:,6:]*.1,last,commands[j,:,None],phase.sin()),1)
            last=net(obs).tanh();u.copy_((neutral+scale*last).clamp(lower,upper))
            for _ in range(10):wp.capture_launch(cap.graph)
            pose[j].copy_(q);vel[j].copy_(v);ctrl[j].copy_(u)
            phase.add_(.02*2.*math.pi*2.4)
            fall=(q[:,2]<.12)|((1-2*(q[:,4].square()+q[:,5].square()))<.36)
            joint=((q[:,7:]<lo)|(q[:,7:]>hi)).any(1)
            nonfinite=~torch.isfinite(q).all(1)|~torch.isfinite(v).all(1)
            stop=(first==steps)&(fall|joint|nonfinite)
            first[stop]=j
            why[stop]=(fall.int()+2*joint.int()+4*nonfinite.int())[stop]
            # Outputs beyond the first termination are excluded, never turned into new episodes.
            if stop.any():
                q[stop]=T(seed[:19]);v[stop]=T(seed[19:])
    wp.synchronize();elapsed=time.perf_counter()-tm
    pose,vel,ctrl,first,why,initial=[a.cpu().numpy() for a in (pose,vel,ctrl,first,why,initial)]
    arrays=out/'evaluation.npz'
    np.savez_compressed(arrays,q0=initial,pose=pose,vel=vel,ctrl=ctrl,request=request,first=first,reason=why,
                        phases=phases,groups=np.asarray(groups),hz=50)
    summary={}
    for j,g in enumerate(groups):
        ix=np.arange(j*n,(j+1)*n);done=ix[first[ix]==steps]
        stats=dict(n=n,finished=len(done),falls=int(np.sum((why[ix]&1)!=0)),joint=int(np.sum((why[ix]&2)!=0)),
                   nonfinite=int(np.sum((why[ix]&4)!=0)),lost=n-len(done))
        if len(done):
            err=abs(vel[:,done,0]-request[:,done])
            dx=pose[-1,done,0]-initial[done,0];dy=abs(pose[-1,done,1]-initial[done,1])
            stats.update(mean_abs_error_m_s=float(err.mean()),after_1s_mae_m_s=float(err[50:].mean()),
                mean_progress_m=float(np.mean(dx)),expected_m=float(request[:,done].sum(0).mean()*.02),
                lateral_p95_m=float(np.percentile(dy,95)),median_world_mae_m_s=float(np.median(err.mean(0))))
        summary[g]=stats
    return dict(ok=True,checkpoint=sha(path),policy='mean action with tanh; original seven-tensor observation',
       requested=N,completed=int(np.sum(first==steps)),horizon_s=12,updates=0,physics_steps=int(np.minimum(first+1,steps).sum())*100,
       simulated_steps_including_excluded_tail=N*steps*100,summary=summary,wall_s=elapsed,artifact_sha256=sha(arrays),
       scope='rigid speed tracking only; independent phase and command generator, matched perturbations; no material or route qualification')
if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
