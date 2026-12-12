"""P03-dev-E08. Matched rapid rigid PPO reward ablation. No soft terrain.
Training, physical step, action limits and evaluator adapted from P02x at 499a0c1c9. Paired extension of c48eac517843.
"""
from pathlib import Path
import hashlib,json,os,time,sys,math
import numpy as np
from p02x.resident import ROOT,PLAN,read,put,head,FLAGS
from p02x.storage import check,now
from p02x.ladder import sha
from p02x.rigid_train import qualification

DATA=ROOT/'work/p03'
SEEDS=(7313,7314,7315,7316)
def output(name,seed):
    return DATA/f"P03-dev-E08-{name}-{seed}"
def digest_tensors(tensors):
    h=hashlib.sha256()
    for t in tensors:h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def observation(joint,velocity,gyro,last,command,phase,gyro_z):
    """Ideal sensor channels only. Integrated gyro-z is not absolute yaw."""
    import torch
    return torch.cat((joint,velocity*.1,gyro,gyro_z,last,command,phase.sin(),phase.cos()),1)

def old_drift():
    old=ROOT.parent/'MCP-RL-p02x-5150853f6861/work/p02x'
    path=old/'artifacts/L6R_rigid_eval/evaluation.npz'
    check(sha(path)==read(old/'L6R_rigid_eval.json')['artifact_sha256']=='88ff23efe676dbeabf678df207e31834bc9145d106f241308e15551c7e35b4b3','prior identity')
    with np.load(path) as z:
        p,v,p0=z['pose'],z['vel'],z['q0']
        check(np.all(z['first']==600),'all nominal trajectories present')
        w,x,y,r=np.moveaxis(p[:,:,3:7],-1,0)
        yaw=np.arctan2(2*(w*r+x*y),1-2*(y*y+r*r))
        fore=v[:,:,0]*np.cos(yaw)+v[:,:,1]*np.sin(yaw)
        lat=v[:,:,1]*np.cos(yaw)-v[:,:,0]*np.sin(yaw)
        d={}
        for j,g in enumerate(z['groups']):
            i=slice(j*64,(j+1)*64)
            dx=p[-1,i,1]-p0[i,1]
            d[str(g)]=dict(dy=float(dx.mean()),p95=float(np.percentile(abs(dx),95)),
                forward_projection=float((.02*fore[:,i]*np.sin(yaw[:,i])).sum(0).mean()),
                lateral_projection=float((.02*lat[:,i]*np.cos(yaw[:,i])).sum(0).mean()),
                signed_lateral_speed=float(lat[:,i].mean()))
        return d

def train(name,seed):
    gate=qualification()
    import torch
    from torch import nn
    from torch.distributions import Normal
    from p02x.gpu import inputs,make,mw,wp,XML
    torch.set_num_threads(1)
    cfg=read(PLAN/'rigid.json');spec=dict(worlds=512,seed=seed,updates=512,save_every=64)
    check(os.getenv('W61_SLOTS') and name in ('speed','straight') and seed in SEEDS,'registered lease')
    check(sha(XML)==cfg['xml_sha256'],'robot changed')
    base=output(name,seed);base.mkdir(exist_ok=False,parents=True)
    n=spec['worlds'];T=cfg['rollout'];epochs=cfg['epochs'];limit=spec['updates']
    torch.manual_seed(spec['seed'])
    torch.cuda.manual_seed_all(spec['seed']);torch.cuda.set_device(0)
    wp.init();wp.set_device('cuda:0')
    # The CUDA default stream has handle zero and cannot be captured by Warp.
    shared=wp.get_stream()
    torch.cuda.set_stream(wp.stream_to_torch(shared))
    initial,u=inputs()
    m,model,d,feet,h,prev,reaction,reset=make(n,initial)
    check(m.opt.timestep==.0002 and np.all(m.jnt_qposadr[m.actuator_trnid[:,0]]==np.arange(7,19))
           and np.allclose(m.actuator_gainprm[:,0],60) and np.allclose(m.actuator_biasprm[:,2],-5),'PD and order')
    device='cuda'
    def tensor(a):return torch.as_tensor(a,device=device,dtype=torch.float32)
    q,v,ctrl=[wp.to_torch(a) for a in (d.qpos,d.qvel,d.ctrl)]
    neutral=tensor(initial[7:19]);lower,upper=tensor(m.actuator_ctrlrange.T)
    lowj,highj=tensor(m.jnt_range[m.actuator_trnid[:,0]].T)
    q0=tensor(initial[:19]);v0=tensor(initial[19:])
    scale=tensor(cfg["action_scale"])
    obs_dim=43
    def network(out):
        net=nn.Sequential(nn.Linear(obs_dim,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,out)).cuda()
        nn.init.orthogonal_(net[-1].weight,gain=.01 if out==12 else 1.)
        nn.init.zeros_(net[-1].bias)
        return net
    actor,critic=network(12),network(1)
    logstd=nn.Parameter(torch.full((12,),-.9,device=device))
    params=[*actor.parameters(),*critic.parameters(),logstd]
    opt=torch.optim.Adam(params,lr=cfg['lr'],eps=1.e-5)
    restored=None
    first_step=0
    start_weights=actor[-1].weight.detach().clone()
    command=torch.empty(n,1,device=device).uniform_(.12,.25)
    phase=torch.rand(n,1,device=device)*6.2831853
    tick=torch.zeros(n,dtype=torch.long,device=device)
    last=torch.zeros(n,12,device=device)
    gyro_z=torch.zeros((n,1),device=device)
    check(not opt.state and seed in SEEDS, 'independent Adam')
    put(base/'initial.json',dict(at=now(),source=head(),pid=os.getpid(),slots=os.environ['W61_SLOTS'],
        seed=seed,arm=name,params=digest_tensors(params),command=digest_tensors([command]),
        phase=digest_tensors([phase]),cuda_state=digest_tensors([torch.cuda.get_rng_state()]),
        optimizer_initial_entries=len(opt.state),worlds=n,source_base='c48eac517843',
        original_sha256='cb7985bcf8bdbd3760906b84abfb767a0880c963ad86f967f26a4f0865277a56',**FLAGS))
    def observe():
        return observation(q[:,7:]-neutral,v[:,6:],v[:,3:6],last,command,phase,gyro_z)
    check(observe().shape[-1]==obs_dim,'observation contract')
    def substep():mw.step(model,d)
    check(wp.get_stream().cuda_stream!=0 and wp.get_stream().cuda_stream==torch.cuda.current_stream().cuda_stream,'capturable shared stream')
    substep();wp.synchronize()
    with wp.ScopedCapture() as cap:
        for _ in range(10):substep()
    graph=cap.graph
    reset();wp.synchronize()
    mujoco_mask=wp.zeros(n,dtype=wp.bool)
    mask=wp.to_torch(mujoco_mask)
    # Reset only selected simulator worlds. Warm graph construction is outside measurement.
    mw.reset_data(model,d,mujoco_mask);wp.synchronize()
    def restart(done):
        mask.copy_(done)
        mw.reset_data(model,d,mujoco_mask)
        q[done]=q0;v[done]=v0
        tick[done]=0;last[done]=0.;gyro_z[done]=0.
        command[done]=torch.empty_like(command).uniform_(.12,.25)[done]
        phase[done]=torch.rand_like(phase)[done]*6.2831853
    def value(o):return critic(o).flatten()
    def policy(o):return Normal(actor(o),logstd.exp(),validate_args=False)
    def save_checkpoint(epoch):
        tmp=base/'pending.pt'
        torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),logstd=logstd.detach(),
            optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            updates=epoch,seed=spec['seed'],source=head(),cfg_sha256=sha(PLAN/'rigid.json'),driver=sha(Path(__file__)),name=name,
            rollout_boundary='new independent environments on restoration',observations=obs_dim),tmp)
        path=base/f'update-{epoch:06d}.pt';tmp.replace(path)
        a=torch.load(path,weights_only=True,map_location='cpu')
        check(a['updates']==epoch and torch.equal(a['actor']['4.weight'],actor[-1].weight.detach().cpu()),'saved actor')
        return dict(name=path.name,sha256=sha(path),bytes=path.stat().st_size)
    started=time.perf_counter()
    spec_id=hashlib.sha256(json.dumps([cfg,name,seed,spec,head()],sort_keys=True).encode()).hexdigest()
    put(base/'start.json',dict(at=now(),physical_id=spec_id,source=head(),name=name,n=n,updates=limit,
          command='python -B -m p03.e08 '+name+' '+str(seed),spec=spec,gate=gate,**FLAGS))
    total_falls=total_full=total_limits=0
    def hashes():
        return dict(qv=digest_tensors([q,v]),command=digest_tensors([command]),phase=digest_tensors([phase]))
    put(base/'pre-rollout.json',hashes())
    for update in range(1,limit+1):
        before=time.perf_counter();rows=[]
        with torch.no_grad():
            for j in range(T):
                o=observe();pi=policy(o);raw=pi.sample();a=raw.tanh()
                target=(neutral+scale*a).clamp(lower,upper)
                if update==1 and j==0:
                    put(base/'first.json',dict(obs=digest_tensors([o]),raw=digest_tensors([raw]),target=digest_tensors([target])))
                # A decision lasts 20 ms. The native PD and physical limits are active every substep.
                ctrl.copy_(target)
                for k in range(10):wp.capture_launch(graph)
                gyro_z.add_(.02*v[:,5:6]);tick.add_(1);phase.add_(.02*2.0*torch.pi*2.4)
                upright=1.-2.*(q[:,4].square()+q[:,5].square())
                fallen=(q[:,2]<.12)|(upright<.36)
                joint_bad=((q[:,7:]<lowj)|(q[:,7:]>highj)).any(1)
                terminal=fallen|joint_bad
                boundary=tick>=cfg['episode_decisions']
                done=terminal|boundary
                speed=v[:,0].clone()
                rew=(1.8*torch.exp(-24*(speed-command[:,0]).square())+.6*upright
                     -.25*v[:,1].square()-.02*v[:,3:6].square().sum(1)
                     -20*(q[:,2]-.29).square()-.008*(last-a).square().sum(1)
                     -.0003*v[:,6:].square().sum(1)-5.*terminal.float())
                lateral=v[:,1].clone()
                side=(q[:,1]-q0[1]).clone()
                # True body motion is available for reward and scoring only.
                if name=='straight':
                    rew=rew-0.55*(1-torch.exp(-42*lateral.square()))-0.3*(1-torch.exp(-10*side.square()))
                last.copy_(a)
                boot=value(observe())
                rows.append((o,raw,pi.log_prob(raw).sum(1),value(o),rew,terminal,done,boot,speed,
                             (speed-command[:,0]).abs(),fallen,joint_bad,boundary&~terminal,lateral,side))
                if done.any():restart(done)
            adv=torch.zeros(n,device=device);returns=[]
            for o,a,lp,old,reward,term,done,boot,*_ in reversed(rows):
                adv=reward+.99*boot*(~term)-old+.99*.95*adv*(~done)
                returns.append(adv+old)
            target_value=torch.cat(returns[::-1])
            o,a,lp,old,reward,term,done,_,speed,err,falls,viol,full,vy,dy=map(torch.cat,zip(*rows))
            adv=target_value-old
            adv=(adv-adv.mean())/(adv.std()+1.e-8)
            check(torch.isfinite(o).all() and torch.isfinite(target_value).all(),'nonfinite native sample')
        for epoch in range(epochs):
            for ids in torch.randperm(len(o),device=device).split(cfg['minibatch']):
                pi=policy(o[ids]);ratio=(pi.log_prob(a[ids]).sum(1)-lp[ids]).exp()
                policy_loss=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                value_loss=(value(o[ids])-target_value[ids]).square().mean()
                loss=policy_loss+.5*value_loss-.002*pi.entropy().sum(1).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        wp.synchronize();torch.cuda.synchronize()
        total_falls+=int(falls.sum());total_full+=int(full.sum());total_limits+=int(viol.sum())
        elapsed=time.perf_counter()-started
        row=dict(update=update,at=now(),source=head(),physical_id=spec_id,policy_decisions=n*T*update,
             feedback_steps=n*T*10*update,physics_steps=n*T*100*update,elapsed_s=elapsed,
             decisions_s=n*T*update/elapsed,last_update_s=time.perf_counter()-before,
             mean_reward=float(reward.mean()),mean_vx=float(speed.mean()),mean_vy=float(vy.mean()),abs_vy=float(vy.abs().mean()),abs_dy=float(dy.abs().mean()),speed_mae=float(err.mean()),
             falls=int(falls.sum()),joint_limit_events=int(viol.sum()),full_episodes=int(full.sum()),
             total_full=total_full,total_falls=total_falls,total_joint_limit_events=total_limits,
             actor_delta=float((actor[-1].weight-start_weights).norm().detach()),grad_norm=float(norm),
             actor_loss=float(policy_loss.detach()),critic_loss=float(value_loss.detach()),
             torch_peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if update==1 or update%64==0: row.update(optimizer_steps=int(opt.state[params[0]]['step']),context=hashes())
        if update==1 or update%spec['save_every']==0 or update==limit:row['checkpoint']=save_checkpoint(update)
        with (base/'progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        put(base/'live.json',row);print(json.dumps(row,allow_nan=False),flush=True)
    result=dict(ok=True,training_complete=bool(row['actor_delta']>0 and (total_full>0)),
        passed=False,restored_from=restored,optimizer_start=first_step,optimizer_end=int(opt.state[params[0]]['step']),
        scope='PPO engineering baseline on rigid Go2, no material action-value claim',**row,**FLAGS)
    put(base/'receipt.json',result)
    return result
def evaluate(name,seed_number,rec,*,early_path=None,early_out=None):
    import torch
    from torch import nn
    from p02x.gpu import inputs,make,wp,mw,XML
    cfg=read(PLAN/'rigid.json')
    plan=read(PLAN/'evaluation-repair.json')
    expected=128 if early_path is not None else 512
    base=early_path if early_path is not None else output(name,seed_number)
    path=base/rec['checkpoint']['name']
    check(rec['update']==expected and sha(path)==rec['checkpoint']['sha256'],'frozen actor')
    check(sha(XML)==cfg['xml_sha256'] and os.getenv('W61_SLOTS'),'environment')
    torch.set_num_threads(1);wp.init();wp.set_device('cuda:0')
    stream=wp.get_stream();torch.cuda.set_stream(wp.stream_to_torch(stream))
    torch.manual_seed(plan['seed']);rng=np.random.default_rng(plan['seed'])
    groups=plan['groups'];n=plan['matched_per_group'];N=n*len(groups);steps=cfg['episode_decisions']
    seed,_=inputs()
    m,model,d,feet,h,prev,reaction,reset=make(N,seed)
    T=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
    q,v,u=[wp.to_torch(z) for z in (d.qpos,d.qvel,d.ctrl)]
    net=nn.Sequential(nn.Linear(43,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,12)).cuda()
    saved=torch.load(path,map_location='cpu',weights_only=True)
    check(saved['source']==rec['source'] and saved['updates']==expected and saved['name']==name and saved['seed']==seed_number,'checkpoint identity')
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
    out=early_out if early_out is not None else base/'evaluation'
    out.mkdir(parents=True,exist_ok=False)
    put(out/'issued.json',dict(source=head(),checkpoint=sha(path),at=now(),N=N,groups=groups,**FLAGS))
    gyro_z=torch.zeros((N,1),device="cuda")
    initial=q.clone();last=torch.zeros((N,12),device='cuda')
    pose=torch.empty((steps,N,19),device='cuda');vel=torch.empty((steps,N,18),device='cuda')
    ctrl=torch.empty((steps,N,12),device='cuda')
    first=torch.full((N,),steps,dtype=torch.long,device='cuda')
    why=torch.zeros(N,dtype=torch.int32,device='cuda')
    tm=time.perf_counter()
    with torch.no_grad():
        for j in range(steps):
            obs=observation(q[:,7:]-neutral,v[:,6:],v[:,3:6],last,commands[j,:,None],phase,gyro_z)
            last=net(obs).tanh();u.copy_((neutral+scale*last).clamp(lower,upper))
            for _ in range(10):wp.capture_launch(cap.graph)
            gyro_z.add_(.02*v[:,5:6])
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
                lateral_signed_m=float(np.mean(pose[-1,done,1]-initial[done,1])),lateral_p95_m=float(np.percentile(dy,95)),median_world_mae_m_s=float(np.median(err.mean(0))))
        summary[g]=stats
    return dict(ok=True,checkpoint=sha(path),policy='mean action with tanh; encoders, gyro and integrated gyro-z, previous action, command and phase',
       requested=N,completed=int(np.sum(first==steps)),horizon_s=12,updates=0,physics_steps=int(np.minimum(first+1,steps).sum())*100,
       simulated_steps_including_excluded_tail=N*steps*100,summary=summary,wall_s=elapsed,artifact_sha256=sha(arrays),
       scope='rigid speed tracking only; independent phase and command generator, matched perturbations; no material or route qualification')

if __name__=='__main__':
    name=sys.argv[1]; seed=int(sys.argv[2])
    check(seed in SEEDS and os.environ.get('CODEX_HOOK')=='0','registered seed and environment')
    d=old_drift()
    result=train(name,seed)
    base=output(name,seed)
    put(base/'old-drift.json',d)
    # Every finite checkpoint gets the same evaluation, including negative arms.
    check(result['ok'] and result['optimizer_end']==16384,'optimizer steps')
    assessment=evaluate(name,seed,result)
    put(base/'assessment.json',dict(assessment,source=head(),seed=seed,name=name,passed=False,**FLAGS))
    print(json.dumps(assessment,allow_nan=False))
