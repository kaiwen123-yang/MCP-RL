"""P08 matched rigid forks. Run only inside the frozen W61 job checkout."""
import os
import sys
import time
import traceback
from pathlib import Path
from p07.common import ROOT,W,now,put,read,complete,check,sha,revision
from p08.rigid_control import N,STEPS,REFERENCE,design,configure,correct
import numpy as np


def source(plan):
    import torch
    from p02x.rigid_train import qualification
    from p03.cmd_common import provenance,check_job
    from p04.e12_eval import schedule,NOW_HASH
    seed,panel=plan['seed'],plan['panel']
    check(qualification()['passed'],'rigid provenance')
    d,r=complete(f'P04-dev-S7-gait-coupled-{seed}')
    old,s=complete(f'P04-dev-S7-panel-coupled-{seed}-{panel}')
    path=d/'update-000512.pt'
    cases=old/'score/cases.npz'
    check(r['source']==s['source']==REFERENCE and r['seed']==s['seed']==seed and
          r['training_complete'] and r['update']==512 and r['optimizer_steps']==16384 and
          s['panel']==panel and s['files']['score/cases.npz']==sha(cases) and
          sha(path)==r['checkpoint']['sha256']==s['checkpoint'],'prior panel or checkpoint mismatch')
    state=torch.load(path,map_location='cpu',weights_only=True)
    check(state['treatment']=='coupled' and state['arm']=='keep_avg' and state['seed']==seed
          and state['update']==512 and all(v==state['source_files'][k] for k,v in
              provenance().items() if k!='source'),'training or physics mismatch')
    cfg=check_job('track',7321)
    matrix=schedule(panel)
    data=configure(plan,matrix)
    with np.load(cases) as z:
        idx=data['world'][:64]-64
        check(np.array_equal(z['world'][idx],data['world'][:64]) and
              np.array_equal(z['restart'][idx],data['restart'][:64]) and
              np.array_equal(z['stop'][idx],data['stop'][:64]),'score alignment')
        prior={k:z[k][idx] for k in ['exchange_joint','fall','dense_settled','first']}
    plan.update(checkpoint=s['checkpoint'],training_source=REFERENCE,old_cases=sha(cases),
                command_sha=s['matrix'],driver=sha(Path(__file__)),feedback='raw PPO output only',
                force_channels='per foot [Fx,Fy,Fz,sum(point*Fz) xyz,torque about world origin xyz]',
                timeline='50 Hz actions, 500 Hz endpoints, force leads by 0.2 ms. Shadow prefixes and resets zeroed in traces.npz. Use i%64 before fork. ticks zero-based.',
                mechanics='A release+1.6 to 2 s, B last 101 endpoints before release',
                controls='Privileged causal probes only. 3 low Fz points permit A2. B2 after 100 ms is a no-op.')
    if panel=='now':
        check(s['matrix']==NOW_HASH,'E09 command mismatch')
    # The actor must be initialized on the shared Warp/PyTorch stream, after Plant().
    return cfg,data,prior,state['actor'],matrix


def fork_state(sim,previous,gyro,last,phase,first,reason):
    """Nonempty state components of MJWarp get_state, plus cached qacc and controller memory."""
    from p02x.gpu import wp
    fields='time qpos qvel act history plastic qacc_warmstart ctrl qfrc_applied xfrc_applied eq_active mocap_pos mocap_quat userdata qacc tree_asleep'.split()
    state={}
    for k in fields:
        a=getattr(sim.data,k)
        if a is not None and a.size:
            state[k]=wp.to_torch(a)
    check({'time','qpos','qvel','ctrl','qacc_warmstart','qfrc_applied','xfrc_applied'}<=state.keys(),
          'incomplete simulator state')
    state.update(previous=previous,gyro=gyro,last=last,phase=phase,first=first,reason=reason)
    check(all(x.shape[0]==N for x in state.values()),'state batch shape')
    return state


def integrate(out,plan,cfg,data,weights,M,progress):
    import torch
    from p03.cmd_common import Plant,net,DT,PHASE,observation,digest
    from p08.rigid_sensor import Sensor
    sim=Plant(N,cfg)
    sim.wp=Sensor(sim)
    actor=net(12)
    actor.load_state_dict(weights)
    actor.eval()
    def ten(x,dtype=torch.float32):
        return torch.as_tensor(x,device='cuda',dtype=dtype)
    sim.reset(ten(np.ones(N),torch.bool))
    sim.v[:,1]+=ten(data['vy0'])
    q0=sim.q.clone()
    v0=sim.v.clone()
    # Reconstruct the full original matrix hash including all initial states.
    qfull=sim.q0[None].expand(N,-1).clone()
    vfull=sim.v0[None].expand(N,-1).clone()
    vfull[:,1]+=ten(M['vy0'])
    check(not M['yaw0'].any() and digest(qfull,vfull,*(M[k] for k in
          ('request','phases','omega','down_N','bias','cue')))==plan['command_sha'],'command digest')
    phase=ten(data['phases'])
    cmd=ten(np.stack((data['request'],data['omega'],data['cue']),axis=2))
    bias,down=ten(data['bias']),ten(data['down_N'])
    previous=sim.v[:,3:6].clone()
    last=torch.zeros((N,12),device='cuda')
    gyro=torch.zeros(N,device='cuda')
    first=torch.full((N,),STEPS,device='cuda',dtype=torch.long)
    reason=torch.zeros(N,device='cuda',dtype=torch.int32)
    state=fork_state(sim,previous,gyro,last,phase,first,reason)
    snapshots={k:torch.empty_like(x[:64]) for k,x in state.items()}
    arms=torch.arange(N,device='cuda')//64
    fork,stop=(ten(data[k],torch.long) for k in ('fork','stop'))
    history=torch.empty((STEPS,N,2),device='cuda')
    raw,adjusted,target=[torch.empty((STEPS,N,12),device='cuda') for _ in range(3)]
    actuation=torch.zeros((STEPS,N),device='cuda')
    differences=torch.zeros((64,2),device='cuda')
    copy_events={}
    for j in np.unique(data['fork']):
        to=ten(np.flatnonzero(data['fork']==j),torch.long)
        copy_events[j]=(to,to%64,to[:len(to)//6])
    # All worlds advance. Only the first 64 prefixes are scientific inputs.
    # At their fork the other five lanes inherit the first lane's whole state.
    checks=[]
    with torch.no_grad():
        for j in range(STEPS):
            if j in copy_events:
                to,src,base=copy_events[j]
                # Record pre-copy dispersion separately; never score a shadow prefix.
                for h,key in enumerate(('qpos','qvel')):
                    z=state[key]
                    differences[base,h]=(z[to]-z[src]).abs().reshape(6,len(base),-1).amax((0,2))
                for k,x in state.items():
                    snapshots[k][base]=x[base]
                    x[to]=x[src]
                    checks.append((x[to]==x[src]).all())
            obs=observation(sim.q[:,7:]-sim.neutral,sim.v[:,6:],.5*(sim.v[:,3:6]+previous),
                            gyro,last,cmd[j],phase,'track')
            previous.copy_(sim.v[:,3:6])
            history[j]=obs[:,[1,4]]
            a=actor(obs).tanh()
            if j in copy_events:
                checks.extend([(a[to]==a[src]).all(),(obs[to]==obs[src]).all()])
            if j>=min(copy_events):
                # Resolve the 21-tick history causally across each receiving boundary.
                ix=torch.arange(N,device='cuda')
                def past(n):
                    return history[j-n,torch.where(j-n<fork,ix%64,ix)]
                ref=(5*past(21)+past(20))/6
                z=sim.wp.check_fz[10*j-3:10*j]
                prev_force=z[-1].clone()
                if plan['family']=='A':
                    # A2 needs all 3 endpoints below 1N. A3 uses the latest endpoint.
                    swing=(arms==2)|(arms==4)
                    prev_force=torch.where(swing[:,None],z.amax(0),prev_force)
                prev_force=prev_force[torch.where(j==fork,ix%64,ix)]
                active=(j>=fork)&(first==STEPS)
                b=correct(plan['family'],actor,obs,a,sim,ref,prev_force,j-stop,active,arms)
            else:
                b=a
            raw[j]=a
            adjusted[j]=b
            desired=sim.neutral+sim.scale*a
            desired[:,::3]+=bias[j,:,None]
            _,fall,joint,bad,flags=sim.step(b,bias[j],down[j])
            target[j]=sim.u
            actuation[j]=(sim.u-desired.clamp(sim.lo,sim.hi)).abs().amax(1)
            gyro.add_(DT*(sim.v[:,5]-cmd[j,:,1]))
            phase.add_(PHASE)
            last.copy_(a)
            failed=fall|joint|bad
            new=(first==STEPS)&failed
            first[new]=j
            reason[new]=(fall.int()+2*joint.int()+4*bad.int())[new]
            if bool(failed.any()):
                sim.reset(failed)
                previous[failed]=sim.v[failed,3:6]
                gyro[failed]=0.
                last[failed]=0.
            progress['ticks']=j+1
            if (j+1)%100==0:
                put(out/'live.json',dict(phase='physics',step=j+1,at=now()))
    sim.wp.synchronize()
    check(sim.wp.count==STEPS*10 and bool(torch.stack(checks).all()),'state transfer or raw policy drift')
    err=float((sim.wp.check_fz-sim.wp.sample['wrench'][:,:,:,2]).abs().amax())
    check(err<.001,'foot force recording mismatch')
    check(not bool(actuation[:,(arms==0)|(arms==5)].any()),'replica modified')
    if plan['family']=='B' and plan['offset_ms']==100:
        check(not bool(actuation[:,arms==2].any()),'B2 backdated')
    plan.update(clone_checks=len(checks),fz_error_N=err,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    np.savez_compressed(out/'snapshots.npz',**{k:v.cpu().numpy() for k,v in snapshots.items()},
                        pre_copy_max=differences.cpu().numpy(),fork=data['fork'][:64])
    traces=dict(sim.wp.sample,warning=sim.wp.warn,raw=raw,adjusted=adjusted,ctrl=target,
                intervention_rad=actuation,first=first,reason=reason,q0=q0,v0=v0)
    result={k:x.cpu().numpy() for k,x in traces.items()}
    # Shadow prefixes are not observations. Replace them by the reference path
    # prior to scoring or saving, including first-failure handling before a fork.
    for i in range(64,N):
        t=data['fork'][i]
        for key in ('qpos','qvel','torque','wrench','warning'):
            result[key][:10*t,i]=result[key][:10*t,i%64]
        for key in ('raw','adjusted','ctrl','intervention_rad'):
            result[key][:t,i]=result[key][:t,i%64]
    return result


def run(job,block):
    plan=design(block)
    head=revision()
    check(Path(job).name==job and job.startswith('P04-dev-') and ROOT.name=='MCP-RL-p04-'+head[:12]
          and os.getenv('W61_SLOTS') and os.environ['CODEX_HOOK']=='0' and
          (W/(job+'.issued')).read_text().strip()==head,'frozen W61 job required')
    out=W/job
    out.mkdir(exist_ok=False)
    t=time.perf_counter()
    progress={'ticks':0}
    try:
        import torch
        torch.set_num_threads(1)
        from p08.rigid_score import score,archive
        cfg,data,prior,state,M=source(plan)
        put(out/'start.json',dict(plan=plan,source=head,id=job,at=now()))
        traces=integrate(out,plan,cfg,data,state,M,progress)
        put(out/'live.json',dict(phase='score',at=now()))
        archive(out,traces,data,prior)
        doc=score(out,plan,traces,data,prior)
        doc.update(status='complete',blocked=False)
    except Exception:
        doc=dict(status='technical_error',blocked=True,error=traceback.format_exc())
        print(doc['error'],flush=True)
    doc.update(id=job,source=head,at=now(),plan=plan,positions=320,physical=320 if progress['ticks']==STEPS else 0,
               replicas=64 if progress['ticks']==STEPS else 0,attempted_ticks=progress['ticks'],
               native_steps_including_shadow_and_resets=progress['ticks']*N*100,
               elapsed_s=time.perf_counter()-t,deadline=None,wall_deadline_enabled=False,
               files={f.name:sha(f) for f in out.iterdir() if f.is_file()})
    put(out/'result.json',doc)
    print(job,doc['status'],doc.get('replica_gate'),flush=True)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
