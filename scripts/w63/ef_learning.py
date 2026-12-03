"""Paired A/B real event collection; freeze and evaluate each policy without seed selection."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch

from w62.learning.update import update
from w63.ab_physics import fork_query, run_one
from w63.ef_plant import acquire
from w63.ef_generation import predecessor,checkpoint_identity
from w63.ef_cost import JOBS, write
from w63.ef_metrics import path_metrics
from w63.ef_recovery import observation,settle_observation
from w63.ef_policy import ACTIVE, SamplingPolicy, action, checkpoint

E_METHODS=('PPO','SPO','E_Fisher','E_nominal','E_exec')
TRAIN=list(range(630701,630709))
DEV=list(range(630801,630805))
HELD=list(range(630901,630913))

def tag(method,seed,v):return predecessor(f'E-train-{method}-{seed}-{v:02d}')
def rng(*ints):
    return torch.Generator().manual_seed(int(np.random.SeedSequence(ints).generate_state(1)[0]))
def seedof(*ints):return int(np.random.SeedSequence(ints).generate_state(1)[0])

def compact(r):
    return {k:r.get(k) for k in ('source_missing','query_steps','query_end_s','query_start_s','success','physical_termination',
            'reason','error','exposure','progress_m','home_error_m','absolute_work_J','slip_m','max_vertical_force_N',
            'force_tracking_MAE_N','max_measured_sinkage_m','terminal_stability_100ms','source_prefix_sha256')}

def read(p):return json.loads(Path(p).read_text())

class Override:
    def __init__(self,mode,raw):self.choice=action(mode,raw);self.first=True
    def __call__(self,ctx):
        if self.first:
            self.first=False
            return self.choice
        return (0,0.,[0.,0.])

def execution_receipts(path,result,rows):
    """Attach the actual held input, total torque, planned/observed GRF and event chart at matched clocks."""
    if not rows: return
    with np.load(path/'trajectory.npz') as archive:
        trace=archive['control']
    events=result['events']
    for row in rows:
        t0,t1=row['start_s'],row['end_s']
        physical=[e for e in events if t0-1e-7<=e['t']<t1-1e-7]
        row['actuator_events']=physical
        row['execution_samples']=[]
        targets=[(f'{ms}ms',t0+ms/1000) for ms in (20,100,350) if t0+ms/1000<=result['query_end_s']+1e-8]
        targets.append(('option_end',t1))
        targets.extend((e['event'],e['t']) for e in physical if e['event'] in ('support_commit','liftoff','touchdown'))
        for name,t in targets:
            i=int(np.abs(trace[:,0]-t).argmin())
            if abs(trace[i,0]-t)>.0021:continue
            x=trace[i]
            row['execution_samples'].append(dict(node=name,requested_s=t,recorded_s=float(x[0]),
                mapped_and_applied_position_rad=x[38:50].tolist(),measured_total_actuator_torque_Nm=x[50:62].tolist(),
                measured_feet_world_m=x[62:74].tolist(),measured_GRF_N=x[74:86].tolist(),
                WBC_GRF_N=x[86:98].tolist(),measured_contact=x[98:102].tolist(),planned_contact=x[102:106].tolist()))
        row['accepted_support_commit']=any(e['event']=='support_commit' for e in physical)
        row['source_missing']=result['source_missing']

def execution_samples(path,result):
    if result.get('physical_termination') or not result['query_steps']:
        raise ValueError(f'Incomplete executed secant in {path}: {result["reason"]}')
    with np.load(path/'trajectory.npz') as z:x=z['control']
    start=result['query_start_s']
    first=result['events'][0]
    later=[r for r in result['events'] if r['event']=='option_issued' and r['t']>first['t']+1e-7]
    if not later:raise ValueError(f'No completed first option in {path}')
    end=later[0]['t']
    nodes=[start+.020,start+.100,start+.350,end]
    idx=np.abs(x[:,0,None]-np.asarray(nodes)).argmin(0)
    if np.max(np.abs(x[idx,0]-nodes))>.0021:raise ValueError('Missing recorded feedback clock')
    # In MotionWorld the control record is t,qpos19,qvel18,ctrl12,tau12,feet12,grf12,planned12,...
    values=np.concatenate([x[idx,38:50]/.1,x[idx,86:98]/40],axis=1)/np.sqrt(4*12)
    events=[e for e in result['events'] if start-1e-7<=e['t']<=end+1e-7 and e['event'] in ('support_commit','liftoff','touchdown')]
    return values.ravel(),dict(actual_clocks=x[idx,0].tolist(),option_boundary_s=end,events=events)

def nominal(mode,raw):
    mode,wait,bias=action(mode,raw)
    delay=wait if mode==2 else (.09 if mode==1 else .07)
    velocity=(.215,.115,0.,.215)[mode]
    y=[]
    for t in (.02,.1,.35,delay+.20):
        phase=np.clip((t-delay)/.2,0.,1.)
        s=phase**3*(10-15*phase+6*phase*phase)
        y.extend([velocity/.215,delay/12.,s*bias[0]/.022,s*bias[1]/.015,float(mode==3),float(mode==2)])
    return np.asarray(y)/2

def response(w,folder,method,row,version):
    record=dict(status='complete',kind=method,obs=row['obs'],event_id=row['event_id'],modes=[],branches=[],extra_steps=0)
    for m in np.flatnonzero(row['legal']):
        coord=np.flatnonzero(ACTIVE[m])[version%int(sum(ACTIVE[m]))]
        direction=np.eye(3)[coord]
        center=np.asarray(row['oldmean'][m])*ACTIVE[m]
        values=[]
        for sign in (-1,1):
            raw=center+sign*.125*direction
            if method=='E_exec':
                path=folder/f'secant-{m}-{sign}'
                horizon=max(1.5,action(m,raw)[1]+1.5)
                rr=fork_query(w,path,Override(m,raw),horizon=horizon)
                record['extra_steps']+=rr['query_steps']
                try:vec,meta=execution_samples(path,rr)
                except ValueError as ex:
                    record.update(status='incomplete_response',reason=str(ex))
                    write(folder/'response.json',record); return record
                record['branches'].append(dict(path=str(path),mode=int(m),sign=sign,**meta))
            else:vec=nominal(m,raw)
            values.append(vec)
        record['modes'].append(dict(mode=int(m),direction=direction.tolist(),
            response_midpoint=((values[0]+values[1])/2).tolist(),response_slope=((values[1]-values[0])/.25).tolist()))
    write(folder/'response.json',record)
    return record

def collect(args):
    job,method,seed,version,case=args
    torch.set_num_threads(1)
    ck=JOBS/tag(method,seed,version-1) if version>1 else None
    actor,critic,_,_=checkpoint(seed,method,ck)
    ci='AB'.index(case); generator=rng(63,seed,version,ci,1)
    rows=[];physics=0;episodes=[];resp=None
    # Cycling all eight prescribed materials once without a single new event proves this batch has no usable stream.
    no_event=0;i=0
    while len(rows)<128 and no_event<8:
        mat=TRAIN[(version-1+i+ci)%8]
        path=JOBS/job/case/f'{i:03d}';path.mkdir(parents=True,exist_ok=False)
        scene=seedof(63,seed,version,i,ci,2)
        child=os.fork()
        if child==0:
            try:
                w=acquire(path/'support',case,mat,scene)
                if (version-1)%2==ci and method in ('E_nominal','E_exec') and resp is None and w.registry.geometry is not None and not w.stop:
                    from w63.ab_physics import Options
                    # Capture the exact first issued query event on a private fork without consuming the exploration generator.
                    ctx=Options(w,None,False).context(float(w.data.time))
                    ctx['abs_work_J']=ctx['slip_m']=ctx['progress_m']=0.
                    from w63.ef_policy import obs
                    z=obs(ctx)
                    with torch.no_grad():_,mu=actor(z[None])
                    selected=dict(legal=list(map(bool,ctx['mask'])),oldmean=mu[0].tolist(),obs=z.tolist(),
                                  event_id=f'{job}/{case}/{i:03d}/00000')
                    resp=response(w,path,method,selected,version)
                actor_session=SamplingPolicy(actor,critic,generator,f'{job}/{case}/{i:03d}')
                rr=run_one(w,path/'query',actor_session)
                if rr.get('reason')=='technical_interruption':
                    raise RuntimeError(f'{path}: {rr.get("error")}')
                recovered=observation(path/'support',path/'query',rr)
                settle_observation(actor_session.rows,recovered)
                write(path/'measured-recovery.json',recovered)
                execution_receipts(path/'query',rr,actor_session.rows)
                write(path/'events.json',actor_session.rows)
                torch.save(generator.get_state(),path/'explore-state.pt')
                os._exit(0)
            except BaseException:
                (path/'worker-error.txt').write_text(traceback.format_exc())
                os._exit(1)
        _,status=os.waitpid(child,0)
        if os.waitstatus_to_exitcode(status)!=0:raise RuntimeError(f'Physical case worker failed at {path}')
        rr=read(path/'query/result.json')
        if (path/'response.json').exists():resp=read(path/'response.json')
        generator.set_state(torch.load(path/'explore-state.pt',weights_only=True))
        fresh=read(path/'events.json')
        if resp is not None and resp['event_id'].startswith(f'{job}/{case}/{i:03d}/') and fresh:
            if not np.allclose(resp['obs'],fresh[0]['obs'],rtol=0,atol=1e-6):
                raise ValueError('Paired geometry and sampled action have different state/time')
        rows.extend(fresh[:128-len(rows)])
        exhausted = len(fresh)==0
        no_event=no_event+1 if exhausted else 0
        physics+=round(rr['query_start_s']/.0002)+rr['query_steps']
        episodes.append(dict(material=mat,scene=scene,**compact(rr),issued_closed=len(fresh)))
        write(JOBS/job/case/'live.json',dict(closed_eligible=len(rows),robot_physics_steps=physics,episodes=i+1))
        i+=1
    return rows,episodes,physics,resp

def train(job,method,seed,version):
    path=JOBS/job
    if version>1:
        parent=JOBS/tag(method,seed,version-1)
        if not (parent/'checkpoint.pt').is_file():
            return dict(status='unrun_preceding_identity',used=0,policy_updates=0)
    with ProcessPoolExecutor(2) as pool:
        out=list(pool.map(collect,[(job,method,seed,version,c) for c in 'AB']))
    streams=[x[0] for x in out];episodes=[x[1] for x in out];phy=sum(x[2] for x in out)
    resp=out[(version-1)%2][3]
    write(path/'closed-events.json',streams);write(path/'episodes.json',episodes)
    if min(map(len,streams))<128 or (method in ('E_exec','E_nominal') and (not resp or resp['status']!='complete')):
        return dict(status='blocked_no_closed_batch_or_effective_response',collected=list(map(len,streams)),used=0,
                    robot_physics_steps=phy,extra_response_physics_steps=(resp or {}).get('extra_steps',0),policy_updates=0)
    actor,critic,oa,oc=checkpoint(seed,method,JOBS/tag(method,seed,version-1) if version>1 else None)
    info=update(actor,critic,oa,oc,streams,method.replace('_','-'),rng(63,seed,version,3),rng(63,seed,version,4),resp)
    ck=dict(seed=seed,method=method,version=version,used=version*256,actor=actor.state_dict(),critic=critic.state_dict(),
            actor_optimizer=oa.state_dict(),critic_optimizer=oc.state_dict())
    write(path/'used-event-ids.json',[r['event_id'] for stream in streams for r in stream])
    ck.update(checkpoint_identity())
    torch.save(ck,path/'checkpoint.pt')
    return dict(status='complete',used=256,cumulative_head_used=version*256,robot_physics_steps=phy,
                extra_response_physics_steps=(resp or {}).get('extra_steps',0),guided_used=0,
                accepted_actor_steps=info['accepted_actor_steps'],policy_updates=1,optimizer=info)

def evaluate(job,method,seed,version,case,material,stochastic):
    ck=JOBS/tag(method,seed,version)
    if not (ck/'checkpoint.pt').is_file():return dict(status='unrun_no_checkpoint',used=0)
    actor,critic,_,_=checkpoint(seed,method,ck)
    ci='AB'.index(case);path=JOBS/job
    scene=seedof(63,material,ci,7)
    w=acquire(path/'support',case,material,scene)
    p=SamplingPolicy(actor,critic,rng(63,material,seed,ci,8),job,greedy=not stochastic,entropy=False)
    r=run_one(w,path/'query',p)
    recovered=observation(path/'support',path/'query',r);settle_observation(p.rows,recovered)
    execution_receipts(path/'query',r,p.rows);write(path/'decisions.json',p.rows)
    return dict(status='complete' if r['reason']!='technical_interruption' else 'technical_interruption',
                **compact(r),used=0,policy_updates=0,requested_actor_mode='stochastic' if stochastic else 'greedy',
                seed=seed,method=method,material=material,scene=scene,checkpoint=str(ck),
                metrics=dict(path_metrics(path/'query',r) or {},matched_load_recovery=recovered),raw=str(path/'query'),query_rng_seed=seedof(63,material,seed,ci,8))
