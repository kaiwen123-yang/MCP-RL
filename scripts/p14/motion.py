"""P14 MuJoCo simulation. One immutable entry per W61 owner; no stop signals."""
from __future__ import annotations
import os, sys, time, math, hashlib, random, traceback
from pathlib import Path
import numpy as np
from p07.common import read, put, check, now, sha, ROOT
from p04 import xdr_world as x
from .trajectory import route,shape
x.load_modules()
from p09.native_control import Native
from p09 import native_plan
from p09.reward import scoped
from p06j import control, strict
from p04 import closed_policy
from p03.paired_action_review import PIN
from w62.motion.world import save
from p04.native_review import packet

def specification(parent):
    key='p14-motion-%05d'%parent
    f=scoped(native_plan.config, PHASES={'dev':range(14000,16000)}, SEED=14261223,
             job=lambda *_:key, arms=lambda *_:('reference',))
    spec=f(parent,'dev')
    d=spec['domain']
    # No turn or release during acquisition. Moving prefix at the same fixed gate.
    d.update(id=key,route='forward',source_group=key,medium='rigid',
             specimen=None,material_log_multipliers=None,load_kg=0.,
             load_offset_body_m=[0.,0.,0.],hard_mu=.5,soft_mu=.5,
             phase='p14-dev',levels={'cell':parent%16,'wire':spec['profile']=='wire'})
    spec.update(route='forward',medium='rigid',specimen=None,load_kg=0.,
                load_offset_body_m=[0.,0.,0.],cards={},arms=[],batches=[],planned=0,
                protocol='P14-continuous-v1',group='P14',job=key,policy_seed=6201,
                action='Frozen 6201 with optional P14 weight scheduling, no artificial stop')
    return spec

class Motion(Native):
    pilot=None
    def _redistribute(self,forces,mq,active,required=None):
        orig=self.transfer_fraction
        p=self.pilot
        if (p is not None and self.feedback_active and self.transfer_start is not None
                and self.w62_mode in (0,2) and np.all(active)):
            sid=len(self.w62_decisions)
            s=(self.frame[0]-self.transfer_start)/.05
            z=min(1.,max(0.,s))
            check(abs(self.cfg['contact_events']['load_transfer_ramp_s']-.05)<1e-10,'ramp version')
            check(abs(orig-shape(z,.52,0.,0.))<1e-10,'original ramp mismatch')
            p.observe(self,sid,s)
            if p.arm!='shadow':
                # Zero residual deliberately keeps the original floating point value.
                if hasattr(p,'fraction'):
                    self.transfer_fraction=p.fraction(z,orig)
                elif p.a or p.b:
                    self.transfer_fraction=shape(z,p.cut/50.,p.a,p.b)
            p.history.append([self.start_tick,sid,s,orig,self.transfer_fraction,p.a,p.b])
        try:
            return super()._redistribute(forces,mq,active,required)
        finally:
            self.transfer_fraction=orig

    def record_macro_force(self,row,grf):
        super().record_macro_force(row,grf)
        p=self.pilot
        if not self.preview and hasattr(p,'wbc') and self.feedback_active:
            p.wbc(self,row)

    def end_tick(self,*args):
        super().end_tick(*args)
        if hasattr(self.pilot,'port'):
            self.pilot.port(self,*args)

class Pilot:
    def __init__(self,arm,cut=26):
        self.arm=arm
        self.cut=cut
        self.history=[]
        self.events=[]
        self.sid=None
        self.a=self.b=0.
    def observe(self,c,sid,s):
        if self.sid!=sid:
            self.sid=sid
            self.events.append(dict(order=sid,issued=c.start_tick,boundary=None))
        if self.events[-1]['boundary'] is None and s>=self.cut/50-1e-8:
            self.events[-1]['boundary']=c.start_tick

def acquire(out,parent,patch=False):
    check(all(sha(ROOT/k)==v for k,v in PIN.items()),'legacy execution source')
    check(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','missing lease')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    x.torch.set_num_threads(1)
    check(not x.torch.cuda.is_available(),'CPU leases only')
    spec=specification(parent)
    if patch:
        # 02 onward starts with all four feet on the material after the same motion gate.
        spec['medium']=spec['domain']['medium']='all_patch'
        spec['action']='PD9 paired load-transfer pilot on moving patch'
    save(out/'assignment.json',spec)
    w=x.dr.build(out,spec,Motion)
    if w.stop:
        check(w.stop in x.KNOWN,w.error)
        return None,spec,{'reason':w.stop}
    hist,counts=x.select(w,spec)
    w.flush()
    w.save_trajectory()
    if w.stop or not counts['phase']:
        check(not w.stop or w.stop in x.KNOWN,w.error)
        return None,spec,{'reason':w.stop or 'no registered entry'}
    stamp=x.p.f.native_stamp(w)
    save(out/'parent.json',dict(stamp=stamp,identity=w.identity,entry=hist[-100:],mass=w.ctl.mass,
         model_sha256=sha(w.xml),previous_events=w.ctl.w63_runner.events))
    return w,spec,stamp

def set_route(w,bend,origin):
    m=w.mission
    check(m.phase=='outbound','not moving forward')
    xy0=w.data.qpos[:2].copy()
    reference=[]
    def step(t,dt,pos,velocity,ori,omega,standing):
        j=w.ticks-origin
        check(round(t*500)==w.ticks and dt==.002,'route clock')
        v,h,r=route(.002*j,bend)
        axis=np.array([math.cos(h),math.sin(h)])
        m.v[:2]+=np.clip(v*axis-m.v[:2],-.5*dt,.5*dt)
        desired=float(np.clip(r+1.5*(h-ori[2]),-.5,.5))
        m.w[2]+=np.clip(desired-m.w[2],-dt,dt)
        m.body_target[:2]+=m.v[:2]*dt
        m.heading=h
        m.route_speed=v
        reference.append([w.ticks,*axis,v,h,r,*m.body_target[:2],*m.v[:2],m.w[2]])
        return m.body_target.copy(),h
    m.update=step
    return reference,xy0

def configure(w,spec,arm,bend,n,pilot):
    c=w.ctl
    a=w.ticks
    c.ir_forces=[];c.ir_checks=[];c.ir_edits=[];c.f03_gate=[];c.schedule=[]
    c.r2_pending=False;c.r2_blocked=False
    c.p9_setup(None)
    control.ARMS[arm]=('pd9',spec['profile'],True)
    control.configure(w,dict(spec,after_ticks=n),'moving',arm,[],a,a)
    c.impact_mode=(True,True,True)
    c.impact_edits=[]
    c.pilot=pilot
    check(c.live_permission and c.feedback_active and c.ready_mask.shape==(n,), 'entry contract')
    return set_route(w,bend,a)

def motion(w,spec,where,arm,bend,n,pilot,scene=None):
    w.branch_outputs(where)
    c=w.ctl
    t0=w.ticks; before=w.joint.physics_steps; ne=len(c.events)
    ref,xy0=configure(w,spec,arm,bend,n,pilot)
    if scene:scene.install(w,pilot,n)
    for _ in range(n):
        try:
            w.step(False)
        except Exception as exc:
            x.p.f.stop_reason(w,exc)
        if w.stop:break
    if w.stop and w.stop not in x.KNOWN|{strict.REJECT}:
        raise RuntimeError(w.error or w.stop)
    w.flush();w.save_trajectory()
    traces=np.array(w.trace,dtype=np.float64)
    steps=w.joint.physics_steps-before
    check(len(traces)>0 and n>=len(traces) and (w.stop or steps==10*n),'no tick progress')
    yn=len(traces)
    controls=traces[:,38:50]
    check(np.isfinite(traces).all() and np.all(controls>=w.model.actuator_ctrlrange[:,0])
          and np.all(controls<=w.model.actuator_ctrlrange[:,1]),'port')
    hard=x.p.f.hard_rows(where,w.model)
    check(hard['bad_ticks']==0 and hard['samples']>=yn,'hard row drift')
    if w.stop==strict.REJECT:check((where/'strict-rejection.json').is_file(),'lost prewrite record')
    ref=np.asarray(ref[:yn])
    check(len(ref)==yn and np.all(ref[:,3]>0),'command gap')
    dx=np.diff(traces[:,1:3],axis=0,prepend=xy0[None])
    ds=(ref[:,1:3]*dx).sum(1)
    target=float(sum(route(i*.002,bend)[0] for i in range(n))*.002)
    tail=min(yn,1000)
    ratio=float(ds.sum()/target)
    cross=float(np.abs(((traces[:,1:3]-ref[:,6:8])*np.stack([-ref[:,2],ref[:,1]],1)).sum(1)).max())
    final_ratio=float(ds[-tail:].sum()/(ref[-tail:,3].sum()*.002))
    lifts=[e for e in c.events[ne:] if e['kind']=='liftoff_committed']
    check(all(e.get('commit_id') and e['handover']['ready'] for e in lifts),'unbound lift')
    log=closed_policy.finish(w)
    meta=c.engine.finish(where)
    costs=np.asarray(c.costs)
    check(len(costs)==yn,'write lineage')
    outcome='terminated' if w.stop else 'complete'
    sig=hashlib.sha256(np.ascontiguousarray(traces[:,:-1]).tobytes()).hexdigest()
    full=np.asarray(costs[:,-1])/1e6
    features=np.asarray(c.outputs['median'][:yn],dtype=np.float32)
    history=np.array(pilot.history if pilot else [],float).reshape(-1,7)
    np.savez_compressed(where/'motion.npz',ref=ref,transfer=history,costs=costs,
          force_estimate=features,ready=c.ready_mask[:yn],physical=traces[:,:-1])
    save(where/'events.json',dict(lifts=lifts,contact=c.events[ne:],timing=pilot.events if pilot else []))
    if scene:scene.save(where)
    info=dict(arm=arm,status=outcome,stop=w.stop,error=w.error,entered=True,steps=steps,ticks=yn,
          clock=[t0,t0+yn],progress_m=float(ds.sum()),target_m=target,ratio=ratio,final_ratio=final_ratio,
          cross_m=cross,lifts=len(lifts),proposals=log['n'],actor=log['actor_sha256'],
          opportunities=len(pilot.events) if pilot else None,
          load_ticks=len(history),work_J=w.work_j,slip_m=w.slip_m,peak_N=w.peak_fz,
          ctrl_hash=hashlib.sha256(controls.tobytes()).hexdigest(),trace_hash=sig,
          steps_verified=steps==n*10,hard=hard,sensor=meta,latency_ms=np.quantile(full,[.5,.95,.99]),
          overtime2=int((full>2).sum()),overtime20=int((full>20).sum()),
          success=not w.stop and yn==n and ratio>=.9 and final_ratio>=.5 and cross<=.25)
    save(where/'result.json',info)
    return info

def fork_one(w,spec,stamp,out,arm,bend,n,pilot,scene=None):
    where=out/('run-'+arm)
    check(not where.exists() and x.p.f.native_stamp(w)==stamp,'changed fork origin')
    state=random.getstate()
    pid=os.fork()
    if pid==0:
        try:
            random.setstate(state)
            motion(w,spec,where,arm,bend,n,pilot,scene)
            os._exit(0)
        except BaseException:
            (out/(arm+'.error')).write_text(traceback.format_exc())
            traceback.print_exc()
            os._exit(1)
    _,status=os.waitpid(pid,0)
    check(os.waitstatus_to_exitcode(status)==0,'child failed '+arm)
    check(x.p.f.native_stamp(w)==stamp,'parent changed after fork')
    return read(where/'result.json')

def continuous(out,parent,bend,n=10000):
    w,spec,stamp=acquire(out,parent)
    if not w:
        res=dict(status='no_entry',reason=stamp['reason'],physical=0,matched=None,passed=0)
    else:
        rows=[]
        for arm in ('reference','shadow','zero'):
            put(out/'live.json',dict(phase=arm,at=now(),completed=len(rows),planned=3))
            result=fork_one(w,spec,stamp,out,arm,bend,n,None if arm=='reference' else Pilot(arm))
            print('motion',parent,bend,arm,result['ticks'],result['lifts'],result['stop'],result['ratio'],flush=True)
            rows.append(result)
        ok=len({(p['trace_hash'],p['steps'],p['stop'],p['actor'])for p in rows})==1
        res=dict(status='compared',physical=3,matched=ok,passed=sum(p['success']for p in rows),
            steps=sum(p['steps'] for p in rows),repeated=rows[-1]['opportunities']>=2,
            successful_baseline=rows[0]['success'],lifts=rows[0]['lifts'],stop=rows[0]['stop'],
            motion_digest=sha(out/'run-reference/motion.npz'),progress_m=rows[0]['progress_m'],blocked=not ok,reason=None if ok else 'zero residual divergence')
    res.update(parent=parent,bend=bend)
    put(out/'control.json',res)
    return res
