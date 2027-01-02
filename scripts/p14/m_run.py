"""Separate M speed experiment: replay K entries, fresh physical handovers, and margin-only ablation."""
import numpy as np
from .common import *
from . import m_speed as sim
def baseline(out,parent):
    from . import motion
    from .i_native import Route,assess
    class Guard(Route):
        def install(self,w,p,n):
            super().install(w,p,n)
            c=w.ctl;original=c._solve
            def inner(P,q,A,lo,hi,kind,t,warm=None):
                if kind=='wbc':
                    lo=lo.copy();hi=hi.copy()
                    lo[18:30]+=.002;hi[18:30]-=.002
                return original(P,q,A,lo,hi,kind,t,warm)
            c._solve=inner
        def save(self,path):
            put(path/'route.json',dict(target=self.v,task=self.task,controller='6201_margin_only',reserve_Nm=.002))
    w,s,h=motion.acquire(out,parent,False)
    a=[]
    if w:
        for b in (2,3):
            key=f'guard{b}';d=out/('run-'+key)
            put(out/'live.json',dict(phase=key,at=now(),completed=len(a),planned=2))
            r=motion.fork_one(w,dict(s,profile='clean'),h,out,key,1 if parent%2 else -1,6000,None,Guard(sim.speeds[b],'straight',False))
            with np.load(d/'motion.npz')as z:
                check(not z['physical'][:,106:110].any()and np.array_equal(z['physical'][0,:38],sim.entry(parent,b,0)),'unpaired start')
            v=assess(d,r)
            v.update({n:r[n]for n in ('ticks','stop','success','slip_m','work_J','cross_m','ctrl_hash')})
            v.update(parent=parent,stage='inner',task=0,speed=sim.speeds[b]);a.append(v)
    return a

def fresh(out,parent,*,j8=False,o8=False,p8=False,q8=False,r9=False,t9=False):
    from . import motion
    import mujoco as mj
    def extend(fn,**changes):
        changes['PHASES']={'dev':range(14000,20000 if t9 else 19120 if r9 else 18560 if q8 else 17952 if p8 else 17440 if o8 else 16900 if j8 else 16500)}
        return motion.scoped(fn,**changes)
    spec=motion.scoped(motion.specification,scoped=extend)
    acquire=motion.scoped(motion.acquire,specification=spec)
    w,s,h=acquire(out,parent,False)
    if not w:
        put(out/'no_entry.json',h)
        return None
    flag=mj.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mj.mj_stateSize(w.model,flag))
    mj.mj_getState(w.model,w.data,state,flag)
    q0=np.r_[w.data.time,w.data.qpos,w.data.qvel]
    check(sha(w.xml)==sha(sim.xml)and not w.joint.soft.any(),'rigid handover')
    check(np.all(w.model.geom_friction[[0,26,39,52,65],0]==.5),'entry friction')
    np.savez_compressed(out/'integration.npz',state=state,q0=q0)
    return q0,state

def row(out,stage,parent,b,t,env,q0,init,key,n=6000,prm=None):
    a,log,ref=sim.episode(env,q0,sim.frozen if prm is None else prm,sim.speeds[b],t,1 if parent%2 else -1,n,init)
    stamp=out/('run-'+key)
    stamp.mkdir()
    # Always retain the full state, commands and contact traces. Time column is never used in equality.
    np.savez_compressed(stamp/'rollout.npz',state=log[:,:37],command=log[:,37:49],applied=log[:,49:61],
            request=log[:,61:73],events=log[:,73:88],forces=log[:,88:100],feet=log[:,100:112],
            checks=log[:,112:],ref=ref,initial=q0)
    a.update(stage=stage,parent=parent,speed=sim.speeds[b],task=t,key=key,n=n,
             digest=sha(stamp/'rollout.npz'),input_sha=__import__('hashlib').sha256(q0.tobytes()).hexdigest())
    put(stamp/'result.json',a)
    return a

def sim_group(out,stage,parent):
    env=sim.plant()
    trials=[]
    if stage=='fresh':
        init=fresh(out,parent)
        if not init:return []
        q0,full=init
    else:
        q0,full=sim.entry(parent),None
    # The new controller is specific to the FR/RL moving-entry phase in this protocol.
    d=sim.mj.MjData(env[0]);d.qpos[:]=q0[1:20];d.qvel[:]=q0[20:38];sim.mj.mj_forward(env[0],d)
    height=d.geom_xpos[[26,39,52,65],2]
    check(max(height[0],height[3])<min(height[1],height[2]),'unexpected entry diagonal')
    if stage in ('replay','fresh'):
        trials=[(b,t,6000,None,f'v{b}t{t}')for b in (2,3,0,1) for t in range(3)]
    if stage=='fresh':
        trials.extend((b,3,30000,None,f'long{b}')for b in (2,3))
    if stage=='ablate':
        for b in (2,3):
            for name,over in [('period',{0:.20,1:.08}),('no_capture',{4:0.,5:0.}),('no_position',{12:0.}),('nominal',{0:.16,1:.045,2:.294,3:.048})]:
                param=sim.frozen.copy()
                for i,v in over.items():param[i]=v
                trials.append((b,0,6000,param,f'{name}{b}'))
    outlist=[]
    for b,t,n,param,key in trials:
        put(out/'live.json',dict(phase=key,at=now(),completed=len(outlist),planned=len(trials)))
        if stage=='replay':
            q0=sim.entry(parent,b,t)
        armstage='long'if t==3 else stage
        v=row(out,armstage,parent,b,t,env,q0,full,key,n,param)
        print(armstage,parent,b,t,key,v['stop'],v['ticks'],v['success'],round(v['rmse'],4),flush=True)
        outlist.append(v)
    return outlist
