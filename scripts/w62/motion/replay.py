"""Matched GPU planning decisions on archived W62 measured Go2 and force data; no new physical steps."""
import argparse
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from w61.mpc.solver import search
from w62.motion.planner import ExecutionMPC
from w62.motion.world import make_world,read,save
from w62.motion.leg_memory import PrivateHistories
from w62.material.belief import SpectrumPrior,fit
from w62_material_force import published_feet
from w62_common import force_interval
from w62.motion.study import MAT


def replay(source,dest):
    world=make_world(dest/'controller','A',None,controller_mixins=(ExecutionMPC,))
    ctl=world.ctl
    observer=world.joint.observer
    with np.load(source/'support/support.npz') as z:
        inputs=[dict(dt=.008,bottom=z['bottom'][i],soft=z['soft'][i],fz=z['fz'][i],xy=z['xy'][i])
                for i in range(3,len(z['fz']),4)]
    bank,params=fit(SpectrumPrior(MAT,6111),inputs,method='spectrum_nnls',steps=2)
    private=PrivateHistories(bank.c,bank.tau)
    for r in inputs: private.observe(r)
    result=read(source/'query/result.json')
    events=read(source/'query/b0-decisions.json')
    pairs=result['history']['pairs']
    selected={}
    for what,stamp in [('release',pairs[0]['release_s']),('reload',pairs[0]['target_s']),('retrace',11.5)]:
        event=next(e for e in events if e['time_s']>=stamp)
        selected[round(event['time_s']/.002)]=(what,event)
    results=[]; histlo=6.;started=time.perf_counter()
    for part in ('support','query'):
        d=source/part
        with np.load(d/'trajectory.npz') as z: control=z['control']
        all_micro=sorted(d.glob('material-*.npz'));actuation=sorted(d.glob('actuation-*.npz'))
        control0=round(float(control[0,0])/.002)
        for m,act in zip(all_micro,actuation):
            with np.load(m) as z:foot=z['foot']
            with np.load(act) as z:signal=z['signal']
            if len(foot)!=len(signal):raise ValueError((m,act,len(foot),len(signal)))
            for i in range(0,len(foot),10):
                t=float(foot[i,0]); ti=round(t/.002)
                pos=foot[i,6:18].reshape(4,3);vel=foot[i,18:30].reshape(4,3)
                observer.observe(t,pos,vel)
                if t>=histlo and ti%4==0:
                    r=dict(dt=.008,soft=foot[i,2:6].astype(bool),bottom=pos[:,2],xy=pos[:,:2],
                           fz=signal[max(0,i-1),25:37].reshape(4,3)[:,2])
                    bank.observe(r);private.observe(r)
                if ti in selected:
                    phase,event=selected[ti]
                    c=control[ti-control0]
                    world.data.qpos[:]=c[1:20];world.data.qvel[:]=c[20:38]
                    mujoco.mj_forward(world.model,world.data)
                    ctl.current_soft=foot[i,2:6].astype(bool)
                    ctl.current_material_info={'material_observer':observer,'force_boundary_bottom':pos.copy()}
                    ctl.w62_boundary=pos.copy();ctl.w62_upper=force_interval(published_feet(observer,pos,.002))
                    mq=ctl.model_quantities(world.data);ctl.model_data_root=world.data.xpos[world.base].copy()
                    ctl.last_force=c[86:98].reshape(4,3).astype(np.float64);ctl.next_pair=np.asarray(event['pair'])
                    ctl.c_bank=bank
                    world.mission.v[:]=[.215 if event['phase']=='outbound' else -.215,0.,0.]
                    world.mission.phase=event['phase']
                    for visibility in ('shared','private','reset'):
                        ctl.c_history=visibility;ctl.c_private=private if visibility=='private' else None
                        p,info=ctl._problem(t,world.mission,mq)
                        for method in ('mppi_mean','local','hybrid'):
                            before=time.perf_counter()
                            sol=search(p,method,622691+ti,np.zeros((3,16)),candidates=8,iterations=2,mode_ids=np.arange(3))
                            results.append(dict(source_time_s=t,phase=phase,method=method,visibility=visibility,
                               candidates=sol['evaluated_candidates'],mode=int(sol['mode']),mode_costs=sol['per_mode_cost'].tolist(),
                               first_force=sol['force_reference'][0],search_s=time.perf_counter()-before,**info))
                    save(dest/'live.json',dict(completed=len(results),last_t=t,wall_s=time.perf_counter()-started))
                if ti>=max(selected) and results:
                    import jax
                    save(dest/'result.json',dict(input_path=str(source),A=params,backend=jax.default_backend(),
                        devices=[str(dev) for dev in jax.devices()],records=results,new_physics_steps=0,
                        note='Recorded physical state and measured-force causal M1 replay; fixed ±0.215 m/s command and all three topology alternatives at every origin. No post-QP closed-loop cost or physical qualification is inferred.'))
                    return
                for j in range(i,i+10):
                    observer.completed(foot[j,0],foot[j,1],foot[j,6:18].reshape(4,3),
                                       foot[j,18:30].reshape(4,3),signal[j,25:37].reshape(4,3)[:,2])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();a.dest.mkdir(parents=True,exist_ok=True)
    replay(a.source,a.dest)
