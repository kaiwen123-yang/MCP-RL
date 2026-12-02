"""Three real 350 ms responses from each of 32 predeclared causal support states.

The predictor integrates a separate nominal robot driven by a published M1 law and
observer state. Each candidate carries its own discrete option and the native
MPC/allocation/WBC/actuation path. Only the three chosen rollouts use the real plant.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import traceback

import mujoco
import numpy as np
from w62.motion.world import read,save
from w63.ab_physics import acquire,fork_query,measured,run_one
from w63.ab_material import soft_mask
from w63.cd_projection import CurrentChartProjection

METHODS=('fixed_cpu','mppi_cpu','mppi_gpu')
HORIZON=.35
TEMP=.025
STAMPS=(.02,.10,.35)
RADIUS=np.array([.022,.015])


class Fixed:
    def __init__(self,option):
        self.option=option
    def __call__(self,ctx):
        mode,hold,xy=self.option
        if not ctx['mask'][mode]:
            return (1,.05,[0.,0.]) if ctx['mask'][1] else (0,.05,[0.,0.])
        return mode,hold,xy


def physical_cost(r):
    dt=r['query_end_s']-r['query_start_s']
    return (r['absolute_work_J']/400.+r['slip_m']/.5+dt/24.-r['progress_m']/.7+
            float(bool(r.get('physical_termination') or not r.get('completed_query_window'))))


def compact_trajectory(w,start):
    from w63.cd_align import samples
    # Native root pose and foot geometry at the exact terminal configuration.
    # Kinematics on separate scratch data does not take a physics step.
    terminal=mujoco.MjData(w.model)
    terminal.qpos[:]=w.data.qpos
    mujoco.mj_kinematics(w.model,terminal)
    np.savez_compressed(w.out/'w63-response-end.npz',time=float(w.data.time),
                        body=w.data.qpos[:3],feet=terminal.geom_xpos[w.feet])
    raw=samples(w.out,start)
    exact={}
    for h,d in raw.items():
        if not {'grf_N','foot_xyz_m','held_u_rad','body_xyz_m'}.issubset(d):continue
        exact[h]=dict(time=d['pose_time_s'],force_time=d['force_post_time_s'],feet=d['foot_xyz_m'],
                      grf=d['grf_N'],command=d['held_u_rad'],body=d['body_xyz_m'])
    return exact


def causal_model_response(w,out,option,device,belief,ctx):
    pid=os.fork()
    if pid==0:
        try:
            # Publish the last completed observable 2 ms packet, then detach the predictor.
            end=float(w.data.time)
            observer=w.joint.observer
            if observer.time<end-1.e-10:
                observer.observe(end,w.joint.force_boundary_bottom,w.joint.velocity)
            # The only material initialization is this public observer clone.
            # cm/delay/future footprint truth never enters the candidate model.
            w.joint.ground=observer.ground.clone()
            w.joint.ground.prediction_steps=None
            w.joint.full_recording=False
            w.joint.ground.domain_exit=None
            w.data.qacc_warmstart[:]=0.
            w.data.qfrc_applied[:]=0.;w.data.xfrc_applied[:]=0.
            w.ctl.w63_projection_method=device
            w.ctl.w63_projection_log=[]
            w.ctl.w63_project_chart=None
            r=run_one(w,out,Fixed(option),horizon=HORIZON)
            stamps=compact_trajectory(w,end)
            adj=0.;calls=[]
            if belief is not None:
                for key,s in stamps.items():
                    for i,tip in enumerate(np.asarray(s['feet'])):
                        if not soft_mask(tip[None,:2])[0]: continue
                        depth=float(np.clip(w.model.geom_size[w.feet[i],0]-tip[2],0,.001))
                        b=belief.response(tip[:2],depth,.002,i,at=end+float(key))
                        f=float(b['force_N'])
                        if not np.isfinite(f): continue
                        load=float(s['grf'][i,2])
                        # Material compatibility of the predicted executed load at this footprint.
                        if load>1.:
                            adj+=abs(f-load)/(w.ctl.mass*9.81*len(STAMPS)*4)
                        calls.append(dict(horizon_s=float(key),leg=i,predicted_loaded=load>1.,
                                          modeled_N=f,executed_prediction_N=load,version=b.get('version')))
            score=physical_cost(r)+adj
            save(out/'model-prediction.json',dict(kind='causal_model_response',score=score,
                physical_cost_prediction=physical_cost(r),material_compatibility=adj,material_calls=calls,
                samples=stamps,steps=r['query_steps'],reason=r['reason'],error=r.get('error'),
                projection=w.ctl.w63_projection_log,option=option,
                predicted_modes=r['events'],observation_time_s=end,application_time_s=end,
                valid_until=end+.002,model_version='published-M1-execution-v1',
                first_MPC_update_at_issue=(w.ticks-round(r['query_steps']/10))%10==0,
                separately_counted_real_plant_steps=0))
            os._exit(0)
        except BaseException:
            (out.parent/(out.name+'-error.txt')).write_text(traceback.format_exc())
            os._exit(1)
    _,st=os.waitpid(pid,0)
    if os.waitstatus_to_exitcode(st): raise RuntimeError('Candidate model execution failed: '+str(out))
    return read(out/'model-prediction.json')


class PlannerPolicy:
    def __init__(self,method,seed,belief=None,*,first_only=False):
        if method not in METHODS: raise ValueError(method)
        self.method,self.seed,self.belief,self.first_only=method,int(seed),belief,first_only
        self.predictions=[];self.serial=0;self.choice=(0,.05,[0.,0.])
    def bind(self,w):
        self.w=w
        self.device='gpu' if self.method=='mppi_gpu' else 'cpu'
        w.ctl.w63_projection_method=self.device
        w.ctl.w63_projection_log=[]
        w.ctl.w63_project_chart=None
        self.next_refresh=float(w.data.time)
        self.directory=w.out/'candidate-model'
        self.directory.mkdir()
    def candidates(self,ctx):
        if self.method=='fixed_cpu' or ctx['target'] is None:
            return [(0,.05,[0.,0.])]
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.serial]))
        opts=[]
        for mode in np.flatnonzero(ctx['mask']):
            # Original zero and two symmetric continuous samples per categorical mode.
            noise=rng.uniform(-1.,1.,2)*RADIUS
            hold=.05 if mode!=2 else float(rng.uniform(.20,.80))
            for sign in (0.,-1.,1.):
                opts.append((int(mode),hold,(sign*noise).tolist()))
        return opts
    def search(self,ctx):
        self.serial+=1
        folder=self.directory/f'event-{self.serial:03d}'
        folder.mkdir()
        records=[]
        for i,option in enumerate(self.candidates(ctx)):
            record=causal_model_response(self.w,folder/f'candidate-{i:02d}',option,self.device,self.belief,ctx)
            records.append(record)
        modes=sorted(set(r['option'][0] for r in records))
        results=[]
        for mode in modes:
            rows=[r for r in records if r['option'][0]==mode]
            if len(rows)==1:
                results.append(rows[0]);continue
            costs=np.array([r['score'] for r in rows])
            weights=np.exp(-(costs-costs.min())/TEMP);weights/=weights.sum()
            offsets=np.average([r['option'][2] for r in rows],axis=0,weights=weights)
            wait=float(np.dot(weights,[r['option'][1] for r in rows]))
            option=(mode,wait,np.clip(offsets,-RADIUS,RADIUS).tolist())
            # Execute and revalidate the weighted mean only within this one contact option.
            result=causal_model_response(self.w,folder/f'mean-{mode}',option,self.device,self.belief,ctx)
            results.append(result)
        complete=[r for r in results if r['steps']==round(HORIZON/.0002) and r['error'] is None]
        nominal=next((r for r in records if r['option'][0]==0 and np.all(np.asarray(r['option'][2])==0)),None)
        if complete:
            winner=min(complete,key=lambda r:r['score'])
            disposition='best_validated_discrete_option'
        elif nominal is not None:
            # A model failure is retained; the original live CPU hard QP must validate
            # the ordinary route at the actual application state before issuing each command.
            winner=nominal;disposition='ordinary_route_revalidated_by_current_native_WBC_after_no_complete_prediction'
        else:
            raise ValueError('No registered ordinary route candidate')
        self.choice=tuple(winner['option'])
        allrows=records+[r for r in results if not any(r is c for c in records)]
        self.predictions.append(dict(t=ctx['t'],disposition=disposition,selected=self.choice,
            physical_cost_prediction=winner['physical_cost_prediction'],samples=winner['samples'],
            predicted_modes=winner['predicted_modes'],scores=[r['score'] for r in allrows],
            predicted_steps=sum(r['steps'] for r in allrows),material_calls=sum(len(r['material_calls']) for r in allrows),
            projection_solves=sum(len(r['projection']) for r in allrows)))
        self.next_refresh=ctx['t']+HORIZON
        save(folder/'decision.json',self.predictions[-1])
    def __call__(self,ctx):
        if not self.predictions:
            self.search(ctx)
        return Fixed(self.choice)(ctx)
    def observe(self,ctx):
        if self.belief is not None and self.belief.time<ctx['t']-1.e-10:
            gap=ctx['t']-self.belief.time
            self.belief.observe(dict(time=self.belief.time,dt=gap,xy=ctx['feet'][:,:2],
                bottom=ctx['feet'][:,2],fz=ctx['fz'],soft=soft_mask(ctx['feet'][:,:2])))
        if (not self.first_only and ctx['t']>=self.next_refresh-1.e-10 and
                ctx['elapsed_s']<24.-HORIZON and ctx['target'] is not None):
            self.search(ctx)
    def finish(self,result):
        out=self.w.out
        save(out/'c-projections.json',self.w.ctl.w63_projection_log)
        save(out/'c-decisions.json',self.predictions)
        result['c_prediction_steps']=sum(r['predicted_steps'] for r in self.predictions)
        result['c_predictor_qp_projections']=sum(r['projection_solves'] for r in self.predictions)
        result['c_real_qp_projections']=len(self.w.ctl.w63_projection_log)
        result['c_material_calls']=sum(r['material_calls'] for r in self.predictions)
        if self.predictions:
            a=self.predictions[0]
            result['c_expected_cost']=a['physical_cost_prediction']
            actual=compact_trajectory(self.w,result['query_start_s'])
            result['c_same_clock_errors']={h:{k:float(np.linalg.norm(np.array(p[k])-actual[h][k]))
                    for k in ('grf','feet','command','body')} for h,p in a['samples'].items() if h in actual}


def run(n):
    root=Path('work/w63/jobs')/f'c-three-actions-{n:02d}'
    root.mkdir(parents=True,exist_ok=True)
    mat=630801+n//8;case='AB'[(n//4)%2];seed=63501+n%4
    w=acquire(root/'support',case,mat,seed,mixins=(CurrentChartProjection,))
    record=dict(id=root.name,case=case,material=mat,seed=seed,source_sha256=w.prefix_sha,
                acquisition_steps=w.joint.physics_steps,baseline='W62 C0 original lower loop',branches=[],
                deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    save(root/'prefix.json',record)
    service=None
    from multiprocessing.connection import Client
    try:
        for method in METHODS:
            if method=='mppi_gpu' and not w.stop:
                ident=f'w63-c-{os.getpid()}'
                service=subprocess.Popen([sys.executable,'-m','w63.cd_projection',ident],stdout=subprocess.PIPE,text=True)
                if service.stdout.readline().strip()!='listening': raise RuntimeError('GPU projection worker unavailable')
                w.ctl.w63_gpu_address=b'\0'+ident.encode()
            r=fork_query(w,root/method,PlannerPolicy(method,seed,first_only=True),horizon=HORIZON)
            record['branches'].append(dict(method=method,query_steps=r['query_steps'],reason=r['reason'],
                physical_termination=r.get('physical_termination'),error=r.get('error'),source_missing=r['source_missing'],
                cost=physical_cost(r),predicted_cost=r.get('c_expected_cost'),same_clock_errors=r.get('c_same_clock_errors'),
                prediction_steps=r.get('c_prediction_steps',0),projection_solves=r.get('c_predictor_qp_projections',0)+r.get('c_real_qp_projections',0)))
            save(root/'running.json',record)
    finally:
        if service is not None and service.poll() is None:
            with Client(w.ctl.w63_gpu_address,family='AF_UNIX') as client:
                client.send(None)
            service.wait()
    scores=[b['cost'] for b in record['branches']]
    record.update(status='completed',query_steps=sum(b['query_steps'] for b in record['branches']),
        predictor_steps=sum(b['prediction_steps'] for b in record['branches']),
        new_qp_solves=sum(b['projection_solves'] for b in record['branches']),
        real_queries=sum(b['query_steps']>0 for b in record['branches']),
        best_observed_of_three_gap=[v-min(scores) for v in scores] if all(b['query_steps']>0 for b in record['branches']) else None)
    record['physics_steps']=record['acquisition_steps']+record['query_steps']
    save(root/'receipt.json',record)


if __name__=='__main__':
    run(int(sys.argv[1]))
