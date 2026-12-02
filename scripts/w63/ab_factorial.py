"""Development A x C, shared physical prefixes, frozen common execution domain."""
import sys
from pathlib import Path
import numpy as np

from w63.ab_forecast import DEV,SEEDS,STORE,Simple,fitted,support_rows,source_rows
from w62.motion.world import read,save
from w62.material.revisit_data import soft_mask


class PlanningField:
    """Same fitted model and causal observables as the registered offline comparator."""
    def __init__(self,w,method):
        rows,fitrows=support_rows(w.support_path)
        self.model,self.fit=fitted(method,fitrows)
        self.version=method+'-p1-development-decision'
        self.method=method;self.world=w;self.calls=0
        t,p,v,f=source_rows(w.support_path)
        for pos,force in zip(p[3::4],f[3::4]):
            self.model.advance(pos,.008)
            if isinstance(self.model,Simple):self.model.latest=force.copy()
        self.time=float(w.data.time);self.last_publish_time=self.time
        self.xyz=p[-1].copy()
        self.target=w.registry.public()

    def observe(self,row):
        t=float(row.get('time',self.time))+float(row['dt'])
        if t<=self.last_publish_time+.008-1e-8:return
        dt=t-self.last_publish_time
        self.xyz=np.column_stack([row['xy'],row['bottom']])
        self.model.advance(self.xyz,dt)
        if isinstance(self.model,Simple):self.model.latest=np.array(row['fz'])
        self.time=t;self.last_publish_time=t
        self.target=self.world.registry.public()

    def response(self,xy,depth_m,dt,foot,*,at=None):
        self.calls+=1
        p=self.xyz.copy();p[foot]=[*xy,-depth_m]
        horizon=max(.002,float(at-self.time) if at is not None else dt)
        if isinstance(self.model,Simple):
            release=self.target['release_s'] if self.target is not None else None
            self.model.public_release=(self.time,release,self.target) if release is not None else None
        force=self.model.value(p,horizon)[0]
        # For simple force persistence there is no identifiable free-surface estimate.
        # Use a common nominal zero feature for comparisons and disclose this to the planner.
        return dict(force_N=float(force[foot]),residual_m=0.,free_height_estimated=False,
                    cross_fraction=0.,version=self.version)


class Arm:
    def __init__(self,method,material,seed):
        self.method,self.material,self.seed=method,material,seed
    def bind(self,w):
        from w63.cd_response import PlannerPolicy
        self.belief=PlanningField(w,self.material)
        self.planner=PlannerPolicy(method=self.method,seed=self.seed,belief=self.belief)
        self.planner.bind(w)
    def __call__(self,ctx):
        return self.planner(ctx)
    def observe(self,ctx):
        if hasattr(self.planner,'observe'):self.planner.observe(ctx)
    def finish(self,result):
        if hasattr(self.planner,'finish'):self.planner.finish(result)
        result.update(material_forecast_method=self.material,material_fit=self.belief.fit,
                      planner_material_queries=result.get('c_material_calls',self.belief.calls),controller_domain='frozen C0',
                      model_scope='planner_force_only',planner=self.method)


def jobs(root):
    rows=[]
    for mat in DEV:
        for seed in SEEDS:
            for case in ('A','B'):
                name=f'p2-ac-m{mat}-s{seed}-{case}'
                rows.append(dict(id=name,lane='AC',deps=['a-robot-selector','b-registration-basis'],
                    slots=1,scratch_gib=18.,gpu_mib=0,
                    argv=[sys.executable,'-m','w63.ab_factorial',name,str(mat),str(seed),case]))
    return rows


def main(job,mat,seed,case):
    from w63.cd_response import CurrentChartProjection
    from w63.ab_physics import acquire,fork_query
    selected=read(STORE/'a-robot-selector/receipt.json')['development_selection']
    if selected is None:
        save(STORE/job/'receipt.json',dict(id=job,planned_queries=4,real_queries=0,status='not_run_no_calibrated_model',
              physics_steps=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
        return
    w=acquire(STORE/job/'support',case,mat,seed,mixins=(CurrentChartProjection,))
    receipt=dict(id=job,source=w.prefix_sha,material=mat,seed=seed,case=case,acquisition_steps=w.joint.physics_steps,queries=[])
    for a,material in [('A0','frozen_PANN'),('A1',selected)]:
        for c,planner in [('C0','fixed_cpu'),('C1','mppi_cpu')]:
            path=STORE/job/(a+c)
            r=fork_query(w,path,Arm(planner,material,seed),target='dynamic',task='choice')
            receipt['queries'].append(dict(arm=a+c,material=material,planner=planner,file=str(path/'result.json'),
                    source_missing=r['source_missing'],success=r['success'],physical_steps=r['query_steps'],
                    reason=r['reason'],consumptions=r.get('planner_material_queries',0)))
            save(STORE/job/'running.json',receipt)
    receipt.update(real_queries=sum(x['physical_steps']>0 for x in receipt['queries']),
                   physics_steps=receipt['acquisition_steps']+sum(x['physical_steps'] for x in receipt['queries']),
                   policy_updates=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    save(STORE/job/'receipt.json',receipt)


if __name__=='__main__':
    job,mat,seed,case=sys.argv[1:]
    main(job,int(mat),int(seed),case)

