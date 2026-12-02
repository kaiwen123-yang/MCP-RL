"""Paired reward update at real development events and split-observer diagnosis on a measured prefix."""
import copy
import hashlib
import json
import subprocess
import numpy as np
import torch

from s1_w59_learning import original_reward
from w62.learning.update import update
from w63.ab_material import CausalMaterialBelief
from w63.ab_physics import acquire,run_one
from w63.ef_cost import JOBS,ROOT,write
from w63.ef_learning import compact,rng
from w63.ef_policy import SamplingPolicy,checkpoint

class DevelopmentPolicy(SamplingPolicy):
    def observe(self,c):
        super().observe(c)
        self.latest['original']=self.world.joint.snapshot(c['t'],self.world.mission).tolist()
    def close(self,terminal,success,sv):
        if self.pending is not None and self.latest['t']>self.pending[1]['t']:
            row,old=self.pending
            row['old_reward'],row['old_terms']=original_reward(np.array(old['original']),np.array(self.latest['original']),
              terminal and bool(self.world.stop in ('physical_material_domain_exit','physical_fall/nonfoot')))
        super().close(terminal,success,sv)

def reward(job,case):
    path=JOBS/job;case_index='AB'.index(case);seed=6301
    actor,critic,_,_=checkpoint(seed,'PPO')
    w=acquire(path/'support',case,630801,63091)
    policy=DevelopmentPolicy(actor,critic,rng(63,seed,case_index,11),job)
    result=run_one(w,path/'query',policy)
    write(path/'closed-development-events.json',policy.rows)
    return reanalyze(path,case,result,w.joint.physics_steps,policy.rows)

def settlement(job,case):
    from w63.ef_recovery import observation,settle_observation
    src=JOBS/('E-reward-development-'+case)
    result=json.loads((src/'query/result.json').read_text())
    rows=json.loads((src/'closed-development-events.json').read_text())
    recovered=observation(src/'support',src/'query',result)
    settle_observation(rows,recovered)
    write(JOBS/job/'measured-recovery.json',recovered)
    return dict(reanalyze(JOBS/job,case,result,0,rows),source=str(src),new_robot_physics_steps=0,
                measured_recovery=recovered,physical_queries_reused=1)

def reanalyze(path,case,result,support_steps,rows):
    seed=6301
    evidence=[]
    if len(rows)>=2 and result['reason']!='technical_interruption':
        obs=torch.tensor([r['obs'] for r in rows])
        for variant in ('original','new','new_plus_entropy'):
            stream=copy.deepcopy(rows)
            for row in stream:
                row['reward']=row['old_reward'] if variant=='original' else sum(row['physical_reward_terms'].values())+(row['entropy_return'] if variant=='new_plus_entropy' else 0.)
            a,c,oa,oc=checkpoint(seed,'PPO')
            with torch.no_grad():before=a(obs)[0].exp()
            info=update(a,c,oa,oc,[stream],'PPO',rng(63,seed,2),rng(63,seed,3))
            with torch.no_grad():after=a(obs)[0].exp()
            evidence.append(dict(variant=variant,real_development_transitions=len(stream),
                mean_reward=float(np.mean([r['reward'] for r in stream])),
                probability_change_abs_mean=float((after-before).abs().mean()),optimizer=info))
            torch.save(dict(actor=a.state_dict(),critic=c.state_dict()),path/(variant+'.pt'))
    return dict(status='complete' if evidence else 'no_development_update',case=case,observed=compact(result),
                acquisition_steps=round(result['query_start_s']/.0002),query_steps=result['query_steps'],updates=evidence,
                real_development_events=len(rows),formal_used=0,
                interpretation='Same first frozen actor and physical events. Compare optimizer responses only; no return improvement inferred.')

def scope(job,case):
    source=None
    native_files=('ab_target.py','ab_physics.py')
    current=[(ROOT/'scripts/w63'/n).read_bytes() for n in native_files]
    for ready in sorted(JOBS.glob('w63-b-*/support/registration.json')):
        reg=json.loads(ready.read_text())
        identity=reg['initialization']
        if (identity['case'],identity['specimen'],reg['seed'])!=(case,630801,63091):continue
        if identity['controller'][:4]!=['W62MotionControl','OptionControl','FootprintB0','CommonForceControl']:continue
        source_files=[subprocess.check_output(['git','-C',str(ROOT),'show',f'{identity["code"]}:scripts/w63/{n}']) for n in native_files]
        if source_files==current:
            source=ready.parent
            break
    steps=0
    if source is None:
        source=JOBS/job/'support'
        world=acquire(source,case,630801,63091)
        steps=int(world.joint.physics_steps)
    src=source
    reg=json.loads((src/'registration.json').read_text())
    with np.load(src/'support.npz') as data:
        rows=[{k:data[k][i] for k in data} for i in range(len(data['time']))]
    target=reg['observed_footprint'];out={}
    for v in ('shared','private_per_foot','reset','age_only'):
        bank=CausalMaterialBelief.from_support(rows,visibility=v,theta=np.zeros(6),target=target)
        xy=target['xy'] if target else rows[-1]['xy'][3]
        view=bank.response(xy,.0006,.06,3,at=bank.time+.15)
        out[v]=dict(view=view,cache_cell_counts=[len(b.cells) for b in bank.banks],
                    parameter_sha256=[hashlib.sha256(b.c.tobytes()).hexdigest() for b in bank.banks],fit=bank.meta)
    return dict(status='complete',case=case,target=target,source_missing=target is None,prefix_sha256=reg['parent_support_sha256'],
                source_path=str(src),visible_response=out,formal_used=0,robot_physics_steps=steps,
                acquisition_steps=steps,physical_queries=0,formal_queries=0,observed_registration_hz=5000,
                original_prefix_reused=steps==0,source_code=reg['initialization']['code'],
                source_material=630801,initial_seed=63091)
