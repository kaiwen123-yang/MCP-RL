"""One prospective B, C, A×C or B×D comparison on full source-release-reload physics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from w62.motion.world import PROTOCOL,make_world,read,run_query,run_support,save

W61=Path('/root/autodl-tmp/MCP-RL-w61-gait/results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/gait')
MAT=Path('/root/autodl-tmp/MCP-RL-w61-material/work/w61/material/weights.pt')


def execute(a):
    protocol=read(PROTOCOL)
    if getattr(a,'heldout',False):
        from w62.motion.world import heldout_protocol
        protocol,a.specimen=heldout_protocol(a.case)
    cfg={}
    spec=read(ROOT/'experiments/terrain_memory/w62/motion/methods-v1.json')
    if a.lane=='b':
        from w62.motion.orbits import FootprintOrbit
        if a.method=='b1_material':
            from w62.motion.material_orbit import MaterialOrbit
            mixins=[MaterialOrbit]
            cfg['visibility']=a.visibility
        else:
            mixins=[FootprintOrbit]
        cfg['gait']=a.method
        if a.method in ('w61_decoder','cpg_style'):
            kind='orbit-decoder-v1' if a.method=='w61_decoder' else 'style-cpg-v1'
            weights=W61/kind/'seed-6112.json'
            cfg['gait_weights']=str(weights)
            cfg['gait_model_sha256']=hashlib.sha256(weights.read_bytes()).hexdigest()
    else:
        from w62.motion.planner import ExecutionMPC
        mixins=[ExecutionMPC]
    if a.d!='base':
        from w62_task_dynamics import TaskDynamics
        mixins.append(TaskDynamics);cfg['d_method']=a.d
    protocol['controller_settings']=cfg
    out=a.out.resolve()
    world=make_world(out/'support',a.case,a.specimen,protocol,mixins)
    rows=run_support(world)
    if world.stop:
        res=dict(**world.identity,reason=world.stop,error=world.error,query_started=False,
                 query_steps=0,physical_support_steps=world.joint.physics_steps)
    else:
        if a.lane=='c':
            from w62.material.belief import SpectrumPrior, fit, replay
            prior=SpectrumPrior(MAT,6111)
            frame=[dict(r,dt=.008) for r in rows[3::4]]
            if a.a_method=='frozen':
                import numpy as np
                *_,bank=replay(prior.normal_spectrum(np.zeros(3)),prior.tau,frame)
                fit_result={'method':'frozen'}
            else:
                method='spectrum_nnls' if a.a_method=='nnls' else 'response'
                bank,fit_result=fit(prior,frame,method=method,steps=2)
            if a.visibility=='private':
                from w62.motion.leg_memory import PrivateHistories
                own=PrivateHistories(bank.c,bank.tau)
                for r in frame:own.observe(r)
                world.ctl.c_private=own
            import jax
            world.ctl.c_mode=a.method;world.ctl.c_budget=a.budget;world.ctl.c_bank=bank;world.ctl.c_history=a.visibility
            save(out/'planner-install.json',dict(A=fit_result,weights_sha256=hashlib.sha256(MAT.read_bytes()).hexdigest(),
                devices=[str(device) for device in jax.devices()],backend=jax.default_backend(),mode=a.method,
                candidate_budget=spec['candidate_budget'],clock_budget=spec['clock_budget']))
        res=run_query(world,out/'query',history=a.gap)
        if a.lane=='b':
            save(out/'query'/'orbit-feedback.json',world.ctl.reach_records)
        else:
            calls=world.ctl.c_calls
            res['candidate_decisions']=len(calls)
            res['evaluated_candidates']=sum(x['candidates'] for x in calls)
            res['foreign_visible_queries']=sum(x.get('foreign_area_in_sole_units',0)>0 for x in calls)
            res['actual_winner_mode_counts']={str(m):sum(x['mode']==m for x in calls) for m in range(3)}
    res['registered_method']=dict(lane=a.lane,method=a.method,visibility=a.visibility,budget=a.budget,
                                  a_method=a.a_method,d=a.d,gap=a.gap,case=a.case,specimen=a.specimen)
    save(out/'outcome.json',res)
    print(res['reason'],res['query_steps'],res.get('candidate_decisions'),flush=True)
    if res.get('error'):print(res['error'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path);p.add_argument('--case',choices=['A','B'],required=True)
    p.add_argument('--lane',choices=['b','c'],required=True);p.add_argument('--method',required=True)
    p.add_argument('--heldout',action='store_true')
    p.add_argument('--gap',choices=['short','recovered'],default='short');p.add_argument('--specimen',type=int)
    p.add_argument('--budget',choices=['candidate','clock'],default='candidate')
    p.add_argument('--visibility',choices=['shared','private','reset'],default='shared')
    p.add_argument('--a-method',choices=['frozen','response','nnls'],default='response')
    p.add_argument('--d',choices=['base','geometry_phase'],default='base')
    a=p.parse_args()
    try:
        execute(a)
    except Exception:
        a.out.mkdir(exist_ok=True,parents=True)
        save(a.out/'execution-error.json',dict(error=traceback.format_exc(),command=sys.argv))
        raise
