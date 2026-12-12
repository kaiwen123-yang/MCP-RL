"""Run non-physics, CPU-only event tests against the original weights on D57."""
from pathlib import Path
import json, subprocess
import hashlib
here=Path(__file__).resolve().parent
code=(here.parents[3]/'scripts/p04/closed_policy.py').read_bytes()
remote="""import sys
from pathlib import Path
root=Path('/root/autodl-tmp/MCP-RL-p04-918a6c42c1f8')
sys.path[:0]=[str(root/'scripts'),str(root/'src'),str(root/'scripts/w61/learning')]
"""
remote+='\ncode_bytes='+repr(code)+'\nexec(compile(code_bytes,"closed_policy.py","exec"))\n'
remote+=r'''
"""CPU contract tests. The mock scene uses explicit synthetic fixtures; no plant or solver call."""
from types import SimpleNamespace as N
from w62.learning.session import EventSession
from p04.native_p1 import Factorial
from w63.ab_physics import OptionControl
from s1_w59_model_cells import CausalCellMap
from w62.motion.b0 import FootprintB0
from unittest.mock import patch
import io

import json
import numpy as np
from pathlib import Path

class StopBeforePlant:
    def _update_schedule(self,*args):
        return 0

class Interface(Factorial,OptionControl,StopBeforePlant):
    def __init__(self):
        self.r2_pending=True
        self.r2_blocked=False
        self.p04_protected=True
        self.ir_checks=[]
        self.w62_target_xy=None
        self.w62_decisions=[]
        self.w62_previous_mode=-1
        self.w62_mode=None
        self.w62_next_decision=0.
        self.next_pair=np.array([0,3])
        self.next_liftoff=1.05
        self.event_mode=np.array(['stance']*4)
        self.confirmed=np.ones(4,dtype=bool)
        self.load_bearing=np.array([0,1,1,0],dtype=bool)
        self.last_force=np.full((4,3),1.)
        self.transfer_fraction=0.
        self.w59_data=N(qpos=np.array([.2,0.,.3,1.]+[0.]*15),qvel=np.zeros(18),ctrl=np.zeros(12))
        self.w59_joint=N(legal_route=N(progress=.1,completed_laps=0))
        self.causal_cells=N(query=lambda *args:(np.zeros((8,4)),np.zeros(8)))
        self.walk_origin=.10
        self.cfg={'contact_events':{'load_transfer_ramp_s':.05}}
        self.timing_query_plan=lambda *args:[]
        self.plan_publication=[]
        self.engine=object()
        self.ready=True
        self.ready_mask=np.array([True])
        self.start_tick=self.origin=500
        self.outputs={'median':np.array([[12.,20.,11.,44.]])}
        self.w62_action=np.array([0.,0.,0.,.07])
        self.applied_trajectories=[]
        self.events=[]
        self.last_liftoff=.85

def trial(method,seed,source):
    c=Interface()
    r=N(pending=False,events=[],exposure_count=0)
    w=N(ctl=c,data=c.w59_data,joint=c.w59_joint)
    c.w63_runner=r
    r.w=w
    policy=install(w,seed=seed,method=method,force_mode=source)
    mission=N(phase='outbound',v=np.array([.215,0.,0.]),body_target=np.array([.3,0,.3]),route_speed=.215,lateral=0.)
    mq={'feet':np.zeros((4,3)),'foot_velocity':np.zeros((4,3))}
    grf=np.array([[1.,2.,30.],[0.,0.,40.],[0.,0.,41.],[-1.,2.,29.]])
    original=grf.copy()
    c.r2_blocked=True
    assert c.w62_decide(.998,mission,mq,grf,[1,1,1]) is None
    assert not r.events
    c.r2_blocked=False
    ref_force=grf.copy()
    if source=='median_z':ref_force[:,2]=c.outputs['median'][0]
    session=N(actor=policy.actor,last_mode=-1,last_start=None)
    expected=EventSession.state(session,c,1.,mission,mq,ref_force).numpy()
    FootprintB0._update_schedule(c,1.,w.data,mq,mission,None,None,np.ones(4,bool),grf)
    assert np.array_equal(grf,original)
    assert np.array_equal(expected,np.asarray(policy.events[0]['obs'],dtype=np.float32))
    assert c.ir_checks[0]['accepted'] and not c.r2_pending and not c.p04_protected
    assert len(c.w62_decisions)==1 and [e['event'] for e in r.events]==['option_issued','support_commit']
    assert np.array_equal(c.w62_action,policy.events[0]['action'])
    assert abs(c.next_liftoff-1.-c.w62_action[3])<1e-9 or c.w62_mode==1
    # Pending, in-flight or repeated holds cannot be installed.
    prior=c.w62_action.copy()
    FootprintB0._update_schedule(c,1.002,w.data,mq,mission,None,None,np.ones(4,bool),grf)
    assert len(c.w62_decisions)==1 and np.array_equal(c.w62_action,prior)
    assert mission.route_speed==.215 and mission.lateral==0.
    # A second decision after the first event, preserving the previous-mode input.
    c.start_tick=650; c.origin=650
    c.w62_mode=None; c.next_liftoff=1.35
    session.last_mode=c.w62_previous_mode;session.last_start=1.
    expected=EventSession.state(session,c,1.3,mission,mq,ref_force).numpy()
    FootprintB0._update_schedule(c,1.3,w.data,mq,mission,None,None,np.ones(4,bool),grf)
    assert len(c.w62_decisions)==2 and np.array_equal(expected,np.asarray(policy.events[1]['obs'],dtype=np.float32))
    # Route logging to process memory only. No writable remote file handle.
    class File(io.BytesIO):
        def __exit__(self,*args): pass
    log=File(); w.out=Path("/unwritten-test")
    def noserver(self,mode="rb",*a,**k):
        if mode=="xb" and str(self)=="/unwritten-test/policy.json": return log
        if mode=="rb" and str(self)==__file__:return io.BytesIO(code_bytes)
        raise AssertionError((self,mode))
    with patch.object(Path,"open",noserver):
        rec=finish(w)
    assert rec['log_sha256']==_sha(log.getvalue()) and rec['n']==2 and len(json.loads(log.getvalue())['events'])==2
    return dict(method=method,seed=seed,source=source,obs=policy.events[0]['obs_sha256'],
                sha=policy.meta['checkpoint_sha256'],actor=policy.meta['actor_sha256'],
                command=policy.events[0]['action'],mode=policy.events[0]['mode'])

def run_check():
    results=[trial(m,s,f) for m in METHODS for s in (6201,6202,6203) for f in ('native','median_z')]
    historical=[]
    for result in results:
        if result["source"]!="native":continue
        name=result["method"]+"-s"+str(result["seed"])
        done=sorted((FREEZE/"final-evaluation"/name).glob("*-e600-nominal-physical.json"))
        assert len(done)==2
        for f in done:
            physical=json.loads(f.read_bytes())
            x=json.loads(f.with_name(f.name.replace("-physical.json",".json")).read_bytes())["w62_frozen_actor"]
            assert physical['actor_sha256']==result['sha'] and x['actor_sha']==result['actor']
            historical.append(dict(name=name,case=physical['case'],completed_roundtrips=physical['completed_roundtrips'],
                 success=physical['success'],stage_status=physical['stage_status'],hold_events=x['hold_mode_events'],
                 observed=x['observed'],first_completion=x['first_completion_s'],proof_sha256=_sha(f.read_bytes())))
    print(json.dumps(dict(checked=len(results),new_simulation_steps=0,training_updates=0,original_runs=historical,
       adapter_sha256=_sha(code_bytes),
      scope='Synthetic controller-state interface with original EventSession.state, B0 and P04 decision gate; no physics',
      rows=results)))

run_check()
'''
cmd="export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''; exec nice -n 18 /root/autodl-tmp/MCP-RL-p04-e6b0bda33554/work/envs/d57/bin/python -B -"
x=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=remote.encode()))
assert len(x["rows"])==30 and x['adapter_sha256']==hashlib.sha256(code).hexdigest()
(here/'validation.json').write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
z=x['original_runs']
print('CPU interface',x['checked'],'original E600',sum(r['stage_status']=='passed' for r in z),
      'historical events',sum(r['observed'] for r in z),'holds',sum(r['hold_events'] for r in z),
      'adapter',x['adapter_sha256'])

