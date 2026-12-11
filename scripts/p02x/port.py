"""Exact W63 actuator limits. Inspect the immutable E300 interruption and derive
inward nominal QP bounds for a separate candidate without relaxing the final port.
"""
from pathlib import Path
import json
import numpy as np
from .resident import ROOT,read
from .ladder import sha
from .storage import check

def inward_torque(q,v,u,limit,b):
    # mapped = q + (tau + 5 v)/60, issued = mapped - b.
    # Intersect the two actuator boxes before inversion. Accumulate floating
    # error on the operation scale and reserve it on the feasible side only.
    lo,hi=u.T
    scale=np.maximum(abs(lo),abs(hi))+abs(q)+abs(b)+abs(5*v/60.)
    radius=64*np.finfo(np.float64).eps*scale
    lower=np.maximum(limit[:,0],60*(lo+np.maximum(b,0)+radius-q)-5*v)
    upper=np.minimum(limit[:,1],60*(hi+np.minimum(b,0)-radius-q)-5*v)
    check(np.all(lower<=upper),'no feasible input interval')
    return lower,upper

def inspect():
    import mujoco
    root=ROOT.parent/'MCP-RL-p02x-a6abc1fd87f6'
    p=root/'work/w63/jobs/p02x-delay-bias-a-e300/receipt.json'
    check(sha(p)=='f601c2eee44dd1337e761b9cef790881f183a4665169a5d8a32630507ad47b14','unchanged E300')
    r=read(p);raw=Path(r['raw'])
    check(r['stage_status']=='technical_interruption' and not r['passed'] and
          sha(r['native_result'])==r['native_sha256'],'interruption binding')
    m=mujoco.MjModel.from_binary_path(str(raw/'model.mjb'))
    rec=raw/'w55-f'
    witness=rec/'rejected-bias-command.npz'
    with np.load(witness) as z:
        u=z['issued'];limits=z['input_box'];b=z['bias_estimate'];t=float(z['time_s'])
    excess=np.maximum(limits[:,0]-u,u-limits[:,1]);i=int(np.argmax(excess))
    rows=bad=0
    for path in sorted(rec.glob('control-*.npz')):
        with np.load(path) as z:
            tau=z['tau_start'];q=z['q_joint'];v=z['v_joint'];bhat=b
            check(np.array_equal(q+(tau+5*v)/60.,z['mapped_u']),'PD conversion')
            lower,upper=inward_torque(q,v,limits,m.actuator_forcerange,bhat)
            for bound in (lower,upper):
                mapped=q+(bound+5*v)/60.
                check(np.all((mapped>=limits[:,0])&(mapped<=limits[:,1])&
                      (mapped-bhat>=limits[:,0])&(mapped-bhat<=limits[:,1])),'candidate endpoint')
            rows+=len(q)
            bad+=int(np.any((tau<lower)|(tau>upper),axis=1).sum())
            if abs(z['time'][-1]-t)<1e-8:
                final=dict(torque_Nm=float(tau[-1,i]),original_upper_Nm=float(z['torque_upper'][-1,i]),
                   candidate_upper_Nm=float(upper[-1,i]),primal=float(z['solver_primal_residual'][-1]),
                   solver_status=int(z['solver_status'][-1]))
    return dict(ok=True,passed=False,old_identity=r['case_key'],witness_sha256=sha(witness),physical_steps=r['physics_steps'],
                completed_round_trips=read(Path(r['native_result']))['completed_round_trips'],
                at_s=t,actuator=m.actuator(i).name,index=i,issued_rad=float(u[i]),upper_rad=float(limits[i,1]),
                estimated_bias_rad=float(b[i]),over_rad=float(excess[i]),ulps=float(excess[i]/np.spacing(abs(limits[i,1]))),
                audited_ticks=rows,proposed_interval_outside_ticks=bad,**final,old_E600_allowed=False,
                scope='fixed final estimated bias on archived QP states, no new simulation or control qualification')
if __name__=='__main__':print(json.dumps(inspect(),allow_nan=False))
