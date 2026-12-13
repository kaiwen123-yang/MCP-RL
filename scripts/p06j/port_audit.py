"""D57 offline verification on the sealed panel and its actual actuator telemetry."""
from pathlib import Path
import numpy as np
import json,mujoco,math
from p04.native_review import read,packet,sha,check
from p04 import xdr_world
from p06j.audit import readback,compare
from p06j.continuation import assignment,OLD_ROOT,SEAL
from p06j.strict import violation

def audit(i,label):
    d=OLD_ROOT/'work/p04'/f'P04-dev-J6-panel-{i:02d}';f=d/label
    xml=Path('/root/autodl-tmp/MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12')/read(d/'support/identity.json')['reference']/'model/G1-project-go2.xml'
    check(sha(xml)==read(d/'initial.json')['xml_sha256'],'model drift')
    m=mujoco.MjModel.from_xml_path(str(xml))
    r=read(f/'result.json')
    check(r['clock_sha256']==sha(f/'signals.npz') and r['parent_sha256']==sha(d/'parent.json'),'source drift')
    with np.load(f/'signals.npz') as z:ctrl=z['applied_ctrl']
    with np.load(f/'trajectory.npz') as z:check(np.array_equal(z['control'][:len(ctrl),38:50],ctrl.astype('f4')),'trajectory')
    ts,u,q,v,tau,solver=packet(f/'w55-f','control-*.npz',['time','mapped_u','q_joint','v_joint','tau_start','solver_status'])
    act,=packet(f,'actuation-*.npz',['signal'])
    check(np.array_equal(ctrl,u[:len(ctrl)]) and np.max(np.abs(u-q-(tau+5*v)/60.))<1e-12,'mapping')
    box=m.actuator_ctrlrange
    margins=np.minimum(ctrl-box[:,0],box[:,1]-ctrl)
    check(margins.min()==r['applied_margin_rad'],'recorded minimum')
    bad=[]
    for a,b in np.argwhere(margins<0):
        lim=box[b,int(ctrl[a,b]>box[b,1])]
        observed=float(act[10*a,13+b])
        at_bound=60*(lim-q[a,b])-5*v[a,b]
        bad.append(dict(branch_tick=int(a),tick=round(ts[a]*500),release_ms=2*(round(ts[a]*500)-r['window'][1]),
          channel=int(b),name=m.actuator(int(b)).name,limited=bool(m.actuator_ctrllimited[b]),
          status=int(solver[a]),bound=lim,ctrl=ctrl[a,b],ulp_gap=abs(lim-ctrl[a,b])/math.ulp(lim),
          requested_Nm=tau[a,b],bound_Nm=at_bound,observed_Nm_f32=observed,
          first_actuation_matches_endpoint=bool(observed==np.float32(at_bound)),
          matches_unlimited_prediction=bool(observed==np.float32(tau[a,b]))))
    detected=[k for k,cmd in enumerate(ctrl) if violation(cmd,box)]
    check(detected==sorted(set(z['branch_tick'] for z in bad)),'strict rejection selector')
    return dict(label=label,parent=i,xml=sha(xml),receipt=sha(f/'result.json'),signal=r['clock_sha256'],
        commands=len(ctrl),completed=r['completed'],success=r['success'],stop=r['stop'],hard=r['hard'],margin=margins.min(),
        violations=bad,full_readback=readback(f) if i==49 else None)

def main():
    xdr_world.load_modules()
    d=OLD_ROOT/'work/p04/P04-dev-J6-panel-49'
    check(sha(d/'result.json')==SEAL,'original')
    labels=['short_brake-lf','hidden_hold-lf']
    a=[audit(i,n) for i in [49,5] for n in labels]
    check([len(v['violations']) for v in a]==[0,1,1,0],'unexpected negative margins')
    check(all(x['ulp_gap']>16 for v in a for x in v['violations']),'review FP64')
    cfg=assignment(49)
    check(cfg['planned']==10 and all(arm!='lf' for arm,cards in cfg['batches']),'only unissued arms')
    check(sum(assignment(i)['planned'] for i in [49,*range(72,80)])==136,'suffix budget')
    x=xdr_world.same_estimator(d,'lf')
    check(x['passed'],'original duration prefix')
    prior=OLD_ROOT/'work/p04/P04-dev-J6-panel-05'
    base=prior/'short_brake-lf';late=prior/'short_brake-later'
    data=read(late/'result.json')
    changed=dict(receipt=sha(late/'result.json'),readback=readback(late),prefix=compare(base,late),
       fourth_original=read(base/'result.json')['clock_audit']['fourth'],fourth_later=data['clock_audit']['fourth'],
       max_adjustment_N=max(abs(x[-1]) for x in data['late_rows']),adjustments=data['late_count'])
    print(json.dumps(dict(physical_steps_added=0,prior_49=SEAL,rows=a,short_long_49=x,short_later_05=changed,
          suffix_49=cfg['batches'],original_failure_retained=True),default=lambda x:x.tolist(),allow_nan=False))
if __name__=='__main__':main()
