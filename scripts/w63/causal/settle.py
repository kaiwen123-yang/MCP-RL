"""Regrade the six sealed branches at the local confirmation tick, without advancing physics."""
import json
from pathlib import Path
import numpy as np
import mujoco
from w63.next.registry import ROOT,OUT,CFG,J,read,sha,now,write
from w63.repair.arrival import NEW,PRIOR,contact
from w63.repair.wbc import closing_speed,TRANSFER_S
from w63.next.execution_gate import hard_rows
from w63.next.execution_ports import chunks
from w63.repair.register import ADMISSION
from w63.next.reconcile import prove,api
from w63.ab_native import overlap,runs
from w63.ab_target import SOLE
from w62.material.revisit_data import soft_mask
from w63.next.contact_replay import native
from w63.repair.evidence import RUN_SHA

from w63.causal.confirmation import confirmed

def revisit(folder,split,r):
    # Independent raw reconstruction. Reject intervening load up to and including the confirmation sample.
    t,x,f=native(folder,3);assert t[0]==round(split['fork_s']*5000)+1
    target=split['pre_action_public']['target'];a=np.stack([overlap(x[:,leg,:2],target['rectangles'])/SOLE for leg in range(4)],axis=1)
    loaded=(f>=1)&soft_mask(x[:,:,:2]);frac=a*loaded
    early=np.flatnonzero((frac[:,:3]>0).any(axis=1))
    end=int(early[0]) if len(early) else len(t)
    opening=next(((i,j) for i,j in runs(frac[:end,3]>=.2) if j-i>=201),None)
    valid=confirmed(r['history'],r['target_execution']);assert valid==(opening is not None)
    if opening is None:return dict(valid=False,peak_fraction=float(np.max(frac[:end,3],initial=0.)))
    i,j=opening
    assert round(r['history']['first_sustained_onset_s']*5000)==t[i]
    return dict(valid=True,first_s=float(t[i]/5000),confirmation_s=float(t[i+200]/5000),duration_ms=(j-i-1)*.2,
        peak_fraction=float(np.max(frac[i:j,3])),min_201=float(np.min(frac[i:i+201,3])),
        impulse_20ms_Ns=float(np.sum(f[i:i+100,3],dtype=float)*.0002),impulse_40ms_Ns=float(np.sum(f[i:i+200,3],dtype=float)*.0002))
def wbc(folder,model):
    b=chunks(folder/'w55-f','control-*.npz',['time','q_joint','v_joint','reach_excess_rad_s','reach_fraction','reach_torque_edit_Nm'])
    q,v=b['q_joint'],b['v_joint'];lim=model.jnt_range[model.actuator_trnid[:,0]]
    excess=closing_speed(q,v,lim)
    assert np.max(abs(excess-b['reach_excess_rad_s']))<1e-12
    expect=-5*excess*b['reach_fraction'][:,None]
    assert np.allclose(expect,b['reach_torque_edit_Nm'],rtol=0,atol=1e-12)
    margin=np.minimum(q-lim[:,0],lim[:,1]-q)
    proj=q+TRANSFER_S*v;headroom=np.minimum(proj-lim[:,0],lim[:,1]-proj)
    cert=hard_rows(folder,model)
    return dict(feedback_ticks=len(q),exposed=int((np.abs(excess)>0).any(axis=1).sum()),
      changed=int((abs(expect)>1e-12).any(axis=1).sum()),peak_edit_Nm=float(np.max(abs(expect))),
      minimum_joint_margin_rad=float(margin.min()),minimum_50ms_projected_margin_rad=float(headroom.min()),hard=cert)
def work(root,p):
    values=[];joint=[]
    for sub in (root/'common',p):
        for f in sorted(sub.glob('actuation-*.npz')):
            with np.load(f) as a:z=a['signal'].astype(float)
            values.append(np.rint(z[:,0]*5000).astype(int));joint.append(np.abs(z[:,1:13]*z[:,13:25])*.0002)
    ticks=np.concatenate(values);arr=np.concatenate(joint)
    assert len(ticks)==120000 and np.all(np.diff(ticks)==1)
    return dict(J=float(arr.sum()),per_leg_J=arr.sum(0).reshape(4,3).sum(1).tolist(),
        before_turn_clock_J=float(arr[:55000].sum()),after_turn_clock_J=float(arr[55000:].sum()),samples=len(ticks))
def run():
    ledger=read(OUT/'repair-results.json');reg=read(ADMISSION);m=read(OUT/'r1-contact.json')['calibration']['frozen']
    data=[];meta=[]
    for key,spec in reg['authorized'].items():
        job=spec['name'];root=NEW/job;rc=read(root/'receipt.json');split=read(root/'split.json')
        rec=ledger['jobs'][job];assert sha(root/'receipt.json')==rec['receipt_sha256']==rec['delivery']['receipt_sha256']
        assert rc['source_commit']==RUN_SHA and rc['registration_sha256']==sha(ADMISSION) and rc['split_sha256']==sha(root/'split.json')
        assert len({b['public_state'] for b in rc['branches']})==1 and all(b['matched_public'] for b in rc['branches'])
        model=mujoco.MjModel.from_xml_path(str(ROOT.parent/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml'))
        meta.append(dict(job=job,prior_status=rc['status'],receipt_sha256=sha(root/'receipt.json'),total_steps=rc['physics_steps'],finished=rc['finished']))
        old=read(J/key/'receipt.json')
        for b in rc['branches']:
            h=b['history'];mode=b['mode'];p=root/(h+'-'+str(mode));r=read(p/'result.json')
            assert sha(p/'result.json')==b['result_sha256'] and r['success']==b['route_complete']
            assert r['completed_query_window'] and r['terminal_stability_100ms'] and r['route_returned'] and r['progress_m']>=.70 and r['home_error_m']<=.12
            active=wbc(p,model);raw=work(root,p);v=revisit(p,split,r)
            assert abs(raw['J']-b['work_J'])<.0005 and active['hard']['bad_ticks']==0
            assert (active['exposed'],active['changed'])==(b['wbc']['exposed'],b['wbc']['modified'])
            assert active['feedback_ticks']*10==b['query_steps']
            orig=next(x for x in old['branches'] if x['history']==h and x['mode']==mode)
            compare=None
            if mode==2:
                prior=PRIOR/job.replace('-reach-','-timed-');q=next(a for a in read(prior/'receipt.json')['branches'] if a['history']==h)
                assert q['accepted'];compare=q['work_J']
                local=bool(v['valid'] and b['local_pass'])
            else:
                local=bool(v['valid'] and abs(v['first_s']-b['requested_s'])<=m['tolerance_s'] and r['target_execution']['actual_prior_transfer'] is not None)
            data.append(dict(job=job,case=key,history=h,mode=mode,result_sha256=b['result_sha256'],route_success=r['success'],
                terminal_100ms=r['terminal_stability_100ms'],home_error_mm=r['home_error_m']*1000,work_J=b['work_J'],
                independently_integrated=raw,original_same_option_success=orig['success'],
                original_same_option_J=orig['work_J'] if orig['success'] else None,
                delta_same_option_J=b['work_J']-orig['work_J'] if orig['success'] else None,
                matched_timed_quick_J=compare,delta_vs_timed_quick_J=None if compare is None else b['work_J']-compare,
                raw_event=v,later_intervention_s=r['history']['interference_s'],old_local_verdict=b['local_pass'],
                corrected_local_verdict=local,corrected_qualified=local and r['success'] and not active['hard']['bad_ticks'],wbc=active))
    quick=[x for x in data if x['mode']==0];wait=[x for x in data if x['mode']==2]
    out=dict(at=now(),source=RUN_SHA,stages=meta,branches=data,total_steps=sum(r['total_steps'] for r in meta),
        route_successes=sum(x['route_success'] for x in data),old_route_successes=sum(x['original_same_option_success'] for x in data),
        mean_work_J=float(np.mean([x['work_J'] for x in data])),wait_mean_J=float(np.mean([x['work_J'] for x in wait])),
        matched_timed_quick_mean_J=float(np.mean([x['matched_timed_quick_J'] for x in wait])),
        matched_wait_minus_timed_J=float(np.mean([x['delta_vs_timed_quick_J'] for x in wait])),
        fresh_wait_minus_timed_J=float(np.mean([x['delta_vs_timed_quick_J'] for x in wait if x['history']=='fresh'])),
        loaded_wait_minus_timed_J=float(np.mean([x['delta_vs_timed_quick_J'] for x in wait if x['history']=='loaded'])),
        feedback_ticks=sum(x['wbc']['feedback_ticks'] for x in data),rows=sum(x['wbc']['hard']['rows'] for x in data),
        trigger_ticks=sum(x['wbc']['exposed'] for x in data),changed_ticks=sum(x['wbc']['changed'] for x in data),
        minimum_projected_joint_room_rad=min(x['wbc']['minimum_50ms_projected_margin_rad'] for x in data),
        max_reconstruction_J=max(abs(x['work_J']-x['independently_integrated']['J']) for x in data),
        protect_eligible=len(quick)==2 and all(x['corrected_qualified'] for x in quick),
        rule='A different loaded foot vetoes the local hit only through its confirmation tick, inclusive. The stamped 201-point witness survives later return contacts. No change to any recorded physics or original verdict.',
        extra_simulation_steps=0,extra_QP=0,policy_updates=0)
    write(OUT/'causal-regrade.json',out)
    print({k:v for k,v in out.items() if k not in ('stages','branches')},flush=True)
if __name__=='__main__':run()
