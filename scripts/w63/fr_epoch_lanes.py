"""Check the option law and both information scopes under the prospective completed-sample clock."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from w62.learning.policy import SIGMA
from w62.material.revisit_data import soft_mask
from w63.ab_material import CausalMaterialBelief
from w63.ab_native import blocks
from w63.ef_joint import initial
from w63.ef_learning import rng
from w63.ef_policy import checkpoint
from w63.ef_recovery import observation
from w63.fr_epoch_evidence import ROOT,JOBS,OUT,read,replay,sha,write

def actor_replay(case):
    p=JOBS/f'E-reward-development-{case}'
    q=p/'query';result=read(q/'result.json')
    reg=read(p/'support/registration.json')
    clock=replay(q,result,reg)
    if not clock.get('native_samples'):
        return dict(status='old_event_clock_only',case=case,reason=clock.get('reason'),physical_result=str(q/'result.json'),
                    native_source_match=False,formal_used=0)
    source=reg['observed_footprint'];release=clock['flight_confirmation_available_s'];seed=6301
    actor,critic,_,_=checkpoint(seed,'PPO')
    g=rng(63,seed,'AB'.index(case),11)
    rows=read(p/'closed-development-events.json');deltas=[]
    for row in rows:
        t=row['start_s'];legacy=torch.tensor(row['obs'],dtype=torch.float32);z=legacy.clone()
        # Existing obs() order puts the final elapsed-since-release field just before 4 pair and 4 mask entries.
        z[-9]=0. if release is None or t+1e-9<release else (t-release)/12.
        with torch.no_grad():
            lp,mu=actor(z[None])
            m=int(torch.multinomial(lp[0].exp(),1,generator=g))
            raw=(mu[0,m]+SIGMA*torch.randn(3,generator=g))*actor.active[m]
            actual_lp=float(actor.logp(lp,mu,torch.tensor([m]),raw[None])[0])
            value=float(critic(z))
        deltas.append(dict(event=row['event_id'],t=t,mode=m,actual_mode=row['mode'],
                           max_raw_difference=float((raw-torch.tensor(row['raw'])).abs().max()),
                           logp_difference=abs(actual_lp-row['logp']),value_difference=abs(value-row['value']),
                           release_feature_change=float(z[-9]-legacy[-9]),release_visible=release is not None and t>=release-1e-9))
    adjusted=copy.deepcopy(result)
    adjusted['registered_target']['release_s']=release
    adjusted['history']['interference_s']=clock['first_interference_s']
    rec=observation(p/'support',q,adjusted)
    return dict(status='development_only',case=case,source_sha=reg['parent_support_sha256'],origin=sha(q/'result.json'),
                native_source_match=True,frozen_actor='initial PPO seed 6301; asinh fixed scaling, zero output layer',
                closed_events=len(rows),identical_issued_mode_and_raw=sum(d['mode']==d['actual_mode'] and d['max_raw_difference']==0 for d in deltas),
                affected_observation_count=sum(abs(d['release_feature_change'])>1e-7 for d in deltas),
                max_logged_probability_difference=max(d['logp_difference'] for d in deltas),corrected_observed_low_load_height=rec,
                initial_distribution_only=True,trained_policy_equivalence=False,new_physics_steps=0,formal_used=0,rows=deltas)

def observer_replay(case):
    p=JOBS/f'p2-ac-m630801-s63091-{case}';q=p/'A0C0'
    result=read(q/'result.json');reg=read(p/'support/registration.json')
    clock=replay(q,result,reg);confirmation=clock['flight_confirmation_available_s']
    if confirmation is None:return dict(case=case,status='flight_unconfirmed')
    raw=p/'support/support.npz'
    with np.load(raw) as z:data={k:z[k] for k in z.files}
    rows=[{k:a[i] for k,a in data.items()} for i in range(len(data['time']))]
    visibility=('shared','private_per_foot','reset','age_only')
    theta=initial(6381)[:6];target=dict(reg['observed_footprint'])
    banks={v:CausalMaterialBelief.from_support(rows,visibility=v,theta=theta,target=dict(target)) for v in visibility}
    # Compute observations once per real control tick, never injecting plant cell history into a bank.
    planned=[clock['fork_s'],confirmation-.002,confirmation,confirmation+.5,confirmation+1.]
    measures=[];j=0;last=float(banks['shared'].time)
    mats=sorted(q.glob('material-*.npz'));acts=sorted(q.glob('actuation-*.npz'))
    for mp,ap in zip(mats,acts,strict=True):
        with np.load(mp) as m,np.load(ap) as a:
            foot=m['foot'];act=a['signal']
        if len(foot)!=len(act) or np.max(abs(foot[:,1]-act[:,0]))>4e-6:raise ValueError('Actual physical clocks mismatch')
        ix=np.flatnonzero(np.rint(foot[:,1]/.0002).astype(int)%10==0)
        for i in ix:
            t=float(foot[i,1]);xyz=foot[i,6:18].reshape(4,3);fz=act[i,27:37:3]
            dt=t-last
            if dt<=0:continue
            public=dict(target,release_s=confirmation if t+1e-9>=confirmation else None)
            for bank in banks.values():
                bank.target=public;bank.observe(dict(time=last,dt=dt,xy=xyz[:,:2],bottom=xyz[:,2],soft=soft_mask(xyz[:,:2]),fz=fz))
            last=t
            while j<len(planned) and t+1e-8>=planned[j]:
                views={v:b.response(public['xy'],.0006,.06,3,at=t+.15) for v,b in banks.items()}
                measures.append(dict(queried=t,requested_s=planned[j],release_to_planner=public['release_s'],
                      bank_force_N={v:r['force_N'] for v,r in views.items()},bank_versions={v:r['version'] for v,r in views.items()},
                      planner_only={v:{'planner_N':views[v]['force_N'],'provider_N':views['shared']['force_N']} for v in visibility},
                      whole_belief_and_provider={v:{'planner_N':views[v]['force_N'],'provider_N':views[v]['force_N']} for v in visibility}))
                j+=1
            if j>=len(planned):break
        if j>=len(planned):break
    return dict(case=case,status='matched_causal_recording_replay',case_support_sha=reg['parent_support_sha256'],model_source=sha(ROOT/'scripts/w63/ab_material.py'),
                initial_parameter_seed=6381,target_feet=[1,3],physical_source=str(q/'result.json'),source_hash=sha(q/'result.json'),
                endpoint='same observed current input, registered world target and query clock; shadow material force only, zero actuator actions',
                planner_input_bank_copies={'shared':1,'private_per_foot':4,'reset':1,'age_only':1},
                final_state_counts={v:[len(p.cells) for p in b.banks] for v,b in banks.items()},
                support_calibration={v:b.meta for v,b in banks.items()},measurements=measures,additional_physics=0,formal_pairs=0)

def main():
    e={c:actor_replay(c) for c in 'AB'};f={c:observer_replay(c) for c in 'AB'}
    result=dict(code_sha=sha(Path(__file__)),actor=e,observers=f,native_EF_development_only=True,new_robot_physics_steps=0,
                formal_training_released=False,formal_samples=0,real_F_closed_loop_using_new_clock=False)
    path=OUT/'lane-causal-observations.json'
    write(path,result)
    print({c:(v['status'],v.get('closed_events'),v.get('identical_issued_mode_and_raw'),v.get('affected_observation_count')) for c,v in e.items()})
    print({c:(v['status'],v.get('final_state_counts'),len(v.get('measurements',[]))) for c,v in f.items()})
if __name__=='__main__':main()
