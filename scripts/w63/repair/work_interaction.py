"""Additive timing, leg and trajectory decompositions of measured 2x2 outcomes."""
from pathlib import Path
import numpy as np
from w63.repair.work_events import LEG,JOINT,HZ,OUT,MODEL,ORDER,STAGES,sha,save,delta_t,first

C=np.array([-1.,1.,1.,-1.])


def metrics(source):
    t=source['phase']
    values=list(t.values())
    joint=source['joint_abs_J']
    a={k:source[k] for k in ('work_J','power_positive_J','absorbed_J','joint_abs_J','joint_bearing_J',
           'path_m','yaw_at_11_deg','first_stable_s','to_first_stable_J','equal_plane_to_first_stable_J',
           'diagonal_lifts','time_RR_onset_s','mean_overlap')}
    a.update(joint_unloaded_J=joint-source['joint_bearing_J'],legs_J=joint.reshape(4,3).sum(1),
       joint_types_J=joint.reshape(4,3).sum(0),J_per_sampled_m=a['work_J']/a['path_m'],
       absolute_yaw_rad=sum(p['absolute_yaw_rad'] for p in values),
       negative_soft_tangent_J=sum(p['negative_soft_tangent_J'] for p in values),
       signed_soft_normal_J=sum(p['signed_soft_normal_J'] for p in values))
    for field in ('work_J','duration_s','distance_m','absolute_yaw_rad','loaded_duration_s','loaded_J','per_leg_J','commits'):
        a['stage_'+field]=np.asarray([v[field] for v in values])
    for key in ('work_J','RR_work_J','impulse_Ns','peak_N','depth_peak_um','RR_soft_normal_on_foot_J','RR_soft_tangential_on_foot_J'):
        a['local_'+key]=np.array([v[key] for v in source['first_RR'].values()])
    return a


def diff(items,coeff):
    return {k:np.tensordot(coeff,[r[k] for r in items],axes=1) for k in items[0]}


def partition(q,t):
    a,b=q['stage_work_J'],t['stage_work_J']
    x,y=q['stage_duration_s'],t['stage_duration_s']
    time=.5*(y-x)*(a/x+b/y)
    power=.5*(y+x)*(b/y-a/x)
    assert np.max(abs(time+power-(b-a)))<1e-9
    path=.5*(t['path_m']-q['path_m'])*(t['J_per_sampled_m']+q['J_per_sampled_m'])
    intensity=.5*(t['path_m']+q['path_m'])*(t['J_per_sampled_m']-q['J_per_sampled_m'])
    assert abs(path+intensity-(t['work_J']-q['work_J']))<1e-9
    return dict(duration_term_J=time,mean_power_term_J=power,path_length_term_J=path,work_per_m_term_J=intensity)


def pair_timing(pack):
    # Use actual measured diagonal liftoffs, no alignment chosen by power.
    first_k=min(len(p['ids']) for p in pack)
    assert all(p['pairs'][:first_k]==pack[0]['pairs'][:first_k] for p in pack)
    ticks=np.array([p['ids'][:first_k] for p in pack])
    grouped=np.stack([np.diff(p['wcum'][p['ids'][:first_k]]) for p in pack])
    before=np.array([p['wcum'][p['ids'][0]] for p in pack])
    tail=np.array([p['wcum'][-1]-p['wcum'][p['ids'][first_k-1]] for p in pack])
    energy=C@grouped
    gross=0.;aligned=0.;n=0
    for k in range(first_k-1):
        # Cumulative work resampled ONCE on 20 equal phase fractions of each
        # handover. Fixed clock uses the same fractions of the common span.
        each=np.array([np.linspace(col[k],col[k+1],21) for col in ticks])
        fixed=each.mean(axis=0)
        def increments(row,edges):
            series=row['wcum']
            return np.diff(np.interp(edges,np.arange(len(series)),series))
        phase=C@np.stack([increments(p,g) for p,g in zip(pack,each)])
        control=C@np.stack([increments(p,fixed) for p in pack])
        assert abs(phase.sum()-energy[k])<1e-8
        aligned+=abs(phase).sum();gross+=abs(control).sum();n+=len(phase)
    order=np.argsort(-abs(energy))[:5]
    return dict(matched_lifts=first_k,matched_intervals=first_k-1,before_J=C@before,
       matched_J=energy.sum(),unmatched_tail_J=C@tail,matched_gross_abs_phase_J=aligned,
       matched_gross_abs_mean_clock_J=gross,fraction_bins=n,
       strongest_intervals=[dict(start_lift_ordinal=int(i+1),swing=pack[0]['pairs'][i],
               start_s=ticks[:,i]/HZ,span_s=(ticks[:,i+1]-ticks[:,i])/HZ,
               actual_work_J=grouped[:,i],interaction_J=energy[i]) for i in order])


def decompose(pack,material,seed):
    d=[metrics(p['source']) for p in pack]
    data=diff(d,C)
    effects=[diff([d[t],d[t+2]],[-1.,1.]) for t in (0,1)]
    terms=[partition(d[t],d[t+2]) for t in (0,1)]
    term_interaction=diff(terms,[1.,-1.])
    wk=np.stack([p['w'] for p in pack])
    on=np.stack([p['on'] for p in pack])
    episode=C@wk
    gate=pair_timing(pack)
    assert abs(gate['before_J']+gate['matched_J']+gate['unmatched_tail_J']-data['work_J'])<1e-7
    # Within-version physical intervention. Common clocks start at the earlier
    # first force divergence. Each condition is aligned to its own event first.
    histories={};common=[]
    for name,k in [('quick',0),('timed',2)]:
        a,b=pack[k:k+2]; record=delta_t(a,b)
        horizon=first(a['a'][:,36]!=b['a'][:,36])
        record['first_effect_relative_s']=(horizon+1)/HZ
        record['pre_effect_equal_state_and_command']=np.array_equal(a['a'][:horizon,:25],b['a'][:horizon,:25])
        record['pre_effect_equal_raw_grf']=np.array_equal(a['a'][:horizon,25:37],b['a'][:horizon,25:37])
        record['first_500Hz_treated_RR_cell_force_observed_s']=[(p['cells'].min()+1)/HZ if len(p['cells']) else None for p in (a,b)]
        win={}
        for ms in (20,40,100,350):
            span=slice(horizon,horizon+5*ms)
            delta=a['a'][span,36]-b['a'][span,36]
            win[str(ms)]=dict(delta_work_J=np.sum(a['w'][span]-b['w'][span]),
                delta_RR_signed_impulse_Ns=delta.sum()/HZ,RR_abs_difference_Ns=abs(delta).sum()/HZ,
                RR_peak_difference_N=max(abs(delta)))
        record['from_first_different_RR']=win
        histories[name]=record;common.append(win)
    for k,label in enumerate(('loaded','fresh')):
        histories['timed_vs_quick_'+label]=delta_t(pack[k],pack[k+2])
    window_diff=np.asarray([common[1][str(ms)]['delta_work_J']-common[0][str(ms)]['delta_work_J'] for ms in (20,40,100,350)])
    oracle=np.array([r['work_J'] for r in d]).reshape(2,2)
    public=np.min(oracle.mean(axis=1));individual=np.min(oracle,axis=0).mean()
    paths=wk.reshape(4,48,-1).sum(axis=2)
    per_block=C@paths
    sum_blocks=np.cumsum(per_block)
    diag=np.stack([p['joint'].reshape(120000,4,3).sum(2) for p in pack])
    same=np.all(on==on[:1],axis=(0,2))
    ledger=dict(onset_aligned_interaction_J=window_diff,half_second_interaction_J=per_block,
       half_second_cumulative_J=sum_blocks,full_work_same_loaded_mask_J=episode[same].sum(),
       full_work_different_loaded_mask_J=episode[~same].sum(),same_mask_s=same.sum()/HZ,
       half_second_by_leg_J=np.tensordot(C,diag.reshape(4,48,-1,4).sum(2),axes=1),
       first_abs_cumulative_crossing_s={str(k):None if (i:=first(abs(np.cumsum(episode))>=k)) is None else (i+1)/HZ
             for k in (.01,.1,1.,5.,10.)})
    assert abs(sum(per_block)-data['work_J'])<1e-7
    return dict(material=material,seed=seed,interaction=data,
       aligned_timing=gate,events=histories,accounting=term_interaction,trajectory=ledger,
       posthoc_opportunity=dict(common_best=['quick','timed'][int(np.argmin(oracle.mean(axis=1)))],
            optimal_given_truth=[['quick','timed'][int(i)] for i in np.argmin(oracle,axis=0)],
            common_J=public,truth_J=individual,opportunity_pct=100*(1-individual/public)),
       measured=dict(zip(ORDER,[p['source'] for p in pack])),effects=dict(zip(('loaded','fresh'),effects)),
       decomposition=dict(zip(('loaded','fresh'),terms)))


def report(data):
    rows=list(data.values())
    avg=lambda key:diff([r[key] for r in rows],np.full(len(rows),1/len(rows)))
    interaction=avg('interaction')
    effects={h:diff([x['effects'][h] for x in rows],np.full(len(rows),1/len(rows))) for h in ('loaded','fresh')}
    oracles=[x['posthoc_opportunity']['opportunity_pct'] for x in rows]
    mats=sorted({x['material'] for x in rows})
    by_mat={str(m):float(np.mean([x['interaction']['work_J'] for x in rows if x['material']==m])) for m in mats}
    oracle_mat={str(m):float(np.mean([x['posthoc_opportunity']['opportunity_pct'] for x in rows if x['material']==m])) for m in mats}
    rates=avg('accounting')
    trace={k:np.mean([r['trajectory'][k] for r in rows],axis=0) for k in rows[0]['trajectory'] if k!='first_abs_cumulative_crossing_s'}
    timing={k:np.mean([r['aligned_timing'][k] for r in rows]) for k in ('before_J','matched_J','unmatched_tail_J','matched_gross_abs_phase_J','matched_gross_abs_mean_clock_J')}
    summary=dict(estimand='(timed minus quick) on loaded minus (timed minus quick) on fresh. Positive indicates an extra timing-policy cost on loaded. Four parents, three material clusters, no independent test cohort.',
       reference='Query times relative to shared source registration. Each branch includes common continuation once. At 500 Hz first recorded plane crossing, return command +11s, then first 51 stable poses in radius 0.12 m. Endpoint always 24s. Equal-plane work counts start to outbound 0.70m plus inbound 0.70m to first stable.',
       channels='5kHz poststep qdot times applied torque. Positive motoring and magnitude of absorbed work sum to absolute work. Loaded means measured foot Fz >=1 N, not a gait mode. Every control sample matched the preceding poststep joint velocity. Soft work uses measured pre-step boundary velocity and soft traction only, not battery energy or irreversible heat.',
       local='20/40/100/350 ms. local_* starts at each 201-sample certified target onset. onset_aligned_interaction starts at the first distinct RR force in either history within each version. Curves: elapsed ms, depth below original plane in um, RR normal N, downward boundary speed mm/s.',
       phase_registration='Match each ordinal diagonal liftoff by leg pair up to the last common ordinal. Fractional bins integrate interpolated cumulative work. Sum of absolute bin interactions diagnoses clock cancellation, not energy saved; endpoint terms include unmatched tail.',
       identity='Duration and power contributions use symmetric midpoint differences. Path and work-per-metre contributions use the same identity. They describe allocation, not separately intervened mechanisms.',
       anchors='All four cells per parent share the public fork digest. Each history has the same physical material digest across code versions. The original and timed controller paths differ in target handling; they are compared as entire executed policies.',
       stage_order=STAGES,leg_order=LEG,joint_order=JOINT,cell_order=ORDER,measured_trajectories=16,total_query_samples=1920000,
       no_new_physics=True,new_QP=0,new_rollouts=0,new_policy_updates=0,
       hashes={p.name:sha(p) for p in [OUT/'b1-outcomes.json',OUT/'b1-native.json',MODEL,Path(__file__),Path(__file__).with_name('work_events.py')]},
       mean_parent_interaction=interaction,mean_history_effects=effects,mean_parent_decomposition=rates,mean_parent_trajectory=trace,mean_phase=timing,
       cluster_interaction_J=by_mat,equal_material_interaction_J=np.mean(list(by_mat.values())),
       information=dict(per_parent_truth_opportunity_pct=oracles,equal_cluster_pct=np.mean(list(oracle_mat.values())),
          per_cluster_pct=oracle_mat,mean_parent_pct=np.mean(oracles),C_admitted=False,
          reason='Retrospective truth selects between two observed policies on the same parent. The physical history was switched after equal observations. There was no planner-only intervention, no deployable pre-decision distinguishing signal, and no independent validation.'),
       parents=data)
    save(OUT/'repair-work-interaction.json',summary)
    print('parent average',interaction['work_J'],interaction['stage_work_J'],interaction['legs_J'],interaction['joint_types_J'],timing,summary['information'])


if __name__=='__main__':
    from w63.repair.work_events import main
    main()
