"""Parent-level contrasts. Preserve all assigned failures, show matched-completer costs separately."""
import numpy as np
from collections import defaultdict,Counter
from .common import check

FULL={'qualified','loaded_success','success','completed','covered','numerical_ok','numerical_strict','bad','utility',
      'unverified_lifts','lift_requests','timing_loss','strict_1cm','strict_3cm','strict_10cm',
      'failure_joint','failure_body','before_exposure','projection_count','motion_cost','above1'}
METRICS=['qualified','completed','success','unverified_lifts','lift_requests','rmse','slip_m','slip_m_m','work_J',
    'work_J_m','projection_fraction','projection_Nms','max_wait_ms','mismatch','base_rp_rate','joint_margin',
    'vxy_rmse','force_rmse','yaw_rmse','cross_m','early_torque_rmse','torque_start_rmse',
    'rms_requested_Nm','rms_revised_Nm','roll_sd_deg','pitch_sd_deg','tilt_sd_deg',
    'applied_velocity','applied_force','utility','timing_loss','strict_3cm','numerical_strict']


def interval(x,rep=20000,seed=20261227):
    x=np.asarray(x,'f8')
    check(np.isfinite(x).all()and x.ndim==1 and len(x)>0,'statistical units')
    if np.ptp(x)==0:return float(x.mean()),float(x.mean()),float(x.mean())
    rng=np.random.default_rng(seed)
    z=np.concatenate([x[rng.integers(len(x),size=(min(2000,rep-i),len(x)))].mean(1)for i in range(0,rep,2000)])
    a,b=np.quantile(z,[.025,.975])
    return float(x.mean()),float(a),float(b)


def paired_values(d,all_units,metric,name,reference,block,condition='all assigned'):
    if not d:return {}
    parents=sorted(d)
    x=[float(np.mean(d[k]))for k in parents]
    a,b,c=interval(x)
    all_d=np.concatenate([d[k]for k in parents])
    return dict(block=block,arm=name,reference=reference,metric=metric,condition=condition,assigned=all_units,
        pairs=int(len(all_d)),parents=len(x),mean=a,lower=b,upper=c,
        positive=int(np.sum(all_d>0)),negative=int(np.sum(all_d<0)),zero=int(np.sum(all_d==0)),
        positive_parents=int(np.sum(np.array(x)>0)),negative_parents=int(np.sum(np.array(x)<0)),
        nonzero_median=float(np.median(all_d[all_d!=0])) if np.any(all_d!=0) else None,
        parent_differences=dict(zip(parents,x)))


def paired(t,key,weights,metric,block,arm,ref,unit='parent',choice='variant',force_full=False):
    cases=defaultdict(dict)
    for r in t:
        k=r[choice]
        if k not in weights:continue
        h=(r[unit],)+tuple(r[l] for l in key)
        check(k not in cases[h],'repeated pairing')
        cases[h][k]=r
    d=defaultdict(list);same=0
    full=force_full or metric in FULL
    for h,b in cases.items():
        check(len(b)==len(weights),'missing pair in '+block)
        if any(q.get(metric)is None for q in b.values()):continue
        if not full and not all(q.get('completed',True) for q in b.values()):continue
        check(len({q.get('input_sha') for q in b.values()})==1,'initial state mismatch')
        d[h[0]].append(sum(float(b[k][metric])*w for k,w in weights.items()))
        same+=bool(len({q.get('ctrl_hash')for q in b.values()})==1 and 'ctrl_hash'in next(iter(b.values())))
    report=paired_values(d,len(cases),metric,arm,ref,block,'all assigned'if full else'common completion')
    if report:report.update(same_physical_command=same)
    return report


def paired_set(t,key,arm,reference,block,metrics=METRICS,choice='variant',weights=None):
    if not t:return []
    out=[]
    for metric in metrics:
        if not any(metric in r for r in t):continue
        a=paired(t,key,weights or {arm:1.,reference:-1.},metric,block,arm,reference,choice=choice)
        if a:out.append(a)
    return out


def enrich(r):
    a=dict(r)
    if 'slip_m'in r:
        a['per_m']=r['slip_m']/r['progress_m'] if r['progress_m']>.05 else None
        a['energy_per_m']=r['work_J']/r['progress_m'] if r['progress_m']>.05 else None
        for pct in [1,3,10]:
            a[f'strict_{pct}cm']=bool(r['qualified'] and a['per_m']is not None and a['per_m']<=.01*pct)
    a.update(failure_joint=r.get('stop')=='joint_range',failure_body=r.get('stop')=='physical_fall/nonfoot')
    return a


def grouped(t,keys):
    h=defaultdict(list)
    for r in t:h[tuple(r[k]for k in keys)].append(r)
    out=[]
    for idx,events in sorted(h.items()):
        a=dict(zip(keys,idx));a.update(block='/'.join(keys),n=len(events),parents=len({e['parent']for e in events}))
        a['stops']=dict(Counter(r.get('stop')or 'none'for r in events))
        for k in ['qualified','success','completed','loaded_success','unverified_lifts','lift_requests',
              'covered','before_exposure','numerical_ok','numerical_strict','late','late_unloaded',
              'only_veto_loaded','timing_over_2ms','strict_1cm','strict_3cm','strict_10cm','active','eligible_ticks','above1','probe_internal_ticks','balanced_ticks','attempted_ticks',
              'probe_miss','post_miss','on_time','policy_time_ok','declined','screen_timely','strictly_earlier',
              'stimulated_ticks','contact_on_strip','timed_action','distinct_before_release','refused']:
            y=[e[k]for e in events if e.get(k)is not None]
            if y:a[k]=sum(int(v)for v in y)
        for k in ['rmse','rms_all','per_m','energy_per_m','slip_m','work_J','projection_fraction','force_rmse',
             'base_rp_rate','joint_margin','yaw_rmse','max_wait_ms','mismatch','vxy_rmse','cross_m',
             'rms_requested_Nm','rms_revised_Nm','roll_sd_deg','pitch_sd_deg','tilt_sd_deg','rms_delta',
             'applied_velocity','applied_force','raw_velocity','raw_force','new_velocity','new_force',
             'early_torque_rmse','torque_start_rmse','counterfactual_start_rmse','increment_residual','lead_mean',
             'decision_us','chord_rmse','accel_z_bias','kinematic_active','peak_dv_direct','vz_error_rms',
             'loaded15_m','rho_saved_s','shear_energy_J','base_accel_rmse','endpoint_accel_rmse','within_accel_error_change',
             'integral_force_rmse','interval_force_rmse','max_yield_m','along','lateral']:
            y=[e[k]for e in events if e.get(k)is not None and e['completed']]
            if y:a[k+'_complete_median']=float(np.median(y))
        for k in ['utility','timing_loss']:
            y=[e[k]for e in events if e.get(k)is not None]
            if y:a[k+'_assigned_mean']=float(np.mean(y))
        out.append(a)
    return out
