"""RR timing and position forecasts, dose and address controls, using saved A forks.

Development-only cross-fitting leaves out BOTH seeds and both physical histories
of the query material. A forecast never reads its own post-fork trajectory.
"""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import json
import copy
from w63.next.material_views import PlannerViews, read, support_rows, sha
from w62.material.revisit_data import soft_mask
from w62.material.belief import patch
from w63.ab_native import overlap
from w63.ab_target import SOLE
from w63.ab_forecast import source_rows

NATIVE=Path('docs/research/20261210-s1-native/rv3-native.json')
DT=.0002


def tip_stream(folder,count=3):
    feet=[]; forces=[]
    for m,a in list(zip(sorted(folder.glob('material-*.npz')),sorted(folder.glob('actuation-*.npz')),strict=True))[:count]:
        with np.load(m) as z, np.load(a) as p:
            feet.append(z['foot']);forces.append(p['signal'])
    f=np.concatenate(feet)
    act=np.concatenate(forces).astype(float)
    ticks=np.rint(f[:,1]/DT).astype(int)
    assert np.all(np.diff(ticks)==1) and np.array_equal(ticks,np.rint(act[:,0]/DT))
    return ticks,f[:,6:18].reshape(-1,4,3),f[:,18:30].reshape(-1,4,3),act[:,25:37].reshape(-1,4,3)


def resolve(folder, parent, ref):
    target=parent['pre_action_public']['target']
    t,feet,v,loads=tip_stream(folder)
    i=ref['first_overlap_tick']-t[0]
    # This uses the original certified hit index only as a label.
    assert i>0 and loads[i,3,2]>=1 and soft_mask(feet[i,3,:2])
    area=overlap(feet[i:i+1,3,:2],target['rectangles'])[0]/SOLE
    assert area>0 and parent['fork_s']<t[i]*DT
    peak_foot=feet[i-500:i,3,2].max()
    curves=[]
    for ms in (0,1,2,5,10,15,20,50,100,200,350):
        j=i+5*ms
        curves.append([ms,-1e6*feet[j,3,2],loads[j,3,2],*loads[j,3,:2]])
    hist={}
    for ms in (20,100,350):
        sl=slice(i,i+ms*5)
        grf=loads[sl,3]
        hist[ms]=dict(signed_impulse_Ns=grf.sum(axis=0)*DT,
           interface_work_on_foot_J=np.sum(v[sl,3]*grf,axis=0)*DT,
           maximum_plane_depth_um=-1e6*feet[sl,3,2].min(),normal_peak_N=grf[:,2].max())
    return dict(absolute_tick=int(t[i]),split_to_hit_s=(t[i]-round(parent['fork_s']/DT))*DT,
            xy=feet[i,3,:2],offset_xy=feet[i,3,:2]-target['xy'],
            loaded_overlap_fraction=area,normal_speed_at_hit_mm_s=-v[i,3,2]*1000,
            pre_hit_100ms_max_bottom_mm=peak_foot*1000,events=hist,curve=curves),loads[:,3,2],i


def arm_data(jobs,parent,label):
    base=jobs/parent['id']
    source=parent['pre_action_public']['target']
    obs=PlannerViews(support_rows(base/'support'))
    times,positions,velocity,forces=source_rows(base/'common')
    assert abs(times[-1]-parent['fork_s'])<1e-8
    for now,xyz,fz in zip(times,positions,forces,strict=True):
        obs.observe(dict(time=obs.provider.time,dt=now-obs.provider.time,
            xy=xyz[:,:2],bottom=xyz[:,2],soft=soft_mask(xyz[:,:2]),fz=fz))
    for v in obs.banks.values():
        v.target=source
    selections,signature=obs.decision(parent['pre_action_public'],True)
    q=times>=times[-1]-.20
    public=dict(target_xy=source['xy'],recent_FR_peak_N=forces[q,1].max(),
            recent_RR_peak_N=forces[q,3].max(),FR_last_200ms_min_bottom_um=1e6*positions[q,1,2].min(),
            release_confirmed_s=source['release_s'],t=parent['fork_s'],
            gap_since_confirmation_s=parent['fork_s']-source['release_s'])
    pair={}; labels={};digests=set()
    for history in ('loaded','fresh'):
        f=base/(history+'-0')
        identity=read(f/'intervention.json')
        digests.add(identity['robot_control_observation_digest'])
        assert identity['public_target_unchanged']
        r=label[base.name,history]
        view,fr,i=resolve(f,parent,r)
        labels[history]=view
        pair[history]=fr,i
    assert len(digests)==1
    a,ka=pair['loaded']
    b,kb=pair['fresh']
    out={}
    for ms in (20,100,350):
        z={}
        for name,(u,v) in [('absolute',(min(ka,kb),)*2),('own_hit',(ka,kb))]:
            diff=a[u:u+5*ms]-b[v:v+5*ms]
            z[name]=dict(signed_Ns=diff.sum()*DT,integrated_abs_Ns=np.abs(diff).sum()*DT,
                     abs_peak_N=np.max(np.abs(diff)))
        out[ms]=z
    # Instrument sensitivity is distinct from material noise. Fixed one-sided
    # timestamp perturbations are applied to the fresh channel only.
    jitter={}
    for steps in (-10,-5,-1,0,1,5,10):
        anchor=min(ka,kb); d=a[anchor:anchor+100]-b[anchor+steps:anchor+steps+100]
        jitter[str(round(steps*.2,2))]=dict(signed_Ns=d.sum()*DT,abs_peak_N=max(abs(d)))
    return dict(parent=base.name,material=parent['material'],seed=parent['seed'],source=public,
           split_sha256=sha(base/'split.json'),shared_robot_control_obs_digest=digests.pop(),
           common_fit=obs.fit_hash,execution_readout_sha256=signature,views=selections,
           hit=labels,deltas=out,shift_sensitivity_ms=jitter),obs


def predict(public,training):
    # Equal-mass empirical distribution, six other-material cases. No query
    # target label or future kinematics in this routine, no fit or training step.
    y=np.array([[r['hit']['loaded']['split_to_hit_s'],*r['hit']['loaded']['offset_xy']] for r in training])
    transfer=np.median(y,axis=0)
    return dict(offset_s=transfer[0],site=np.asarray(public['target_xy'])+transfer[1:],
                support_range_s=[y[:,0].min(),y[:,0].max()],
                calibration_parents=[r['parent'] for r in training])


def lookup(view,xy,t):
    law=view.foot(3,list(patch(np.asarray(xy))),.002,at=t)
    depth=law.inverse(100.)[0] if law.maximum>=100 else None
    return dict(residual_um=-law.free_height()*1e6,
         depth_100N_um=None if depth is None else depth*1e6,
         reference_point2mm_N=law.forward(.0002)[0],common_band_N=law.uncertainty_N)


def ablations(row,obs,train,all_views):
    forecast=predict(row['source'],train)
    site=forecast['site']
    clock=row['source']['t']+forecast['offset_s']
    result={k:lookup(v,site,clock) for k,v in obs.banks.items()}
    base=obs.banks['shared']
    # Translate only the memory read address; nominal command/plant is unchanged.
    for key,shift in [('half_grid_plus_x',.01),('one_grid_plus_x',.02),('half_grid_minus_x',-.01),
                      ('one_grid_minus_x',-.02),('unvisited_plus_y',.20)]:
        result[key]=lookup(base,site+[shift,0.] if key!='unvisited_plus_y' else site+[0.,shift],clock)
    result['time_plus_200ms']=lookup(base,site,clock+.20)
    # Same-age donor. Read the other seed's z at its own split time, transplant
    # z only. Keep the recipient's coefficient vector, readout and band.
    donor_name=next(k for k in all_views if k!=row['parent'] and k.split('-s6')[0]==row['parent'].split('-s6')[0])
    donor=all_views[donor_name].banks['shared']
    clone=copy.deepcopy(base)
    clone.banks[0].cells={k:(donor.bank(3).history(k,donor.time),base.time) for k in donor.bank(3).cells}
    result['other_seed_z_at_matched_split_age']=lookup(clone,site,clock)
    clone=copy.deepcopy(base)
    keys=sorted(clone.bank(3).cells)
    rng=np.random.default_rng(630350)
    clone.bank(3).cells={k:base.bank(3).cells[keys[i]] for k,i in zip(keys,rng.permutation(len(keys)))}
    result['shuffled_stored_addresses']=lookup(clone,site,clock)
    truth=row['hit']['loaded']
    # Measured positions and clocks are used for error attribution only.
    forecast['time_error_ms']=1000*(forecast['offset_s']-truth['split_to_hit_s'])
    forecast['xy_error_mm']=1000*np.linalg.norm(site-truth['xy'])
    forecast['FR_center_as_RR_error_mm']=1000*np.linalg.norm(truth['offset_xy'])
    forecast['decomposition_same_clock_site']=lookup(base,truth['xy'],row['source']['t']+truth['split_to_hit_s'])
    row['forecast']=forecast
    row['readouts']=result
    return row


def public_options(jobs):
    # Only actions truly executed under both histories are eligible for
    # replay. A constant rule and one geometry/age/proprioception rule are
    # evaluated at the unchanged fork. No candidate is fitted on these rows.
    rows=[]
    for base in sorted(jobs.glob('rv3-value-m*')):
        r=read(base/'receipt.json')
        p=read(base/'split.json')['pre_action_public']
        gap=p['t']-p['target']['release_s']
        sep=np.linalg.norm(np.asarray(p['feet'][3][:2])-p['target']['xy'])
        # Geometric commitment is not available at this distance. Keep the
        # existing quick/protect options rather than infer unexecuted actions.
        protect=int(sep>np.sqrt(SOLE) and gap<.2 and p['fz'][3]>=1 and p['mask'][1])
        for mode,decision in [('quick',0),('first_protect_then_quick',1),('geometry_age_loaded_RR',protect)]:
            for history in ('loaded','fresh'):
                cell=next(x for x in r['branches'] if x['mode']==decision and x['history']==history)
                rows.append(dict(job=base.name,material=p.get('material',r['parent']['material']),history=history,
                    baseline=mode,choice=decision,started=cell['started'],succeeded=cell['success'],
                    reason=cell['reason'],work_J=cell['work_J'] if cell['success'] else None))
    summary={}
    for name in sorted({r['baseline'] for r in rows}):
        a=[r for r in rows if r['baseline']==name]
        paired=[]
        for r in a:
            matched=next(x for x in rows if x['baseline']=='quick' and x['job']==r['job'] and x['history']==r['history'])
            if r['succeeded'] and matched['succeeded']:
                paired.append(1-r['work_J']/matched['work_J'])
        summary[name]=dict(eligible=16,run=sum(r['started'] for r in a),
            wins=sum(r['succeeded'] for r in a),paired_completions=len(paired),
            on_joint_success_only_mean_relative_work_saved=float(np.mean(paired)))
    return dict(rows=rows,summary=summary,heldout_selected=False,
        unavailable=['fixed_extra_clearance','last_safe_footprint_action'],
        unavailable_reason='No full-route branches under these actions in the frozen bank; action substitution would create an unsupported counterfactual.')


def main(jobs,dest):
    start=perf_counter()
    old=read(NATIVE)
    label={(x['id'],x['history']):x for x in old['branches'] if x['mode']==0}
    rows=[];views={}
    for folder in sorted(jobs.glob('rv3-value-m*')):
        row,observer=arm_data(jobs,read(folder/'split.json'),label)
        rows.append(row)
        views[row['parent']]=observer
        print(row['parent'],perf_counter()-start,flush=True)
    for r in rows:
        ablations(r,views[r['parent']],[x for x in rows if x['material']!=r['material']],views)
    summary={}
    for key in ('xy_error_mm','time_error_ms','FR_center_as_RR_error_mm'):
        a=np.abs([x['forecast'][key] for x in rows])
        summary[key]=dict(median_abs=np.median(a),max_abs=a.max())
    summary['driver_speeds_mm_s']=[x['hit']['loaded']['normal_speed_at_hit_mm_s'] for x in rows]
    summary['first20ms_peak_by_jitter_N']={key:np.median([r['shift_sensitivity_ms'][key]['abs_peak_N'] for r in rows]) for key in rows[0]['shift_sensitivity_ms']}
    summary['address_residual_median_um']={k:np.median([r['readouts'][k]['residual_um'] for r in rows]) for k in rows[0]['readouts']}
    summary['aligned_impulse']={str(ms):{clock:{k:np.median([r['deltas'][ms][clock][k] for r in rows])
         for k in ('signed_Ns','integrated_abs_Ns','abs_peak_N')} for clock in ('absolute','own_hit')} for ms in (20,100,350)}
    manifest=dict(protocol='rv3 A quick pairs; no held-out exposure. Both histories share public information at fork. All material lookups are observational, never sent to the plant.',
        source_semantics='Predict the first loaded RR overlap from release using a leave-one-material-out distribution, two seeds each of three other materials. Other-material labels from prior development only. Entire material cluster withheld from its own lookup, no supervised optimization.',
        limits='Small repeated development sample. No instrument calibration. Time shifts are deterministic sensitivity analyses. Bottom relative to nominal plane does not identify local clearance over a deforming surface. Signed interface work uses archived foot boundary velocity and GRF, not joint mechanical work.',
        curve_fields=['ms_since_own_hit','bottom_depth_um','normal_N','Fx_N','Fy_N'],
        native_ticks_hz=5000,measurement_clock='Poststep force, measured left boundary XYZ and velocity; curves paired on the same integration interval.',
        verification_sha256=sha(NATIVE),script_sha256=sha(Path(__file__)),
        summary=summary,parents=rows,public_candidates=public_options(jobs),wall_s=perf_counter()-start,
        new_robot_steps=0,new_trajectory_branches=0,new_QP=0,optimizer_updates=0)
    dest.write_text(json.dumps(manifest,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
