"""Use sealed, native-causal P2 acquisitions to check the prospective W63 contact-event implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from w62.material.revisit_data import soft_mask
from w63.ab_native import blocks,overlap,native_prefix
from w63.ab_target import LOAD_N,SOURCE,TARGET
from w63.fr_causal_epoch import FlightFootprint,DT_NATIVE,VERSION

ROOT=Path(__file__).resolve().parents[2];JOBS=ROOT/'work/w63/jobs'
OUT=ROOT/'work/w63/diagnostics/fr-causal-epoch-v3'
END='b3-flight-authority-development-64'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def write(p,r):
    p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.writing')
    temp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2)+'\n');temp.replace(p)

def parents():
    return [f'p2-ac-m{m}-s{s}-{c}' for m in range(630801,630805) for s in (63091,63092) for c in 'AB']

def jobs(root):
    return [dict(id=END,lane='B',slots=1,cores=1.,scratch_gib=.05,after_terminal=parents(),deps=[],
                 argv=[sys.executable,'-m','w63.fr_epoch_evidence','--complete-development'])]

def replay(folder,result,registration):
    target=registration['observed_footprint']
    if target is None or result['source_missing']:return dict(source_missing=True)
    if registration.get('native_measurement_period_s')!=DT_NATIVE or not registration.get('registered_before_first_control_release'):
        return dict(reason='non_native_or_no_pre_release_fork')
    source_target=result['registered_target']
    if source_target['rectangles']!=target['rectangles'] or source_target['t_reg']!=target['t_reg']:
        raise ValueError(f'Registered target mismatch in {folder}')
    clock=FlightFootprint()
    clock.geometry=np.asarray(target['rectangles']);clock.t_reg=target['t_reg'];clock.start=target['source_start']
    clock.previous_t=clock.t_reg-DT_NATIVE
    start_tick=round(clock.t_reg/DT_NATIVE);previous=start_tick-1
    processed=0
    for records in (blocks(folder.parent/'support'),blocks(folder)):
        for ticks,xyz,force in records:
            use=ticks>=start_tick;ticks=ticks[use];xyz=xyz[use];force=force[use]
            if not len(ticks):continue
            if ticks[0]!=previous+1 or np.any(np.diff(ticks)!=1):
                raise ValueError(f'Discontinuous native data for {folder}: {previous} -> {ticks[0]}')
            previous=int(ticks[-1])
            loaded=(force>=LOAD_N)&soft_mask(xyz[:,:,:2]);areas=np.zeros_like(force,dtype=float)
            for leg in range(4):
                mask=loaded[:,leg]
                if mask.any():areas[mask,leg]=overlap(xyz[mask,leg,:2],clock.geometry)
            flags=areas>0.
            for tick,f,z,on,area,rr in zip(ticks,force[:,SOURCE],xyz[:,SOURCE,2],flags,areas[:,TARGET],force[:,TARGET]):
                clock.native(float(tick)*DT_NATIVE,float(f),float(z),on,float(area),float(rr))
            processed+=len(ticks)
    s=clock.score(); release=s['earliest_release_information_s']; onset=s['first_flight_onset_s']
    e=[e for e in result['events'] if e['event']=='option_issued']
    c=[e for e in result['events'] if e['event']=='support_commit']
    legacy=source_target.get('release_s')
    return dict(native_samples=processed,source_prefix=registration['parent_support_sha256'],native_registration_s=target['t_reg'],
        fork_s=result['query_start_s'],frozen_goal_sha256=hashlib.sha256(np.asarray(target['rectangles'],'<f8').tobytes()).hexdigest(),
        frozen_route_success=result['success'],frozen_reason=result['reason'],frozen_revisit=result.get('mechanism'),
        old_low_release_s=legacy,flight_onset_retrospective_s=onset,flight_confirmation_available_s=release,first_interference_s=s['interference_s'],
        early_intruder=s['initial_intrusion_foot'],new_later_RR_confirmed=s['sustained'],new_RR_onset_s=s['first_sustained_onset_s'],
        new_gap_from_confirmation_s=s['achieved_gap_s'],public_release_backdated=False,
        positive_eligible_RR=s['preinterference_max_RR_overlap_fraction']>0.,
        source_threshold_unloads=s['measured_source_load_drop_count'],source_threshold_reloads=s['measured_source_reload_count'],
        first_option=e[0] if e else None,first_commit=c[0] if c else None,
        issued_before_first_drop=sum(v['t']<legacy for v in e) if legacy is not None else None,
        issued_before_confirmation=sum(v['t']<release for v in e) if release is not None else None,
        committed_before_confirmation=sum(v['t']<release for v in c) if release is not None else None,
        choices_made_while_old_released_new_unconfirmed=sum(legacy<=v['t']<release for v in e) if legacy is not None and release is not None else None,
        recording=str(folder/'result.json'),recording_sha256=sha(folder/'result.json'),events=clock.events,
        changed_policy_return_observed=False)

def port(folder,end_time):
    with np.load(folder/'trajectory.npz') as z:x=z['control']
    x=x[x[:,0]<end_time-1.e-7]
    native=[]
    for f in sorted(folder.glob('actuation-*.npz')):
        with np.load(f) as z:a=z['signal']
        tick=np.rint(a[:,0]/DT_NATIVE).astype(int)
        native.append(a[tick*DT_NATIVE<end_time-1e-7, :37])
        if float(a[-1,0])>=end_time:break
    return x,np.vstack(native)

def measured_pair(parent,branch0,branch1,records):
    a,b=records[branch0],records[branch1]
    if not a.get('native_samples') or not b.get('native_samples'):return dict(usable=False,reason='missing_native_query')
    if not a['source_prefix']==b['source_prefix'] or a['frozen_goal_sha256']!=b['frozen_goal_sha256'] or a['fork_s']!=b['fork_s']:
        raise ValueError('Fork or target mismatch in paired comparison')
    first0,first1=a['first_option'],b['first_option']
    initial_receipts_agree= first0['t']==first1['t'] and first0['mask']==first1['mask'] and first0['pending_pair']==first1['pending_pair']
    times=[('pre_low_load','old_low_release_s'),('pre_flight_onset','flight_onset_retrospective_s'),('pre_flight_confirmation','flight_confirmation_available_s')]
    y={}
    for key,k in times:
        if a[k] is None or b[k] is None:continue
        stop=min(a[k],b[k]);x,act=port(parent/branch0,stop);z,bct=port(parent/branch1,stop)
        if len(x)!=len(z) or len(act)!=len(bct) or not np.array_equal(x[:,0],z[:,0]) or not np.array_equal(act[:,0],bct[:,0]):
            raise ValueError('Paired physical clock arrays differ before registered bound')
        if not len(x) or not len(act):continue
        y[key]=dict(control_ticks=len(x),native_steps=len(act),through_exclusive_s=stop,initial_qpos_qvel_exact=bool(np.array_equal(x[0,1:38],z[0,1:38])),
                    max_applied_position_difference_rad=float(np.max(np.abs(x[:,38:50]-z[:,38:50]))),
                    max_native_total_torque_difference_Nm=float(np.max(np.abs(act[:,13:25]-bct[:,13:25]))),
                    max_native_GRF_difference_N=float(np.max(np.abs(act[:,25:37]-bct[:,25:37]))))
    discrete=first0['option']!=first1['option']
    delta=y.get('pre_low_load',{})
    return dict(usable=bool(y),common_source_sha256=a['source_prefix'],arms=[branch0,branch1],
                common_native_mode_and_clock=initial_receipts_agree,first_options=[first0['option'],first1['option']],
                first_bias_m=[first0['bias_m'],first1['bias_m']],same_device_solver='CPU',
                pre_drop_discrete_action_measurably_executed=bool(initial_receipts_agree and discrete and delta.get('initial_qpos_qvel_exact') and
                    delta.get('max_applied_position_difference_rad',0)>1e-5 and delta.get('max_native_total_torque_difference_Nm',0)>1e-3),
                screens=dict(position_rad=1e-5,torque_Nm=1e-3,meaning='numerical reporting resolution, not task acceptance or physical hard limits'),
                response=y)

def run(final=False):
    cases={};ledger=[];pairs=[]
    for parentname in parents():
        parent=JOBS/parentname;regfile=parent/'support/registration.json'
        if not regfile.is_file():continue
        reg=read(regfile);pref=native_prefix(parent/'support',reg)
        for arm in ('A0C0','A0C1','A1C0','A1C1'):
            path=parent/arm/'result.json'
            if not path.exists():continue
            r=read(path)
            if 'query_end_s' not in r:continue
            row=replay(path.parent,r,reg)
            row.update(parent=parentname,arm=arm,case=reg['initialization']['case'],material=reg['initialization']['specimen'],native_prefix_verified=pref)
            cases.setdefault(parentname,{})[arm]=row;ledger.append([parentname,arm,sha(path)])
        for a,b in [('A0C0','A0C1'),('A1C0','A1C1')]:
            if a in cases.get(parentname,{}) and b in cases[parentname]:
                p=measured_pair(parent,a,b,cases[parentname]);p.update(parent=parentname,case=reg['initialization']['case']);pairs.append(p)
    vals=[r for rows in cases.values() for r in rows.values()]
    counted=[r for r in vals if r.get('native_samples')]
    have=[r for r in counted if r['new_later_RR_confirmed']]
    actual=[p for p in pairs if p.get('pre_drop_discrete_action_measurably_executed')]
    fingerprint=hashlib.sha256(json.dumps(ledger,sort_keys=True).encode()).hexdigest()
    result=dict(version=VERSION,source_set_sha256=fingerprint,code_sha256=sha(Path(__file__)),clock_sha256=sha(ROOT/'scripts/w63/fr_causal_epoch.py'),
        planned_P2=64,sealed_P2=len(vals),unsealed_P2=64-len(vals),native_eligible=len(counted),distinct_supports=len({r['source_prefix'] for r in counted}),
        reported_native_40ms_source=sum(bool(r['native_prefix_verified'].get('meets_native_40ms')) for r in counted),
        complete_pre_flight_intrusions=sum(r['early_intruder'] is not None for r in counted),
        matched_first_options=len(pairs),pre_drop_discrete_authority_pairs=len(actual),pre_drop_authority_cases=sorted({p['case'] for p in actual}),
        available_at_confirmed_clock=sum(r.get('flight_confirmation_available_s') is not None for r in counted),
        qualifying_RR_after_causal_confirmation=len(have),qualifying_cases=sorted({r['case'] for r in have}),
        changed_visibility_during_actual_issued_options=sum(r['choices_made_while_old_released_new_unconfirmed'] or 0 for r in counted),
        frozen_choice_completions=sum(r['frozen_route_success'] for r in counted),frozen_revisit_score_adjustments=0,
        issued_new_physics_steps=0,formal_used=0,formal_eligibility_modified=False,new_controller_closed_loop_measured=False,
        native_rows=cases,matched_pairs=pairs,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    snapshot=OUT/('evidence-'+fingerprint[:16]+'.json')
    if not snapshot.exists():write(snapshot,result)
    if final:write(JOBS/END/'receipt.json',dict(id=END,source_set=fingerprint,evidence=str(snapshot),closed_P2=len(vals),planned_P2=64,physics_steps=0,used=0))
    print(json.dumps({k:v for k,v in result.items() if k not in ('native_rows','matched_pairs')}))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--complete-development',action='store_true')
    a=p.parse_args();run(a.complete_development)
