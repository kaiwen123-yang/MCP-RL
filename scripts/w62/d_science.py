"""Settle the registered D matrix from native case results and the actual common clock."""
import argparse
import base64
from collections import Counter
from datetime import datetime
from functools import lru_cache
import hashlib
import io
import fcntl
import os
import json
from pathlib import Path
import sqlite3
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'work/w62/d-science'
RAW_BASE=ROOT/'work/w62/runtime-c15c774e7709/work/w62-results'
X_BASE=ROOT/'work/w62/runtime-d80f11c1597f/work/w62-results'
POOL=Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs')
ARCH=Path('/root/autodl-tmp/.mcp-rl-w62-closed-20261130')
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control')
DATA=ROOT/REL
OUT=DATA/'d-scientific-outcome.json'
sys.path.insert(0,str(ROOT/'scripts'))
from w62.d_measure import measure
from w62.d_failed_wbc import analyze as replay_wbc, infeasibility_certificate
from w62.d_accounting import summarize as scientific_findings
SPEC=json.loads((ROOT/'experiments/terrain_memory/w62/d-dynamics.json').read_text())
METHODS=SPEC['methods']
REDUCER=hashlib.sha256((ROOT/'scripts/w62/d_measure.py').read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.pending')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def identity(method,dist,case,level):
    base=method=='base' and dist=='nominal'
    label='w62-c0-d80f11c159' if base else f'w62-d-{method}-{dist}-c15c774e77'
    name=f'{label}-{case.lower()}-{level.lower()}'
    stage=(X_BASE if base else RAW_BASE)/label
    return name,stage,base


def archive_members(raw):
    prefix=str(raw)+'/'
    found={}
    for d in sorted(ARCH.glob('batch-*')):
        if not (d/'H-client-final.json').is_file():continue
        src=d/'source.sqlite'
        with sqlite3.connect(src.as_uri()+'?mode=ro',uri=True) as db:
            rows=db.execute('select path,n,h,status from files where path>=? and path<?',(prefix,str(raw)+'0'))
            for p,n,h,st in rows:
                found[p[len(prefix):]]=dict(bytes=n,sha256=h,batch=d.name,status=st)
    return found


@lru_cache(maxsize=128)
def native_meta(name,stage,method,dist,case,level):
    path=stage/'episodes'/(name+'.json')
    d=read(path);resolved=path.with_name(name+'-resolved.json');params=read(resolved)
    native=d['w54_f_recording'];raw=stage/'raw'/name
    files=[]
    def add(file,role,size=None,checksum=None):
        files.append(dict(name=file,role=role,bytes=size,sha256=checksum))
    add('trajectory.npz','trajectory',d['trajectory']['size'],d['trajectory']['sha256'])
    for f in d['chunks']:
        if f['stream']=='physical':add(Path(f['path']).name,'physical',f['size'],f['sha256'])
    for c in native['control_chunks']:add('w55-f/'+c['path'],'control',c['size'])
    add('w55-f/contact-events.jsonl','events')
    wrong=[a['name'] for a in files if not (raw/a['name']).is_file()]
    archived=archive_members(raw) if wrong else {}
    for a in files:
        p=raw/a['name'];a['online_at_request']=p.is_file();owner=archived.get(a['name'])
        if owner:
            if a['bytes'] is not None and a['bytes']!=owner['bytes']:raise ValueError('H length differs '+str(p))
            if a['sha256'] is not None and a['sha256']!=owner['sha256']:raise ValueError('H digest differs '+str(p))
            a.update(bytes=owner['bytes'],sha256=owner['sha256'],H_batch=owner['batch'])
        elif p.is_file():
            if a['bytes'] is None:a['bytes']=p.stat().st_size
    progress=d.get('stage_progress',{})
    request=dict(attempt=name,raw=str(raw),native_result=str(path),native_result_sha256=sha(path),
        source_commit=d['source_commit'],case_key=d['case_key'],case=case,stage=level,method=method,disturbance=dist,
        full_duration_s=d['simulation_s'],physical_samples=d['physical_samples'],physical_columns=d['physical_columns'],
        expected_controller_ticks=sum(c['samples'] for c in native['control_chunks']),physical_dt=params['physics_dt_s'],
        control_dt=params['logical_feedback_dt_s'],torque_range=params['actuator_forcerange'],mass_kg=params['mass_kg'],
        perturbation=SPEC['disturbances'][dist],transitions=d['transitions'],first_completion_s=d.get('first_completion_s'),
        traversal=progress.get('material_traversal',{}),files=files,reducer_sha256=REDUCER)
    request['input_spec']=digest([name,request['native_result_sha256'],REDUCER])
    return request,d


def preserve_measurement(packet,origin):
    key=packet['attempt'];tag=packet['input_spec']
    if not key.startswith(('w62-d-','w62-c0-d80f11c159-')) or Path(key).name!=key:raise ValueError('Unknown D native identity')
    folder=CACHE/'measured'/key;folder.mkdir(exist_ok=True,parents=True)
    with (folder/'reduce.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        _save_measurement(packet,origin,key,tag)


def _save_measurement(packet,origin,key,tag):
    if not key.startswith(('w62-d-','w62-c0-d80f11c159-')) or Path(key).name!=key or len(tag)!=64:raise ValueError('Unknown D computation')
    if packet['reducer_sha256']!=REDUCER:raise ValueError('Different reducer revision')
    target=CACHE/'measured'/key
    prior=read(target/'windows.json') if (target/'windows.json').is_file() else {}
    if prior.get('input_spec')!=tag:prior={}
    target.mkdir(parents=True,exist_ok=True)
    curves=base64.b64decode(packet.pop('curve_npz_base64'))
    with np.load(io.BytesIO(curves),allow_pickle=False) as curve:
        for end in packet['windows']:
            tmp=target/('mechanical-'+end+'.pending.npy')
            np.save(tmp,curve[end]);tmp.replace(target/('mechanical-'+end+'.npy'))
    union={**prior.get('windows',{}),**packet['windows']}
    reads={**prior.get('read_scope',{}),**{w:dict(origin=origin,input_files=packet['verified_input_files'],
        input_bytes=packet['verified_input_bytes'],member_manifest_sha256=packet['input_member_manifest_sha256'],
        python=packet['python'],numpy=packet['numpy'],source_batches=packet.get('source_batches',[])) for w in packet['windows']}}
    write(target/'windows.json',dict(attempt=key,input_spec=tag,windows=union,read_scope=reads))


def cache_for(meta):
    p=CACHE/'measured'/meta['attempt']/'windows.json'
    if not p.is_file():return {}
    d=read(p)
    return d if d['input_spec']==meta['input_spec'] else {}


def at_exposure(name,end,requested,column):
    a=np.load(CACHE/'measured'/name/('mechanical-'+end+'.npy'))
    k=min(int(np.searchsorted(a[:,column],requested,side='left')),len(a)-1)
    if k and a[k,column]>a[k-1,column]:
        f=float(np.clip((requested-a[k-1,column])/(a[k,column]-a[k-1,column]),0.,1.))
        v=a[k-1]+f*(a[k]-a[k-1])
    else:v=a[k]
    return dict(moving_path_m=float(v[0]),actual_moving_s=float(v[2]),absolute_joint_work_J=float(v[1]),
                work_J_per_m=float(v[1]/v[0]) if v[0]>0 else None)


def compact_stage(d):
    keys=('attempt','case_key','source_commit','physical_samples','simulation_s','wall_s','stage_status','reason','success',
          'original_mission_success','sustained_execution_success','first_completion_s','arrivals','completed_round_trips',
          'final_stable_s','final_origin_distance_m','final_heading_error_rad','min_body_height_m','max_x_m','max_abs_torque_Nm',
          'max_joint_limit_excess_rad','stage_progress','qualification','timing')
    return {k:d.get(k) for k in keys}


def scan():
    rows={};records={};groups={}
    for level in ('E30','E60'):
        for dist in SPEC['disturbances']:
            for case in SPEC['cases']:
                group=f'{dist}/{case}/{level}';members={};groups[group]=members
                for method in METHODS:
                    name,stage,base=identity(method,dist,case,level)
                    code=f'{method}/{dist}/{case}/{level}'
                    row=dict(attempt=name,method=method,disturbance=dist,case=case,stage=level,
                             reused_same_W62_nominal=base)
                    rows[code]=row;members[method]=row
                    result=stage/'episodes'/(name+'.json');lease=POOL/(name+'.json')
                    old=rows.get(f'{method}/{dist}/{case}/E30') if level=='E60' else None
                    state=read(lease) if lease.exists() else {}
                    if result.is_file() and state.get('state')=='ended':
                        r=read(result);row.update(status='closed',stage_status=r['stage_status'],clock_s=r['simulation_s'],physical_steps=r['physical_samples'])
                        records[name]=(stage,r)
                    elif state.get('state') in ('waiting','running'):
                        row.update(status='waiting_for_shared_lease' if state['state']=='waiting' else 'running',lease_owner=state['owner_pid'],pid=state.get('pid'))
                    elif state.get('state')=='ended':
                        row.update(status='interrupted_before_native_result',exit_code=state.get('exit_code'))
                    elif old and old.get('status') in ('closed','interrupted_before_native_result') and old.get('stage_status')!='passed':
                        row.update(status='blocked_own_E30',predecessor=old['attempt'])
                    elif old and old.get('stage_status')!='passed':row.update(status='awaiting_own_E30',predecessor=old['attempt'])
                    else:row.update(status='eligible_unstarted')
    packed={};pending={};replays={}
    for label,members in groups.items():
        closed=[r for r in members.values() if r['status']=='closed']
        actual=[r for r in closed if r['clock_s']>0]
        for row in closed:
            if row['clock_s']>0:continue
            name=row['attempt'];stage,d=records[name];p=DATA/'delivery'/(name+'.json')
            row['native']=compact_stage(d)
            row['evidence']=dict(archive_status=read(p).get('status') if p.is_file() else 'no_released_native_stream',receipt=str(p.relative_to(ROOT)))
            row['zero_exposure_reason']=d.get('error') or d['reason']
        terminal=all(r['status'] in ('closed','blocked_own_E30','interrupted_before_native_result') for r in members.values())
        common=min((x['clock_s'] for x in actual),default=None) if terminal else None
        comparisons={};group_covered=True
        for row in actual:
            name=row['attempt'];stage,d=records[name]
            request,d=native_meta(name,stage,row['method'],row['disturbance'],row['case'],row['stage'])
            raw=Path(request['raw']);ends={round(d['simulation_s'],6)}
            if common is not None:ends.add(round(common,6))
            cache=cache_for(request)
            missing=[t for t in sorted(ends) if f'{t:.6f}' not in cache.get('windows',{})]
            receipt=DATA/'delivery'/(name+'.json'); rep=read(receipt) if receipt.exists() else {}
            row['native']=compact_stage(d)
            row['evidence']=dict(attempt_result=str(stage/'episodes'/(name+'.json')),result_sha256=request['native_result_sha256'],
                resolved_case_key=d['case_key'],archive_status=rep.get('status','waiting_for_delivery'),receipt=str(receipt.relative_to(ROOT)),
                assets=[{k:a.get(k) for k in ('name','asset_id','size','digest','url','release_id')} for a in rep.get('assets',[])])
            if missing:
                request=dict(request,ends=missing,files=[dict(f,online_at_request=(raw/f['name']).is_file()) for f in request['files']])
                if any(not f['online_at_request'] and 'H_batch' not in f for f in request['files']):
                    latest=archive_members(raw)
                    for f in request['files']:
                        if f['name'] in latest:
                            a=latest[f['name']]
                            if f.get('sha256') and f['sha256']!=a['sha256']:raise ValueError('H origin changed: '+f['name'])
                            f.update(bytes=a['bytes'],sha256=a['sha256'],H_batch=a['batch'])
                if all(f['online_at_request'] for f in request['files']):
                    packet=measure(request,lambda f:(raw/f['name']).read_bytes())
                    preserve_measurement(packet,'D57 native direct')
                    cache=cache_for(request)
                else:
                    pending[name]=request
                    row['source_pending']=dict(missing_windows=missing,native_missing=sum(not (raw/i['name']).is_file() for i in request['files']),
                        H_catalogued_inputs=sum('H_batch' in i for i in request['files']),requested_inputs=len(request['files']),
                        needed_from_retained_sources=[i['name'] for i in request['files'] if not i['online_at_request'] and 'H_batch' not in i])
            full=f"{d['simulation_s']:.6f}"
            if full in cache.get('windows',{}):
                row.update(measured_full=cache['windows'][full],provenance=cache['read_scope'][full])
            qp=CACHE/'qp'/(name+'.json')
            if d['stage_status']=='technical_interruption':
                if not qp.exists() and (raw/'w55-f/solver-failure.json').is_file():
                    write(qp,replay_wbc(raw,receipt))
                if qp.exists():
                    q=read(qp)
                    if q.get('available'):
                        if not q['LP_hard_rows']['success'] and 'infeasibility_certificate' not in q and (raw/'w55-f').is_dir():
                            q['infeasibility_certificate']=infeasibility_certificate(raw)
                            q['no_primal_solution_scope']='OSQP primal-infeasible returns a certificate/sentinel instead of a physical solution. Large mapped residuals in stored solver statistics do not represent an executed force, command, or pose.'
                            write(qp,q)
                        import platform
                        fdir=raw/'w55-f'
                        q['actual_source_host']=platform.node();q['replay_interpreter']=sys.executable
                        q['native_cpu_backend']=d['w54_f_recording']['backend']
                        q['source_current']=dict(matrix_directory=str(fdir),online_all_three=all((fdir/k).is_file() for k in q['native_matrix_files']))
                        if fdir.is_dir():q['source_current']['filesystem_dev']=fdir.stat().st_dev
                        q['published_parts']=row['evidence']['assets']
                        prior=q.get('last_prior_primal')
                        if prior and 'actual_qacc' in prior:prior['previous_solved_qacc']=prior.pop('actual_qacc')
                    replays[name]=q
                else:
                    replays[name]=dict(available=False,native_error=d.get('error'),raw=str(raw),release_receipt=str(receipt),
                         scope='Native WBC matrix not yet located for this interruption; stored native error, release and source are retained.')
            if common is not None:
                t=f'{common:.6f}'
                if t in cache.get('windows',{}):
                    comparisons[row['method']]=dict(measured=cache['windows'][t],provenance=cache['read_scope'][t])
                else:group_covered=False
        cohort=dict(physical_cells=len(actual),full_disposition_known=terminal,planned_methods=METHODS,
                    instances=members.get('base',{}).get('case'),eligible_exposure_s=common,
                    common_complete=terminal and group_covered and bool(actual),by_method=comparisons)
        if cohort['common_complete']:
            distance=min(v['measured']['motion']['path_m'] for v in comparisons.values())
            motion_time=min(v['measured']['motion']['actual_s'] for v in comparisons.values())
            cohort.update(common_moving_distance_m=distance,common_active_motion_time_s=motion_time)
            for method,v in comparisons.items():
                name=members[method]['attempt'];end=f'{common:.6f}'
                v['equal_distance_work']=at_exposure(name,end,distance,0)
                v['equal_motion_time_work']=at_exposure(name,end,motion_time,2)
                z=v['measured']
                v['matched_metrics']=dict(planar_velocity_RMSE_m_s=z['tracking']['moving_velocity_vector_RMSE_m_s'],
                    min_body_z_m=z['tracking']['minimum_base_z_m'],tilt_RMS_rad=z['tracking']['moving_tilt_RMS_rad'],
                    peak_measured_normal_N=max(z['force']['measured_leg_peak_N']),early_touchdown=z['contact']['touchdown']['early_5kHz'],
                    late_touchdown=z['contact']['touchdown']['late_5kHz'],impact_p95_N=z['contact']['impact']['peak_20ms_N']['p95'],
                    force_rise_p95_N_per_s=z['contact']['impact']['mean_rise_to_peak_N_per_s']['p95'],
                    bearing_rolling_slip_m=z['contact']['bearing_rolling_slip_integral_m'],
                    off_support_while_planned_foot_s=z['contact']['planned_without_observed_foot_s'],
                    stance_bearing_loss=z['contact']['bearing_recovery']['losses_during_planned_stance'],
                    hard_joint_saturation_fraction=z['actuator']['near_hard_limit_fraction'],
                    mapped_command_error_RMS_rad=z['actuator']['controller_mapped_vs_applied_q_RMS_rad'],
                    actual_joint_torque_RMS_Nm=z['actuator']['measured_RMS_Nm'],
                    end_to_end_feedback_p95_ms=z['timing']['end_to_end_feedback_ms']['p95'],
                    moving_distance_m=z['motion']['path_m'],moving_s=z['motion']['actual_s'],
                    equal_path_work_J=v['equal_distance_work']['absolute_joint_work_J'],
                    equal_active_time_work_J=v['equal_motion_time_work']['absolute_joint_work_J'])
                if abs(members[method]['clock_s']-common)<1e-7:
                    v.pop('measured');v['full_window_reference']=method+'/'+label
            if 'base' in comparisons:
                baseline=comparisons['base']['matched_metrics']
                for method,v in comparisons.items():
                    if method=='base':continue
                    v['difference_from_same_case_base']={k:val-baseline[k] if val is not None and baseline[k] is not None else None for k,val in v['matched_metrics'].items()}
        packed[label]=cohort
    spec_path=next((ROOT/'experiments/terrain_memory/w62').glob('d-dynamics.json'))
    counts=Counter(r['status'] for r in rows.values());native=[r for r in rows.values() if r['status']=='closed']
    active=counts['running']+counts['waiting_for_shared_lease']
    out=dict(schema='w62_D_registered_disturbance_science_v1',source_protocol='experiments/terrain_memory/w62/d-dynamics.json',protocol_sha256=sha(spec_path),
        frozen_D_runtime='c15c774e7709474598230760e77bd1942dd6cfbd',nominal_reference_runtime='d80f11c1597f85fdc75ba9ce04d15f4c95c7625f',
        planned=dict(E30=50,maximum_conditional_E60=50,methods=METHODS,disturbances=list(SPEC['disturbances']),case=['A','B']),
        actual=dict(native_closed=len(native),new_D_closed=sum(not r['reused_same_W62_nominal'] for r in native),
         reused_W62_C0=sum(r['reused_same_W62_nominal'] for r in native),by_stage_outcome={l:dict(Counter(r['stage_status'] for r in native if r['stage']==l)) for l in ('E30','E60')},
         distinct_new_D_physical_steps=sum(r['physical_steps'] for r in native if not r['reused_same_W62_nominal']),
         measured_full_case_count=sum('measured_full' in r for r in native),
         measured_full_by_source=dict(Counter(r['provenance']['origin'] for r in native if r.get('provenance'))),matched_groups_complete=sum(g['common_complete'] for g in packed.values()),
         awaiting_H_reduction=len(pending),cell_dispositions=dict(counts)),
        disturbance_protocol=SPEC['disturbances'],design=dict(source_artifact=SPEC['phase_basis_source'],sha256=SPEC['phase_basis_sha256'],
             original_design_intervals=SPEC['frozen_w61_periodic']['design_intervals'],used_samples=SPEC['frozen_w61_periodic']['used_samples'],basis_rank=2,
             cycle_phase='FR+RL committed lift; two Fourier harmonics',fit_and_test='Original W61 fixed-design fit kept frozen. D field proportions are observed control opportunities and nonzero actions, not disturbance-label classification.',
             observability='Per-run active correction, chart ranks, contact opportunities, clocks; input class prediction has no registered label estimator.'),
        scientific_measurement=dict(clocks='MuJoCo 0.2 ms force-evaluation/end clocks; 2 ms feedback and mapped commands; D57 synchronous timing.',
            exposure='All recorded successful and failed windows retained. Compare the five registered cells with terminal dispositions at min observed positive physical duration; conditionally blocked and pre-physics outcomes remain in the denominator.',
            distance='Integral of moving planar base displacement over outbound, turn, return. Compare exact equal path distance and equal active time separately by interpolation of the last 2 ms interval. Joint mechanical work is sum(abs(actual joint torque * actual joint speed)) on the 500 Hz movement samples.',
            contact='Native Fz>1N contact onset. A complete next 100 force samples (20ms) defines the impact peak. Rise time/slope are measured from the preceding sub-threshold sample to the first maximum. Confirmed controller touchdown is separately matched to each committed 0.20 s swing.',
            slip='500 Hz measured spherical rolling-contact point tangential speed integrated at >1N on movement. Separate 5 kHz geom-centre travel is provided.',
            force='Per-leg force and net vertical reference shortfall integrals are time-weighted. Gravity includes imposed sustained load on non-initial phases. Dynamic gravity shortfall includes inertial response; requested-wrench shortfall uses the issued controller request.',
            bearing='Recorded load-bearing loss during consecutive scheduled stance ticks, with outgoing transfer (positive transfer ramp) and other losses separate. Recovery is timed to the next observed bearing tick before a lift or common window edge.',
            correction='The bias and phase observer updates from actual same-chart successor ticks. Report nonzero linear/angular task correction, observed FR/RL phase origins and rank visits; the registered controller has no disturbance classifier.',
            raw_actuator='Actual 5 kHz actuator force range, tolerance 1e-6 Nm; independent unclipped-PD exceedance. Predicted 10-substep held torque vs measured, with separate mapped/applied q at 2ms.',
            return_recovery='Original far/turn/return/terminal stand/complete events and original stage judge. Measured same-stance bearing regain is separate; there is no disturbance-removal recovery interval for continuous step perturbations.',
            timing_scope='Feedback as measured on D57, including actual native control path; transform+setup+solve+mapping and allocation distinguished. Offline postprocessing integrates zero new robot steps.',
            H_reader='Previously verified H archive members are read and SHA-checked per native file. Host and NumPy version accompany each numerical reduction.'),
        solver_replays=replays,cells=rows,matched_groups=packed,reducer_source_sha256=REDUCER,physical_substeps_added_by_reduction=0,
        status=('all_eligible_science_settled' if len(native)+counts['blocked_own_E30']+counts['interrupted_before_native_result']==100 and not pending and not active and
                all(r['evidence']['archive_status']=='verified' if r['clock_s']>0 else bool(r['evidence'].get('receipt')) for r in native) else 'executing_or_awaiting_constituent_evidence'))
    out['scientific_findings']=scientific_findings(out)
    return out,pending


def main(watch):
    import fcntl
    CACHE.mkdir(exist_ok=True,parents=True)
    dependencies=[Path(__file__),*(Path(__file__).with_name(n) for n in ('d_accounting.py','d_measure.py','d_failed_wbc.py'))]
    loaded=tuple(sha(p) for p in dependencies)
    with (CACHE/'science.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            out,pending=scan();mark=digest(out)
            old=read(OUT) if OUT.is_file() else {}
            if old.get('event_id')!=mark:
                out.update(asof=now(),event_id=mark)
                write(OUT,out)
                print(out['asof'],out['actual'],flush=True)
            write(CACHE/'pending.json',dict(reducer_sha256=REDUCER,queries=pending,settled=out['status']=='all_eligible_science_settled'))
            if not watch or out['status']=='all_eligible_science_settled':break
            if tuple(sha(p) for p in dependencies)!=loaded:
                os.execv(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve()),'--watch'])
            time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');parser.add_argument('--accept-H',action='store_true');parser.add_argument('--mixed-H',action='store_true')
    a=parser.parse_args()
    if a.mixed_H:
        request=json.loads(sys.stdin.buffer.readline());names={x['name'] for x in request['files'] if x.get('stream_H')}
        raw=Path(request['raw'])
        if not raw.resolve().is_relative_to(ROOT/'work/w62') or request['reducer_sha256']!=REDUCER:raise ValueError('Mixed native reader identity mismatch')
        def read_mixed(item):
            if item['name'] in names:return sys.stdin.buffer.read(item['bytes'])
            return (raw/item['name']).read_bytes()
        pack=measure(request,read_mixed);pack['source_batches']=sorted({x['H_batch'] for x in request['files'] if x.get('stream_H')})
        preserve_measurement(pack,'D57 native + H verified members streamed directly to D57 memory')
    elif a.accept_H:
        packet=json.load(sys.stdin);preserve_measurement(packet,'H verified native members, read-only Windows CPU reduction')
    else:main(a.watch)
