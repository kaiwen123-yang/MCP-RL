"""Publish closed X/D trials directly from D57, preserving the live physics and its evidence."""
import argparse
import fcntl
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import publish_s1_w59 as delivery
from render_s1_go2_r12 import PHASES
import render_s1_go2_r12 as movie

RUNS=Path('/root/autodl-tmp/MCP-RL-w62-control/work/w62')
POOL=Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs')
STATE=Path('/root/autodl-tmp/MCP-RL-w62-control/results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control')
TAG='w62-research'


def read(p):
    return json.loads(p.read_text())


def write(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)


def path_sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def configure():
    delivery.STATE=STATE;delivery.WORK=RUNS;delivery.TAG=TAG
    delivery.release.SMALL=STATE;delivery.release.ROOT=ROOT;delivery.release.TAG=TAG
    if not (STATE/'release.json').exists():
        row=json.loads(delivery.github('api',f'repos/{delivery.release.REPO}/releases/tags/{TAG}'))
        write(STATE/'release.json',dict(databaseId=row['id'],url=row['html_url'],tagName=row['tag_name'],targetCommitish=row['target_commitish']))
    os.environ['IMAGEIO_FFMPEG_EXE']='/usr/bin/ffmpeg'


def action_samples(raw,video,result):
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=nb_frames,avg_frame_rate,time_base,duration:frame=best_effort_timestamp','-of','json',str(video)]))
    pts=np.array([int(f['best_effort_timestamp']) for f in probe['frames']])
    stream=probe['streams'][0]; tb=Fraction(stream['time_base'])
    with np.load(raw/'trajectory.npz') as trace:
        t=trace['time'];q=trace['qpos'];grf=trace['actual_grf'];phase=trace['phase']
        v=trace['qvel'];work=trace['torque'];vref=trace['command_velocity'];rf=trace['feet_velocity']
        normal=trace['nonfoot_ground_force']
    ix=np.unique(np.r_[np.searchsorted(t,np.arange(0,t[-1],1/30)),len(t)-1])
    if len(pts)!=len(ix) or not np.all(np.abs(pts*float(tb)-np.arange(len(pts))/30)<=float(tb)):
        raise ValueError('Rendered timestamps disagree with 30 fps recorded physical grid')
    motion=np.array([PHASES[int(p)] in ('outbound','return','turn') for p in phase])[:-1]
    dt=np.diff(t)
    dist=float((np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)*motion).sum())
    motion_dt=dt*motion
    peaks=float(np.max(grf[:,:,2]))
    positions=np.hypot(q[:,0],q[:,1])
    targets=[0,int(np.argmax(q[:,0])),int(np.argmax(grf[:,:,2].max(1))),len(t)-1]
    targets+=list(np.flatnonzero(np.diff(phase)!=0)+1)
    samples=[]
    for j in sorted(set(int(np.argmin(abs(t[ix]-t[i]))) for i in targets)):
        i=ix[j]
        samples.append(dict(frame=j,pts_s=float(pts[j]*tb),physics_s=float(t[i]),phase=PHASES[int(phase[i])],
                body_xyz_m=q[i,:3].tolist(),measured_normal_N=grf[i,:,2].tolist()))
    w=float((np.abs(work[:-1]*v[:-1,6:]).sum(1)*motion_dt).sum())
    return dict(first_pts_s=float(pts[0]*tb),last_pts_s=float(pts[-1]*tb),time_base=str(tb),frames=len(pts),
                physical_last_s=float(t[-1]),stage_final_record_s=result['simulation_s'],pts_event_samples=samples,
                moving_s=float(motion_dt.sum()),moving_distance_m=dist,absolute_joint_work_moving_J=w,
                work_per_traversed_m_J=w/dist if dist else None,tracking_ise_moving=float((np.sum((v[:-1,:2]-vref[:-1,:2])**2,axis=1)*motion_dt).sum()),
                peak_foot_normal_N=peaks,peak_nonfoot_force_N=float(np.max(np.linalg.norm(normal,axis=1))),
                bearing_slip_integral_m=float(((grf[:-1,:,2]>1.)*np.linalg.norm(rf[:-1,:,:2],axis=2)*motion_dt[:,None]).sum()),
                result_stage=result.get('stage_status'),success=result.get('success'))


def control_metrics(raw):
    totals=dict(rows=0,allocation_boundary_solves=0,observed_soft_forces=0,observed_within_common_bound=0,
                maximum_unbounded_normal_N=None,maximum_absolute_wrench_slack=None,worst_roundoff_N=None,
                d_changed_output_rows=0,solver_total_cpu_wall_s=0.)
    for p in sorted((raw/'w55-f').glob('control-*.npz')):
        with np.load(p) as a:
            totals['rows']+=len(a['time'])
            if 'w62_caps_N' not in a:continue
            caps=a['w62_caps_N'];observed=a['measured_grf'][:,:,2]
            on=np.isfinite(caps)&(caps>0)&a['active_wbc_contact'].astype(bool)
            totals['observed_soft_forces']+=int(on.sum())
            totals['observed_within_common_bound']+=int((on&(observed<=caps)).sum())
            totals['allocation_boundary_solves']+=int(np.count_nonzero(a['w62_allocation_iterations']))
            for name,vals in [('maximum_unbounded_normal_N',a['w62_unconstrained_target'][:,:,2]),
                              ('maximum_absolute_wrench_slack',np.abs(a['w62_wrench_slack'])),
                              ('worst_roundoff_N',a['w62_roundoff_N'])]:
                totals[name]=max(totals[name] or 0.,float(np.max(vals)))
            totals['solver_total_cpu_wall_s']+=float(sum(a[k].sum() for k in ('w62_setup_s','w62_solve_s','w62_transform_s','w62_map_s')))
            if 'w62_d_applied_acceleration_edit' in a:
                totals['d_changed_output_rows']+=int(np.count_nonzero(np.any(a['w62_d_applied_acceleration_edit']!=0,axis=1)))
    return totals


def process(result_path):
    name=result_path.stem
    publication=STATE/'delivery'/(name+'.json')
    if publication.is_file() and read(publication)['status']=='verified': return
    lease_path=POOL/(name+'.json')
    if not lease_path.is_file() or read(lease_path)['state']!='ended': return
    result=read(result_path); lease=read(lease_path)
    stage=result_path.parents[1]; raw=stage/'raw'/name
    resolved=result_path.with_name(name+'-resolved.json')
    if not (raw/'trajectory.npz').is_file():return
    movie.SMALL=result_path.parent;movie.LARGE=raw.parent
    visual=raw/'full-mission-material-overlay.mp4'
    if not (raw/'video-asset.json').is_file():
        movie.render(name,nvenc=True)
    video=action_samples(raw,visual,result)
    error_file=raw/'w55-f/normal-execution-error.json'
    qpcap=raw/'w55-f/solver-failure.json'
    detail=read(error_file) if error_file.is_file() else read(qpcap) if qpcap.is_file() else None
    stage_out=result.get('stage_status')
    if stage_out=='passed':kind='task_complete'
    elif error_file.exists():kind=detail['detail']['reason']
    elif qpcap.exists():kind='numerical_iteration_failure'
    elif result['reason'].startswith('material_domain'):kind='physical_material_domain_exit'
    elif result['reason'].startswith(('body_fall','invalid_contact')):kind='physical_fall/nonfoot'
    elif result['reason']=='execution_error':kind='technical_interruption'
    else:kind='task_unmet'
    compact=dict(attempt=name,source_runtime=lease['runtime'],source_commit=read(resolved)['source_commit'],
                 case_key=result['case_key'],stage=result.get('evaluation_stage'),case_identity=result.get('case_identity'),
                 reason=result['reason'],stage_status=stage_out,outcome=kind,error=result.get('error'),detail=detail,
                 clock_s=result['simulation_s'],physics_substeps=int(round(result['simulation_s']/.0002)),
                 wall_s=result['wall_s'],release_before_media=lease['slots_released_unix'],
                 pid=lease['pid'],slots=lease['slots'],admission=lease['resource_sample'],command=lease['command'],
                 video=video,control=control_metrics(raw),receipt=str(publication.relative_to(STATE)),
                 raw=str(raw),result_sha256=path_sha(result_path),resolved_sha256=path_sha(resolved))
    summary=STATE/'attempts'/(name+'.json')
    write(summary,compact)
    paths=[('episode',raw),('receipt/result.json',result_path),('receipt/resolved.json',resolved),
           ('receipt/contract.json',stage/(name+'-contract.json')),('receipt/summary.json',summary),('receipt/lease.json',lease_path)]
    actor=stage/'streams'/name
    if actor.is_dir():paths.append(('frozen-policy',actor))
    delivery.publish(name,paths,visual)
    print('delivery verified',name,flush=True)


def main(watch):
    configure()
    with (RUNS/'control-publication.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            closed=[]
            for p in RUNS.glob('runtime-*/work/w62-results/*/episodes/w62-*.json'):
                if p.stem.endswith(('-e30','-e60','-e300','-e600')):closed.append(p)
            for p in sorted(closed,key=lambda p:(read(p).get('simulation_s',0.),p.name)):
                process(p)
            if not watch:return
            time.sleep(25)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true')
    main(p.parse_args().watch)
