"""Frozen WBC matrix parity and a conditional same-route end-to-end measurement."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
import numpy as np
from w62_reduced import solve_reduced as reference
from w63 import reorient_perf_solver as impl
from w63.reorient_perf import BASELINE,ROOT
from w63.reorient_perf_ambient import JOB as AMBIENT
from w63.cd_qualify import save,sha

STORE=ROOT/'work/w63/jobs'
BENCH='perf-reorient-original-row-and-mapping'
MATCH='perf-reorient-matched-e30-queue-nominal-a'
def read(p):return json.loads(p.read_text())
def jobs(root):
    specs=[dict(id=BENCH,lane='perf',slots=1,scratch_gib=.05,deps=[BASELINE,AMBIENT],
                argv=[sys.executable,'-u','-m','w63.reorient_perf_bench','bench'])]
    p=STORE/BENCH/'receipt.json'
    if p.exists() and read(p)['promote_matched_e30']:
        specs.append(dict(id=MATCH,lane='perf',slots=1,scratch_gib=3.,deps=[BENCH],
                     argv=[sys.executable,'-u','-m','w63.reorient_perf_bench','matched']))
    return specs

def tuple_key(value):
    return tuple(tuple_key(i) for i in value) if isinstance(value,list) else value

def compute(files,repeat):
    impl.reset()
    results=[];order=('fresh','same_tick_svd','resident')
    for j,file in enumerate(files):
        with np.load(file) as z:
            P,q,A,lo,hi=[z[n] for n in ('P','q','A','low','high')];ref=z['reference_x']
            keys=[tuple_key(k) for k in json.loads(str(z['keys']))];settings=json.loads(str(z['settings']))
            px=z['previous_x'];previous=(px,dict(zip(keys,z['previous_y']))) if len(px) else None
            ref_stat=float(z['stationarity']);ref_budget=float(z['primal_tolerance']);status=int(z['reference_status'])
        rows={};idx=(repeat+j)%3
        for method in order[idx:]+order[:idx]:
            start=perf_counter_ns()
            if method=='fresh':
                x,duals,stat=reference(P,q,A,lo,hi,settings,previous,keys)
            else:
                x,duals,stat=impl.reduced(P,q,A,lo,hi,settings,previous,keys,resident=method=='resident')
            ns=perf_counter_ns()-start
            delta=x-ref
            # Native original WBC rows 6..17 are mean torque and 18..29 the held-start torque map.
            # At the same q,v the native applied pos delta is precisely Tstart @ delta / 60.
            torque=float(np.max(abs(A[18:30]@delta)));command=torque/60.;forces=float(np.max(abs(delta[-12:])))
            tolerance=stat['original_primal_tolerance']*(10 if stat['status_val']==2 else 1)
            dual_scale=settings['eps_abs']+settings['eps_rel']*max(np.linalg.norm(q,np.inf),np.linalg.norm(P@x,np.inf),1.)
            valid=(np.isfinite(x).all() and stat['status_val']==status and stat['physical_max_row_violation']<=tolerance and
                   stat['original_stationarity_inf']<=10*max(ref_stat,dual_scale) and command<=1.e-4 and forces<=.05)
            rows[method]=dict(wall_ns=ns,equivalence=bool(valid),qp_status=stat['status_val'],iterations=stat['iterations'],
                original_hard_violation=stat['physical_max_row_violation'],native_tolerance=tolerance,
                original_stationarity=stat['original_stationarity_inf'],original_recorded_stationarity=ref_stat,
                original_solution_delta_inf=float(np.max(abs(delta))),mapped_position_delta_inf_rad=command,
                start_total_PD_torque_delta_inf_Nm=torque,force_delta_inf_N=forces,
                operation=stat.get('workspace_operation','setup'),equality_rank=stat['equality_rank'],
                ambient_mapped_warm=stat['warm_primal'],transformation_s=stat['equality_transform_s'],
                setup_or_update_s=stat['setup_time_s'],solve_s=stat['solve_time_s'],map_s=stat['map_verify_s'])
        results.append(dict(repeat=repeat,tick=int(file.stem),methods=rows))
    return results

def bench():
    parent=read(STORE/BASELINE/'receipt.json');ambient=read(STORE/AMBIENT/'receipt.json')
    files=sorted((STORE/BASELINE/'wbc-inputs').glob('*.npz'));out=STORE/BENCH
    denom=len(files)
    runs=[r for repeat in range(3) for r in compute(files,repeat)]
    summary={}
    for method in ('fresh','same_tick_svd','resident'):
        rows=[r['methods'][method] for r in runs]
        walls=np.array([r['wall_ns'] for r in rows],dtype=float)
        summary[method]=dict(eligible=bool(rows) and all(r['equivalence'] for r in rows),
            actual_compared=len(rows),failed=sum(not r['equivalence'] for r in rows),
            setup_operations=sum(r['operation']=='setup' for r in rows),update_operations=sum(r['operation']=='update' for r in rows),
            total_wall_s=walls.sum()/1e9,p50_p95_p99_ms=(np.percentile(walls,[50,95,99])/1e6).tolist() if len(walls) else None,
            worst_command_delta_rad=max((r['mapped_position_delta_inf_rad'] for r in rows),default=None),
            worst_force_delta_N=max((r['force_delta_inf_N'] for r in rows),default=None),
            worst_stationarity=max((r['original_stationarity'] for r in rows),default=None))
    winner='fresh'
    if summary['fresh']['eligible']:
        for method in ('same_tick_svd','resident'):
            rec=summary[method];prev=summary[winner]
            if rec['eligible'] and rec['total_wall_s']<prev['total_wall_s'] and rec['p50_p95_p99_ms'][0]<prev['p50_p95_p99_ms'][0]:
                winner=method
    qualified=parent.get('passed') and parent.get('physics_steps')==150000 and denom==parent['measured_profile']['saved_wbc_input_count']
    layers=[name for name,ready in ambient['eligible'].items() if ready]
    promoted=bool(qualified and summary['fresh']['eligible'] and (winner!='fresh' or layers))
    npz=out/'paired-timing-records.json';save(npz,runs)
    rec=dict(id=BENCH,status='completed',wbc_variant=winner,ambient_resident_layers=layers,promote_matched_e30=promoted,
        baseline=BASELINE,baseline_result_sha256=sha(STORE/BASELINE/'receipt.json'),
        ambient_result_sha256=sha(STORE/AMBIENT/'receipt.json'),physics_steps=0,policy_updates=0,
        distinct_original_inputs=denom,paired_repetitions=3,order='rotated within input and repeat',
        release_rule='Fresh must replay the archived solve. All compared original statuses and native primal tolerances, 10x original KKT-scale limit, 1e-4 rad mapped command and 0.05 N force across all original inputs. Require lower median and total WBC time, or qualified faster ambient layer; no speed claim until matched end-to-end trajectory.',
        matched_study=summary,source_inputs={f.name:sha(f) for f in files},data_sha256=sha(npz),
        thresholds=dict(mapped_command_rad=1e-4,force_N=.05),deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    save(out/'receipt.json',rec)
    if promoted:
        subprocess.run([sys.executable,'-m','w63.schedule','register','w63.reorient_perf_bench','--prefix',MATCH],cwd=ROOT,check=True)

def matched():
    from w63 import reorient_perf as base
    import w62_reduced
    source=STORE/BENCH/'receipt.json';g=read(source)
    if not g['promote_matched_e30']:raise ValueError('No evidence qualifying a matched E30')
    mode=g['wbc_variant'];chosen=g['ambient_resident_layers']
    if mode=='same_tick_svd':
        from functools import partial
        w62_reduced.solve_reduced=partial(impl.reduced,resident=False)
    elif mode=='resident':
        w62_reduced.solve_reduced=impl.reduced
    impl.install_ambient(chosen)
    base.original(MATCH,'scripts/w63/reorient_perf_backend.py',['reorient_perf_solver','reorient_perf_ambient','reorient_perf_bench'])
    out=STORE/MATCH;r=read(out/'receipt.json');baseline=read(STORE/BASELINE/'receipt.json')
    profile=r.get('measured_profile',{});reference=baseline['measured_profile']
    def trajectory(raw):
        with np.load(Path(raw)/'trajectory.npz') as z:
            t=z['time'];q=z['qpos'];return dict(archive=str(Path(raw)/'trajectory.npz'),samples=len(t),
                    first_t=float(t[0]),last_t=float(t[-1]),distance_xy_m=float(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()),
                    endpoint_xy_m=q[-1,:2].tolist(),max_x_m=float(q[:,0].max()))
    complete=bool(r.get('passed') and baseline.get('passed') and r.get('physics_steps')==baseline['physics_steps']==150000)
    r.update(profile_role='new matched queue/nominal/A E30',gate_sha256=sha(source),wbc_variant=mode,ambient_resident_layers=chosen,
             baseline_source=baseline['source_commit'],same_qualification_complete=complete,
             baseline_trajectory=trajectory(baseline['raw']),candidate_trajectory=trajectory(r['raw']) if r.get('physics_steps',0)>0 else None,
             both_complete_end_to_end_ratio=reference['elapsed_task_wall_s']/profile['elapsed_task_wall_s'] if complete else None,
             full_5khz_evaluation_logging=True,baseline_control_ticks=reference['stages']['control.update_inclusive']['samples'],
             candidate_control_ticks=profile.get('stages',{}).get('control.update_inclusive',{}).get('samples'))
    save(out/'receipt.json',r)
if __name__=='__main__':
    {'bench':bench,'matched':matched}[sys.argv[1]]()
