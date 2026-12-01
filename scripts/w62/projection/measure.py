"""Run bounded GPU grids on distinct archived W62 training states and audit their physical predictions."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from common import CFG, FROOT, ROOT, WORK, REL, read, write, sha
from kernel import sweep
from system import assemble, factor, native_osqp

OUT=ROOT/REL
RAW=WORK/'sweeps'
GIB=2**30


def prepare(m):
    key=m['key'].replace('/','--')
    with np.load(WORK/'packets'/(key+'.npz')) as pack:
        a={k:pack[k] for k in pack}
    rows=[{k:v[i] for k,v in a.items()} for i in range(len(a['time']))]
    peers={(int(v['branch']),int(v['query_event']),int(v['offset'])):v for v in rows}
    for i,row in enumerate(rows):
        entry=m['rows'][i]
        row['matched']=bool(m.get('common_state') and entry['selection_same_prefix'] and int(row['offset'])==-1)
        peer=peers.get((1-int(row['branch']),int(row['query_event']),int(row['offset'])))
        if row['matched'] and peer is not None:
            row['other_action']=peer['issued'];row['other_mode']=peer['issued_mode']
            row['paired_cost']=float(peer['full_cost'])
        else:
            row['matched']=False
            row['other_action']=np.array([0.,0.,0.,.07]);row['other_mode']=0
        row['id']=entry['state']
    return rows


def witness(m,z):
    x=m['A']@z
    return float(np.maximum(np.maximum(m['lo']-x,x-m['hi']),0.).max())


def summarize(row,one,i):
    # The stricter absolute-unit test certifies a subset of the registered mixed tolerance.
    score=one['score'][i].max(axis=-1)  # worst registered response scenario
    violation=one['violation'][i].max(axis=-1)
    feasible=violation<=CFG['hard_absolute_tolerance']
    winner=[]
    for col in range(score.shape[1]):
        mask=feasible[:,col]
        winner.append(int(np.argmin(np.where(mask,score[:,col],np.inf))) if mask.any() else None)
    pair=[float(v) for v in score[:2,0]]
    scales=one['observed_force'][i].reshape(12,2,2,3,3)
    command=one['observed_command'][i].reshape(12,2,2,3,3)
    # Actual phases at 20 and 100 ms are available at the predecision origin. The
    # last model phase is 180 ms, so no 350 ms error is inferred by interpolation.
    errors=[]
    for t in (0,1):
        y=row['outcomes'][t]
        if row['offset']==-1 and np.all(np.isfinite(y)):
            errors.append(dict(ms=(20,100)[t],mapped_command_l2_rad=float(np.linalg.norm(command[:,0,0,1,t]-y[:12])),
                               wbc_force_l2_N=float(np.linalg.norm(scales[:,0,0,1,t]-y[12:24]))))
    return dict(state=row['id'],branch=int(row['branch']),offset=int(row['offset']),actual_common_start=row['matched'],
        certified_actions=feasible.sum(0).tolist(),minimum_max_constraint_error=violation.min(0).tolist(),winner=winner,
        candidate_count=len(score),present_cross_history_fraction=float(one['cross'][i].max()),outside_grid_fraction=float(one['outside'][i].max()),
        predicted_pair_scores=pair,physical_cost_difference=(float(row['full_cost']-row['paired_cost']) if row['matched'] else None),
        measured_force_command_errors=errors,registered_actual_action_admitted=bool(feasible[0,0]),
        registered_counter_action_admitted=bool(feasible[1,0]))


def execute(name,rows,chart,batch,benchmark):
    t0=time.perf_counter();models=[assemble(r,chart=='release') for r in rows]
    factors=[factor(m) for m in models];factor_s=time.perf_counter()-t0
    summaries=[];simulator_checks=[];attempts=0
    for i,(m,row) in enumerate(zip(models,rows)):
        if chart=='native' and row['offset']==-1 and (row['matched'] or i==0):
            status,z=native_osqp(m)
            reference=m['native_z']
            simulator_checks.append(dict(state=row['id'],status=status,observed_witness=witness(m,reference),
                    original_row_error=witness(m,z) if status in (1,2) else None,
                    native_force_l2_N=float(np.linalg.norm(z[18:]-reference[18:])) if status in (1,2) else None))
    start=time.perf_counter()
    for off in range(0,len(rows),batch):
        rs=rows[off:off+batch];fs=factors[off:off+batch]
        v=sweep(rs,fs,'cuda',chart);attempts+=v['attempts']
        for i,r in enumerate(rs):
            result=summarize(r,v,i); result['unperturbed_hard_residual']=witness(models[off+i],v['all_native'][i])
            summaries.append(result)
    torch.cuda.synchronize();gpu_s=time.perf_counter()-start
    compare=None
    if benchmark and rows:
        n=min(len(rows),2)
        t=time.perf_counter();cpu=sweep(rows[:n],factors[:n],'cpu',chart);cpu_s=time.perf_counter()-t
        t=time.perf_counter();gpu=sweep(rows[:n],factors[:n],'cuda',chart);torch.cuda.synchronize();small=time.perf_counter()-t
        compare=dict(states=n,programs=cpu['attempts'],device_CPU_thread_count=torch.get_num_threads(),
            measured_cpu_s=cpu_s,measured_GPU_s=small,elapsed_speedup=cpu_s/small,
            candidate_score_max_abs=float(np.max(np.abs(gpu['score']-cpu['score']))),
            native_force_max_abs_N=float(np.max(np.abs(gpu['all_native'][:,18:]-cpu['all_native'][:,18:]))),
            constraint_violation_max_abs=float(np.max(np.abs(gpu['violation']-cpu['violation']))))
    return dict(case_key=name,chart=chart,attempted_programs=attempts,source_states=len(rows),assemble_and_factor_wall_s=factor_s,
            gpu_end_to_end_s=gpu_s,rows=summaries,native_reference_comparisons=simulator_checks,matched_cpu_gpu=compare)


def refresh():
    pending=sorted((WORK/'manifests').glob('*.json'))
    infos=[(p.stem,read(p)) for p in pending]
    # Choose one measured history per actual development/training specimen and case
    # when both real signed branches issue exactly the same policy sequence.
    done={p.stem for p in RAW.glob('*.json')};inactive=set()
    for name,m in infos:
        if name in done and (m.get('first_distinct') is None) and read(RAW/(name+'.json')).get('sweeps'):inactive.add((m.get('specimen'),m.get('case')))
    for name,m in infos:
        if name in done:continue
        key=m.get('specimen'),m.get('case')
        if not m.get('sampled') or m.get('first_distinct') is None and key in inactive:
            write(RAW/(name+'.json'),dict(key=m['key'],source_manifest=sha(WORK/'manifests'/(name+'.json')),
               reason=m.get('unavailable','identical issued sequence; same-material registered representative already evaluated'),sweeps=[]))
            continue
        rows=prepare(m);need_benchmark=not any((OUT/'matched-device-comparison.json').parent.glob('matched-device-comparison.json'))
        free,total=torch.cuda.mem_get_info()
        # 196 constraints, 530 actions x 18 phase/scenario/history combinations;
        # ADMM uses at most ten simultaneous FP64 arrays of this dominant size.
        perstate=196*(530*18+1)*8*10+12*1024**2
        budget=min(int(CFG['gpu_window_gib']*GIB),free-int(CFG['spare_other_gpu_gib']*GIB))
        if budget<perstate:
            write(WORK/'admission.json',dict(state='waiting_for_GPU_room',free_B=free,budget_B=budget));return False
        torch.cuda.set_per_process_memory_fraction(CFG['gpu_window_gib']*GIB/total,0)
        batch=min(len(rows),max(1,int(.82*budget/perstate)));torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter();result=[execute(name,rows,chart,batch,need_benchmark) for chart in ('native','release')]
        rec=dict(key=m['key'],specimen=m['specimen'],case=m['case'],real_first_divergence=m.get('first_distinct'),
            real_support_hash=m['support_digest'],sampling_manifest=sha(WORK/'manifests'/(name+'.json')),row_batch=batch,
            unique_real_input_rows=len(rows),peak_gpu_allocated_B=torch.cuda.max_memory_allocated(),peak_gpu_reserved_B=torch.cuda.max_memory_reserved(),
            device=torch.cuda.get_device_name(),wall_s=time.perf_counter()-t,sweeps=result)
        write(RAW/(name+'.json'),rec)
        if m.get('first_distinct') is None:inactive.add(key)
        if need_benchmark:
            write(OUT/'matched-device-comparison.json',dict(key=name,source=sha(WORK/'packets'/(name+'.npz')),
                scope='identical original finite WBC programs including input transfer, finite iterations and result copy; excludes shared assembly',
                matched=[r['matched_cpu_gpu'] for r in result],absolute_units_witness_threshold=CFG['hard_absolute_tolerance']))
        summarize_run()
        print(name,len(rows),sum(r['attempted_programs'] for r in result),rec['peak_gpu_allocated_B']/GIB,rec['wall_s'],flush=True)
    return True


def summarize_run():
    cases=[]; total=0; pair=[]; all_rows=[]; n=0; mem=0;max_f=0.;elapsed=0.
    for p in sorted(RAW.glob('*.json')):
        d=read(p);ss=d.get('sweeps',[])
        cases.append(dict(key=d['key'],processed=bool(ss),reason=d.get('reason')))
        if not ss:continue
        n+=d['unique_real_input_rows']; mem=max(mem,d['peak_gpu_allocated_B']);elapsed+=d['wall_s']
        for c in ss:
            total+=c['attempted_programs']
            for v in c['native_reference_comparisons']:
                if v['native_force_l2_N'] is not None:max_f=max(max_f,v['native_force_l2_N'])
            for r in c['rows']:
                all_rows.append((c['chart'],r['winner'][0],r['winner'][1]))
                if r['actual_common_start'] and r['branch']==0:pair.append(dict(case=d['key'],chart=c['chart'],
                    prediction_difference=r['predicted_pair_scores'][0]-r['predicted_pair_scores'][1],observed_difference=r['physical_cost_difference'],
                    both_certified=r['registered_actual_action_admitted'] and r['registered_counter_action_admitted']))
    write(OUT/'measured-grid.json',dict(protocol=sha(ROOT/'experiments/terrain_memory/w62/projection/cf-batched-rhs.json'),
        scopes='D57 offline per-state constrained response, cost and common-start audit. No new physics, zero training updates; signed branches preserve their entire subsequent policy.',
        observed_fork_cases=len(cases),processed_fork_cases=sum(x['processed'] for x in cases),distinct_case_rows_before_cross_case_dedup=n,
        computed_programs_including_native_checks=total,peak_gpu_allocated_B=mem,case_end_to_end_wall_s=elapsed,
        charts_with_admissible_winner=sum(a is not None for _,a,b in all_rows),charts_total=len(all_rows),
        changed_winner_among_both_admissible=sum(a!=b for _,a,b in all_rows if a is not None and b is not None),
        original_OSQP_vs_logged_native_force_max_l2_N=max_f,first_action_signed_physical_comparisons=pair,case_coverage=cases))


def main():
    RAW.mkdir(exist_ok=True,parents=True);OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    with (WORK/'sweep.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            ready=refresh()
            if ready and (FROOT/'dispatch-complete.json').is_file():
                closed=sum(1 for p in FROOT.glob('*/*/*/outcome.json') if p.parent.name.startswith(('train-','development-')) and read(p).get('status')=='complete')
                summarize_run()
                if len(list(RAW.glob('*.json')))>=closed:break
            time.sleep(20)


if __name__=='__main__':main()
