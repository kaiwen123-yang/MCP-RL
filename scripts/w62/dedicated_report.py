"""Record actual admitted widths, signed GPU work and verified disk relief without counting new robot steps."""
from datetime import datetime
import fcntl
import json
from pathlib import Path
import sqlite3
import subprocess
import time

from w62.width_measurement import BASE, WORK, summary, latest_rows, SAMPLES
from w62.pool_workload import settled

REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
R=BASE/REL/'operations'
OUT=R/'dedicated-capacity.json'
E_ROOT=BASE.parent/'MCP-RL-w62-learning'/REL/'learning/w62-e-b0-execution-v1/runs/93c793039076/gpu-executed-response/stages'
CF=BASE.parent/'MCP-RL-w62-gpu-projection'/REL/'gpu-projection'
CONTROL=BASE.parent/'MCP-RL-w62-control'/REL/'control/performance'
H=BASE.parent/'.mcp-rl-w62-closed-20261130'
START=128


def read(p):return json.loads(p.read_bytes())


def arch():
    nums=[];total=freed=0
    for folder in sorted(H.glob('batch-*')):
        ident=int(folder.name.rsplit('-',1)[1])
        if ident<START or not (folder/'H-client-final.json').is_file():continue
        uri=(folder/'source.sqlite').as_uri()+'?mode=ro'
        with sqlite3.connect(uri,uri=True) as db:
            n,b=db.execute("select count(*),coalesce(sum(freed),0) from files where status='removed' and path like '%/runtime-67bc295f1b05/work/w62-results/w62-bd-%/raw/%'").fetchone()
        if n:nums.append(ident);total+=n;freed+=b
    return dict(batches=nums,removed=total,freed_B=freed,authorization='H readback + original D57 file identity; only numbered native WBC/material/physics chunks of closed BxD routes')


def main():
    with (WORK/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=read(OUT).get('event') if OUT.exists() else None
        peak=read(OUT).get('actual_peak_occupied',16) if OUT.exists() else 16
        while True:
            state=read(BASE/'work/w62/pool/state.json');policy=read(WORK/'tier-policy.json')
            # The continuously sampled kernel-lock receipt is the source of occupancy.
            peak=max([peak,len(state['slots'])]+[len(r['slots']) for r in latest_rows(SAMPLES,65)])
            qualified=sorted(int(p.stem.split('-')[-1]) for p in WORK.glob('qualified-*.json'))
            e=[]
            for path in sorted(E_ROOT.glob('*/measured-outcome.json')):
                d=read(path);c=d['matched_cpu_numerics']
                methods={s:dict(actual_fit_inputs=v.get('actual_fit_inputs'),real_heldout=v.get('ordinary_heldout_events')) for s,v in d['by_seed'].items()}
                a=dict(stage=d['stage'],events=d['actual_unique_physical_acquisition_rows'],anchors=d['actual_signed_anchors'],peak_B=d['GPU_peak_allocated_B'],
                      allocated_budget_B=d['registered_process_GPU_headroom_B'],optimizers_inside_measured_budget=d['optimizer_consumer']['action_kernel_within_measured_budget'],
                      frozen_reference=methods)
                if c:a.update(cpu_s=c.get('same_fold_CPU_wall_s'),gpu_s=c.get('same_fold_GPU_wall_s'),matched_speedup=c.get('CPU_s_over_GPU_s'))
                e.append(a)
            cf=read(CF/'measured-grid.json') if (CF/'measured-grid.json').exists() else {}
            cv=read(CF/'matched-device-comparison.json') if (CF/'matched-device-comparison.json').exists() else {}
            cfs={k:cf.get(k) for k in ('observed_fork_cases','processed_fork_cases','distinct_case_rows_before_cross_case_dedup','computed_programs_including_native_checks','peak_gpu_allocated_B','charts_with_admissible_winner','charts_total','original_OSQP_vs_logged_native_force_max_l2_N')}
            if cv:cfs['same_device_comparisons']=cv['matched']
            a=arch()
            files=list((R/'dedicated-gpu/delivery').glob('*.json'));assets={v['asset_id']:v for f in files for v in read(f)['assets']}
            memo=read(CONTROL/'M1-recorded-cpu.json') if (CONTROL/'M1-recorded-cpu.json').exists() else {}
            hpc=read(CONTROL/'native-certificate-devices.json') if (CONTROL/'native-certificate-devices.json').exists() else {}
            sampling={}
            for path in sorted((R/'dedicated-physics').glob('E-collectors-*.json')):
                row=read(path);sampling[str(row['confirmed_collectors'])]={k:row[k] for k in ('from_shanghai','to_shanghai','wall_s','newly_closed_events_in_observed_streams','distinct_policy_heads')}
            target_path=BASE.parent/'MCP-RL-w61-joint/work/w61/pool/w62-sampling-target.json'
            registration=read(target_path) if target_path.is_file() else {}
            target_id=registration.get('preferred_active_E_collectors',0)
            target_file=R/'dedicated-physics'/f'E-sampling-target-{target_id}.json'
            target_window=read(target_file) if target_file.is_file() else {}
            if target_window.get('registration')!=registration:target_window={}
            event=[state['width'],peak,qualified,sorted(sampling),target_id,registration.get('at'),target_window.get('to_shanghai'),[v['stage'] for v in e],len(assets),sorted(p.name for p in (R/'dedicated-physics').glob('width-*.json')),
                   a['batches'],len(memo.get('cases',[])),hpc.get('matrix_count')]
            if event!=marker:
                q={str(i):summary(read(WORK/f'qualified-{i}.json')) for i in qualified}
                first=read(R/'dedicated-physics/first-18.json')
                obj=dict(asof=datetime.now().astimezone().isoformat(),event=event,authority='2026-12-01 user dedicated GPU and increased research and physical concurrency',
                    latest_sample_when_recorded=state['at'],actual_peak_occupied=peak,current_target_at_event=state['width'],
                    accepted=policy['accepted'],placements=read(WORK/'placement.json'),qualified_clock_windows=q,
                    initial_18_comparison=first['comparison'],last_decision=policy.get('last_result'),resource_sample=state['resources'],
                    E=e,CF=cfs,D_CPU_memo_replay=[{k:v[k] for k in ('raw','completed_M1_packets','nonidentical_publications_W61_and_new','original_over_new','W61_over_new')} for v in memo.get('cases',[])],
                    D_certificate_verification={k:hpc.get(k) for k in ('matrix_count','fp64_CPU_GPU_max_difference','CPU_end_to_end_s','GPU_end_to_end_s')},
                    archive=a,unique_verified_GPU_assets=len(assets),verified_GPU_asset_B=sum(x['size'] for x in assets.values()),
                    background=dict(deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False),
                    formal_recount='All GPU replays and resource controls add zero new physical steps and zero formal training events. Physical receipt remains the sole source for real E/F counters.')
                if registration:
                    obj['E_sampling']=dict(registration=registration,measured=sampling,
                        current_registration_window={k:target_window[k] for k in ('confirmed_collectors','distinct_policy_heads',
                            'from_shanghai','to_shanghai','wall_s','newly_closed_events_in_observed_streams') if k in target_window})
                wide=CONTROL/'wide-material-GPU.json'
                if wide.is_file():
                    packets=read(wide);obj['GPU_observer_26']=dict(distinct_streams=packets['len_distinct_collected'],
                         measured=[{k:r[k] for k in ('distinct_streams','physical_packets','CPU_two_thread_same_packets_s',
                              'GPU_pack_copy_compute_CPU_correction_s','CPU2_over_GPU','GPU_acceptance_and_masks_equal','max_force_error_N')} for r in packets['rows']])
                tmp=OUT.with_suffix('.pending');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');tmp.replace(OUT)
                paths=[str(OUT.relative_to(BASE)),str((R/'dedicated-physics').relative_to(BASE))]
                subprocess.run(['git','-C',str(BASE),'add','--',*paths],check=True)
                subprocess.run(['git','-C',str(BASE),'commit','--only','-qm','Record measured dedicated-GPU capacity, workload comparisons and H receipts','--',*paths],check=True)
                marker=event
                print(obj['asof'],peak,qualified,len(assets),a['freed_B'],flush=True)
            if settled():return
            time.sleep(25)


if __name__=='__main__':main()
