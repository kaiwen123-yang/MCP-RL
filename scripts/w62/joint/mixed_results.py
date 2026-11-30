"""Report matched physical queries, independent-vs-joint outcomes and frozen component swaps."""
from collections import Counter,defaultdict
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np

BASE=Path('/root/autodl-tmp/MCP-RL-w62')
STORE=BASE/'work/w62/w62-f16-world-response-v4'
OUT=BASE/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/joint/f16-mixed-results.json'


def read(p):return json.loads(p.read_text())


def write(path,row):
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(path)


def record(folder,out):
    key=folder.relative_to(STORE).as_posix()
    rows=[]
    for name,c in zip(out.get('query_names',[]),out['queries']):
        r=read(folder/name/'result.json')
        h=r['history']
        rows.append(dict(name=name,material=out['specimen'],case=r['case'],regime=h['gap_class'],
            n_steps=r['query_steps'],completed=bool(r['completed_query_window']),returned=r['route_returned'],
            opportunities=h['source_opportunities'],pairs=h['released_pairs'],matches=h['matches'],
            success=r['success'],reason=r['reason'],active_plans=c.get('active_C_decisions',0),
            support_rmse_N=c['adaptation']['calibration_rmse_N'],tracking_MAE_N=r['force_tracking_MAE_N'],
            progress_m=r['progress_m'],home_error_m=r['home_error_m'],slip_m=r['slip_m'],
            max_Fz_N=r['max_vertical_force_N'],work_J=r['absolute_work_J'],cost=c['joint_cost'],
            cpu_s=r['cpu_s'],wall_s=r['wall_s'],peak_RSS_KiB=r['peak_rss_KiB'],prefix_sha256=c['support_array_digest']))
    job=f'w62-f16-v4-{out["phase"]}-{out["arm"]}-{out["seed"]}-{out["index"]:02d}'
    lease=read(BASE.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'/(job+'.json'))
    step=(np.asarray(out['theta_after'])-np.asarray(out['theta_before']) if 'theta_before' in out and 'theta_after' in out else None)
    return key,dict(lease_start=lease.get('started'),lease_end=lease.get('slots_released_unix'),support_pid=lease.get('pid'),
        delta_A_norm=None if step is None else float(np.linalg.norm(step[:6])),
        delta_C_norm=None if step is None else float(np.linalg.norm(step[6:])),
        phase=out['phase'],arm=out['arm'],seed=out['seed'],index=out['index'],
        support_steps=out['support_steps'],support_digest=out.get('physical_support_digest'),
        status=out['status'],A_updates=out['updates_A'],C_updates=out['updates_C'],queries=rows)


def summarize(records):
    grouped=defaultdict(list);final={};fac={};support=defaultdict(set)
    for o in records.values():
        phase,arm,seed=o['phase'],o['arm'],o['seed']
        grouped[phase,arm,seed].append(o)
        for r in o['queries']:
            if phase=='final':final[arm,seed,o['index']]=r
            if phase=='factorial':fac[seed,o['index'],r['name']]=r
            if o['support_digest']:support[r['material'],r['case']].add(o['support_digest'])
    groups={}
    for (phase,arm,seed),os in grouped.items():
        rs=[r for o in os for r in o['queries']]
        groups[f'{phase}/{arm}/{seed}']=dict(outcomes=len(os),signed_pairs=sum(len(o['queries'])==2 for o in os) if phase=='train' else 0,
             real_queries=len(rs),full_window=sum(r['completed'] for r in rs),tasks_met=sum(r['success'] for r in rs),
             support_steps=sum(o['support_steps'] for o in os),query_steps=sum(r['n_steps'] for r in rs),
             source=sum(r['opportunities'] for r in rs),released_pairs=sum(r['pairs'] for r in rs),
             matched=sum(r['matches'] for r in rs),active_decisions=sum(r['active_plans'] for r in rs),
             A_block_updates=sum(o['A_updates'] for o in os),C_block_updates=sum(o['C_updates'] for o in os),
             reasons=dict(Counter(r['reason'] for r in rs)),mean_joint_cost_including_terminal_penalties=None if not rs else float(np.mean([r['cost'] for r in rs])))
    matched=[];swaps=[]
    for seed in (6281,6282,6283):
        for i in range(8):
            joint=final.get(('simultaneous',seed,i))
            for arm in ('independent','A_then_C','alternating'):
                lower=final.get((arm,seed,i))
                if joint is None or lower is None:continue
                matched.append(dict(seed=seed,final_index=i,material=joint['material'],case=joint['case'],
                           method=arm,simultaneous_success=joint['success'],alternative_success=lower['success'],
                           same_support=joint['prefix_sha256']==lower['prefix_sha256'],
                           joint_minus_alternative_cost=joint['cost']-lower['cost'],
                           joint_minus_alternative_progress_m=joint['progress_m']-lower['progress_m']))
            cells=[fac.get((seed,i,n)) for n in ('A0C0','A1C0','A0C1','A1C1')]
            if any(r is None for r in cells):continue
            a,b,c,d=cells
            swaps.append(dict(seed=seed,final_index=i,material=d['material'],case=d['case'],tasks_met=[r['success'] for r in cells],
                 same_support=len({r['prefix_sha256'] for r in cells})==1,
                 cost_11_minus_10_minus_01_plus_00=d['cost']-b['cost']-c['cost']+a['cost'],
                 progress_11_minus_10_minus_01_plus_00_m=d['progress_m']-b['progress_m']-c['progress_m']+a['progress_m']))
    elapsed={}
    for phase in {o['phase'] for o in records.values()}:
        finished=[o for o in records.values() if o['phase']==phase and o.get('lease_start') and o.get('lease_end')]
        if not finished:continue
        events=[]
        for o in finished:
            events.extend(((datetime.fromisoformat(o['lease_start']).timestamp(),1),(o['lease_end'],-1)))
        widths=Counter();prior=None;active=0
        for stamp,delta in sorted(events):
            if prior is not None:widths[active]+=stamp-prior
            prior=stamp;active+=delta
        span=max(e[0] for e in events)-min(e[0] for e in events)
        steps=sum(o['support_steps']+sum(q['n_steps'] for q in o['queries']) for o in finished)
        qr=[q for o in finished for q in o['queries']]
        elapsed[phase]=dict(released_support_groups=len(finished),observed_first_start_to_last_release_s=span,
            overlap_wall_s_by_slots=dict(widths),support_and_query_simulation_s=steps*.0002,
            aggregate_simulation_s_per_wall_s=steps*.0002/span,
            query_CPU_hours=sum(q['cpu_s'] for q in qr)/3600,query_wall_s=[q['wall_s'] for q in qr],
            max_child_RSS_GiB=max((q['peak_RSS_KiB']/1024**2 for q in qr),default=None),
            note='Lease starts are recorded to whole seconds; interval excludes earlier queueing and post-release media.')
    round_summary={}
    for i in sorted({o['index'] for o in records.values() if o['phase']=='train'}):
        completed=[o for o in records.values() if o['phase']=='train' and o['index']==i]
        closed=[o for o in completed if o['status']=='complete' and len(o['queries'])==2]
        qr=[q for o in closed for q in o['queries']]
        pids=[o['support_pid'] for o in closed if o.get('support_pid') is not None]
        shared={o['support_digest'] for o in closed}
        per_arm={}
        for arm in sorted({o['arm'] for o in completed}):
            subset=sorted([o for o in closed if o['arm']==arm],key=lambda z:z['seed'])
            per_arm[arm]=dict(seeds=[o['seed'] for o in subset],pairs=len(subset),queries=sum(len(o['queries']) for o in subset),
                A_updates=sum(o['A_updates'] for o in subset),C_updates=sum(o['C_updates'] for o in subset),
                delta_A_norm=[o['delta_A_norm'] for o in subset],delta_C_norm=[o['delta_C_norm'] for o in subset])
        round_summary[str(i)]=dict(registered_heads=12,head_outcomes=len(completed),closed_signed_pairs=len(closed),
            true_queries=len(qr),physics_query_steps=sum(q['n_steps'] for q in qr),
            support_steps=sum(o['support_steps'] for o in closed),task_successes=sum(q['success'] for q in qr),
            all_full_windows=bool(qr and all(q['completed'] for q in qr)),ordinary_environment_resets=len(closed),
            distinct_real_support_pids=sorted(set(pids)),same_prefix_across_heads=len(shared)==1 if closed else None,
            full_prefix_digests=sorted(shared),same_prefix_within_each_pair=all(q['prefix_sha256']==o['support_digest']
                 for o in closed for q in o['queries']) if closed else None,
            matched_scope={f"{m}/{case}/{gap}":num for (m,case,gap),num in Counter((q['material'],q['case'],q['regime']) for q in qr).items()},
            per_arm=per_arm,
            physical_pairing='Independent physical support simulation for each head; plus/minus query children fork the same live support within that head and each performs its own A adaptation.')
    return dict(training_rounds=round_summary,released_physics_resources=elapsed,by_head=groups,same_material_and_case_prefix_digests={f'{m}/{c}':sorted(states) for (m,c),states in support.items()},
        matched_final_comparisons=matched,simultaneous_component_swaps=swaps)


def run():
    OUT.parent.mkdir(parents=True,exist_ok=True)
    records=read(OUT).get('outcomes',{}) if OUT.exists() else {}
    while True:
        incoming=[]
        for p in sorted(STORE.glob('*/*/*/outcome.json')):
            k=p.parent.relative_to(STORE).as_posix()
            if k not in records or 'support_pid' not in records[k]:
                incoming.append(p)
            elif records[k].get('lease_end') is None:
                o=records[k]
                job=f'w62-f16-v4-{o["phase"]}-{o["arm"]}-{o["seed"]}-{o["index"]:02d}'
                lease=read(BASE.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'/(job+'.json'))
                if lease.get('slots_released_unix'):incoming.append(p)
        for p in incoming:
            k,v=record(p.parent,read(p));records[k]=v
        if incoming:
            write(OUT,dict(source_identity='w62-f16-world-response-v4',planned_training_pairs=144,
                planned_training_queries=288,planned_final_queries=96,planned_factorial_queries=96,
                completed_outcomes=len(records),groups=summarize(records),outcomes=records))
        eligibility=STORE/'eligibility.json'
        if (STORE/'dispatch-complete.json').is_file() or (eligibility.exists() and read(eligibility)['state']=='blocked'):return
        time.sleep(30)


if __name__=='__main__':run()
