"""D57 closeout projection from the live native leases and authenticated Release inventory."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
import re
from pathlib import Path
from statistics import median
import time

from w62.m1_completion_time import estimate
from w62.register_m1_sampling import DEST, read, write
from w61.lease import POOL


def ts(value):
    return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()


def clock(value):
    return datetime.fromtimestamp(value).astimezone().isoformat(timespec='seconds')


def pack(tasks, slots):
    # The active cases are placed first. Stage successors in the same original
    # chain retain the slot without an administrative wait in this projection.
    free=[0.] * slots
    for active, minutes in sorted(tasks, key=lambda job:(not job[0],-job[1])):
        index=free.index(min(free))
        free[index]+=minutes
    return max(free)


def additional_originals(result,raw,publication):
    """Count other E outputs once at the same closed grouping used by the publisher."""
    records={}
    def add(kind,key,paths):
        release=publication/'delivery'/('w62-E-93c793039076-'+key+'.json')
        receipt=read(release) if release.exists() else {}
        if receipt.get('status')=='verified':
            return
        total=0
        for p in paths:
            if p.is_file(): total+=p.stat().st_size
            elif p.is_dir():
                for leaf in p.rglob('*'):
                    try:
                        if leaf.is_file():total+=leaf.stat().st_size
                    except FileNotFoundError: continue
        sent=sum(x['size'] for x in receipt.get('assets',[]) if x.get('digest'))
        records[key]=dict(kind=kind,visible_B=total,remaining_B=max(0,total-sent))
    early=(publication/'raw-publication-cadence.json').is_file()
    for folder in result.iterdir():
        if not (folder/'initial.json').is_file():continue
        begin=0;head=raw/folder.name
        for f in sorted(folder.glob('train-*.json')):
            r=read(f);version=r['version'];used=r['cumulative_used']
            if r['status']!='updated' or used in (2048,4096,8192):
                key=f"{folder.name}-v{version+1:03d}-{r['status']}"
            elif early and used>0 and used%1024==0:
                key=f"{folder.name}-v{version+1:03d}-closed-rollouts"
            else:continue
            paths=[f]
            for i in range(begin,version+1):
                if i==0 and (publication/'first-physics-delivery.json').is_file():continue
                paths.extend(head/name for name in (f'policy-{i+1:03d}.pt',f'used-{i:03d}.json',f'collection-{i:03d}.json',
                             f'geometry-{i:03d}',f'train-{i:03d}-A',f'train-{i:03d}-B'))
            add('training',key,paths);begin=version+1
        for f in folder.glob('w62-e-curve-*.json'):
            add('curve',f.stem,[f,Path(read(f)['raw'])])
    for manifest in result.glob('reachable-evaluation/*/manifest.json'):
        for f in manifest.parent.glob('*/*.json'):
            row=read(f);d=Path(row['raw']);key=f'history-{manifest.parent.name}-{f.parent.name}-{f.stem}'
            add('reachable',key+'-support',[f,manifest,d/'support'])
            for arm in row.get('arms',{}):add('reachable',key+'-'+arm,[f,d/arm])
    return records



def main(evening=False):
    now=time.time()
    deadline=ts('2026-12-02T22:00:00+08:00') if evening else ts('2026-12-02T19:00:00+08:00')
    stages=('e30','e60','e300','e600')
    horizons=dict(e30=30,e60=60,e300=300,e600=600,short=168,recovered=288)
    science=Path('/root/autodl-tmp/MCP-RL-w62-learning/work/w62/snapshots/93c793039076')
    study='w62-e-b0-execution-v1'
    raw=science/'work/w62/learning'/study
    rel=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning')/study
    result=science/rel
    publication=Path('/root/autodl-tmp/MCP-RL-w62-learning')/rel/'runs/93c793039076'
    table=estimate()
    costs=table['native_stage_costs_by_case']
    all_jobs=[read(path) for path in (POOL/'jobs').glob('w62*.json')]
    jobs={row['job']:row for row in all_jobs}
    heads=sorted(f.parent.name for f in result.glob('*/freeze-08192.json'))
    if len(heads)!=15:
        raise ValueError('This final evaluation projection starts after all fifteen freezes')
    tasks=[];cases=[];counts=Counter()
    for head in heads:
        for case in ('a','b'):
            duration=0.;occupied=False
            work=[(stage,'nominal') for stage in stages]+[(k,phase) for k in ('short','recovered') for phase in ('u1','u2')]
            earned=True
            for stage,phase in work:
                chain=stage in stages
                if chain and not earned:
                    continue
                name=f'w62-e-final-{head}-v032-{case}-{stage}-{phase}'
                case_path=result/'final-evaluation'/head/(name+'-physical.json')
                proof=read(case_path) if case_path.exists() else {}
                job=jobs.get(name+'-93c793039076',{})
                active=job.get('state')=='running'
                label='w62-E-93c793039076-'+name
                status=proof.get('stage_status')
                counts[(stage,status or job.get('state','unregistered'))]+=1
                cases.append((label,case,stage,status))
                if status:
                    if chain and status!='passed':earned=False
                    continue
                sim=0.
                live=raw/'final-originals'/name/'live.json'
                if active and live.exists():
                    sim=read(live)['physical_time_s']
                remaining=costs[case.upper()][stage]['minutes_per_complete_native_lease'] * max(0.,1.-sim/horizons[stage])
                if chain:
                    duration+=remaining
                    occupied|=active
                else:
                    tasks.append((active,remaining))
            if duration:tasks.append((occupied,duration))
    curves=[j for j in all_jobs if j['job'].startswith('w62-e-curve-') and not any(k in j['job'] for k in ('zero-actor','fixed-b0'))]
    travel=[j for j in all_jobs if j['job'].startswith('w62-e-history-') and not any(k in j['job'] for k in ('zero-actor','fixed-b0'))]
    for family,target in ((curves,90),(travel,30)):
        closed=[j for j in family if j.get('ended')]
        typical=median((ts(j['ended'])-ts(j['started']))/60 for j in closed)
        for j in family:
            if not j.get('ended'):
                used=(now-ts(j['started']))/60 if j.get('started') else 0.
                tasks.append((bool(j.get('started')),max(0.,typical-used)))
        tasks.extend((False,typical) for _ in range(max(0,target-len(family))))
    def occupancy(minutes):
        start=now-minutes*60
        return sum(len(j.get('slots',[]))*max(0,min(now,ts(j['ended']) if j.get('ended') else now)-
                   max(start,ts(j['started']))) for j in all_jobs if j.get('started'))/(minutes*60)
    inventory=read(Path('work/w62/release-volumes/inventory.json'))
    signed=[a for a in inventory['assets'].values() if a['state']=='uploaded' and a.get('digest')]
    seen=defaultdict(int)
    pattern=re.compile(r'(.+-v032-[ab]-(?:e30|e60|e300|e600|short|recovered)-(?:nominal|u1|u2))-(?:originals-\d+\.zip|full\.mp4)')
    for asset in signed:
        found=pattern.fullmatch(asset['name'])
        if found:seen[found[1]]+=asset['size']
    sizes=defaultdict(list);verified=set()
    for label,case,stage,status in cases:
        f=publication/'delivery'/(label+'.json')
        if f.exists():
            receipt=read(f)
            if receipt['status']=='verified':
                verified.add(label)
                if status!='technical_interruption':
                    sizes[case,stage].append(sum(a['size'] for a in receipt['assets']))
    by_stage=defaultdict(int)
    for label,case,stage,status in cases:
        if label not in verified:
            by_stage[stage]+=max(0,median(sizes[case,stage])-seen[label])
    inventory_end=now
    def signed_window(lo,hi):
        rows=[a for a in signed if lo<=ts(a['updated_at'])<=hi]
        amount=sum(a['size'] for a in rows)
        return dict(start=clock(lo),end=clock(hi),assets=len(rows),bytes=amount,GB_h=amount/1e9*3600/(hi-lo))
    windows={str(m):signed_window(inventory_end-m*60,inventory_end) for m in (10,30,60,240)}
    cutover=ts('2026-12-02T14:51:58+08:00')
    if inventory_end>cutover:
        switch=ts('2026-12-02T20:47:19+08:00')
        windows['official_only']=signed_window(cutover,min(switch,inventory_end))
        if inventory_end>switch:
            windows['since_local_sender_switch']=signed_window(switch,inventory_end)
    windows['extra_lanes']=signed_window(ts('2026-12-02T13:13:23+08:00'),inventory_end)
    windows['page_fanout']=signed_window(ts('2026-12-02T13:26:22+08:00'),inventory_end)
    windows['before_lanes_60min']=signed_window(ts('2026-12-02T12:13:23+08:00'),ts('2026-12-02T13:13:23+08:00'))
    native_needed=sum(by_stage.values())
    other=additional_originals(result,raw,publication)
    closed_curves_n=sum(1 for f in result.glob('*/w62-e-curve-*.json') if not any(n in f.name for n in ('zero-actor','fixed-b0')))
    won_curves=[read(f) for f in (publication/'delivery').glob('w62-E-93c793039076-w62-e-curve-*.json') if not any(n in f.name for n in ('zero-actor','fixed-b0'))]
    curve_sizes=[sum(a['size'] for a in rec['assets']) for rec in won_curves if rec['status']=='verified']
    future_curves=max(0,90-closed_curves_n)*median(curve_sizes)
    needed=native_needed+sum(x['remaining_B'] for x in other.values())+future_curves
    projected={m:clock(now+needed/1e9*3600/w['GB_h']) for m,w in windows.items() if w['GB_h']>0}
    report=dict(observed=clock(now),target_shanghai=clock(deadline),E_used=table['E_used'],frozen_heads=len(heads),F_unseen=table['F_unseen_queries'],
                F_factorial=table['F_factorial_queries'],complete_native_counts={k+' / '+v:n for (k,v),n in counts.items()},
                running_pool_slots=sum(len(j.get('slots',[])) for j in all_jobs if j['state']=='running'),
                measured_slot_occupancy={str(m):occupancy(m) for m in (30,60,120)},physics_work_slot_h=sum(x[1] for x in tasks)/60,
                target_elapsed=now>=deadline,
                required_continuous_slots=((sum(x[1] for x in tasks)*60)/(deadline-now) if now<deadline else None),
                projected_physics_finish={str(cap):clock(now+60*pack(tasks,cap)) for cap in (20,22,23,24,25,26,28,30)},
                complete_learned_native_deliveries=len(verified),remaining_learned_final_release_B=native_needed,other_visible_pending=other,future_curve_B=future_curves,estimated_release_B=needed,
                remaining_release_B_by_stage=by_stage,release_inventory_asof=clock(inventory['checked_unix']),release_windows=windows,
                required_release_GB_h=(needed/1e9*3600/(deadline-now) if now<deadline else None),projected_release_finish=projected,
                scope='All remaining original stages pass. Physics costs use completed learned cases of the same stage and case, existing clocks, curves and reachable cases. Upload sizes use verified same-stage originals, deduct live asset IDs once and combine native estimates with other visible closed E originals and a learned-curve median for unproduced curve files. Final H readback is additional. Upload projections assume continuing availability and the specified signed rate.')
    filename='evening-delivery.json' if evening else 'afternoon-delivery.json'
    write(DEST.parent/'completion-target'/filename,report)
    print({k:report[k] for k in ('observed','physics_work_slot_h','projected_physics_finish','remaining_learned_final_release_B','complete_learned_native_deliveries','required_release_GB_h')})
    print([(k,round(w['GB_h'],2),projected.get(k)) for k,w in windows.items()])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evening',action='store_true',help='Use the 22:00 target and a separate result file')
    main(parser.parse_args().evening)

