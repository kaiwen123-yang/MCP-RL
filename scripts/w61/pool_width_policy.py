"""Apply a width decision atomically; resource, FIFO and coupled-pair admission remain in lease.claim."""
import fcntl,hashlib,json,math,os,time
from pathlib import Path
from datetime import datetime
from statistics import mean,median
import pool_width_observer as monitor
import lease
from pool_width_metrics import measured,compare,records
POOL=monitor.POOL;WORK=monitor.WORK;OUT=monitor.OUT;RUN=monitor.RUN;E=monitor.E
read=monitor.read;save=monitor.save
HISTORY=WORK/'decisions.jsonl'
def frozen_rates():
    p=OUT/'reference-rates.json'
    if p.is_file():return read(p)['rates']
    reg=read(OUT/'registration.json');cut=datetime.fromisoformat(reg['registered']).timestamp()
    before=lambda value:datetime.fromisoformat(value).timestamp()<=cut
    jobs={a['job']:a for f in (POOL/'jobs').glob('*.json') if (a:=read(f)).get('state')=='ended' and before(a['ended'])}
    current=read(E.parent/'w61-e-execution-speed-v2/selected-physics.json')['selections']['training']['runtime']['name']
    trained=[];curves=[];nominal=[]
    wall=lambda j:(datetime.fromisoformat(j['ended'])-datetime.fromisoformat(j['started'])).total_seconds()
    for f in E.glob('*-s*/train-[0-9][0-9][0-9].json'):
        v=read(f)
        if v.get('status')!='updated':continue
        j=jobs.get(f'w61-e61-hybrid-m1-01-{f.parent.name}-train-v{v["version"]:03d}')
        if not j or (j.get('material_execution') or {}).get('name')!=current:continue
        lease_s=wall(j)
        if v.get('numerical_continuation'):
            resumed=jobs.get(v['numerical_continuation']['continuation_job'])
            if not resumed:continue
            lease_s+=wall(resumed)
        trained.append(lease_s)
    for f in E.glob('*-s*/evaluate-[0-9][0-9][0-9].json'):
        v=read(f);j=jobs.get(f'w61-e61-hybrid-m1-01-{f.parent.name}-evaluate-v{v["version"]:03d}')
        if not j or v.get('status')!='evaluated' or (j.get('material_execution') or {}).get('name')!=current:continue
        s=sum(ep['physical_s'] for c in v['cases'] for ep in c.get('episodes',[]))
        if s>0 and wall(j)>0:curves.append(s/(2*wall(j)))
    for f in (E/'final-evaluation').glob('*/*-physical.json'):
        if '-v032-' not in f.name or not any(x in f.name for x in ('-e30-','-e60-')):continue
        j=jobs.get(f.name.removesuffix('-physical.json'));s=read(f)['physical_s']
        if j and s>0 and wall(j)>0:nominal.append(s/wall(j))
    times=[]
    for line in (RUN/'parallel-final/throughput.jsonl').read_text().splitlines():
        v=json.loads(line)
        if v['width']==v['endpoint_long']==6 and v['seconds']>0 and before(v['shanghai']):times.append(v)
    rates=dict(training=128/mean(trained),curve=median(curves),long=sum(v['physical_s'] for v in times)/(6*sum(v['seconds'] for v in times)),qualification=median(nominal))
    save(p,dict(rates=rates,cutoff=reg['registered'],source_counts=dict(training_pairs=len(trained),curves=len(curves),long_windows=len(times),qualifications=len(nominal)),
        definition='At a common fixed reference a training stream contributes distinct event closures; a long, curve or original qualification contributes simulated seconds. The physical clocks and same-worker/phase comparisons are also reported directly.'))
    return rates
def change(target,accepted,phase,reason,extra=None):
    with (POOL/'admission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);path=(POOL/'capacity.json').resolve();cfg=read(path);old=read(monitor.OVERRIDE)
        if target<2 or target>cfg['trial_ceiling'] or target%2:raise ValueError('Width outside quota-bounded atomic-pair tiers')
        legacy=[v for v in read(OUT/'registration.json')['pre_expansion_waiters'] if (j:=read(POOL/'jobs'/(v['job']+'.json')))['state']=='waiting' and j['owner_pid']==v['owner_pid']]
        if target>cfg['legacy_compatible_width'] and legacy:return None
        if target<old['target'] and legacy:return None
        # Older already waiting processes read the flat CPU layout. They can
        # join every measured tier through the legacy-compatible prefix.
        if target<=cfg['legacy_compatible_width'] and target>cfg['physical_slots']:
            cfg['physical_slots']=target;save(path,cfg)
        now=time.time()
        event=dict(at=lease.stamp(),since=now if target!=old['target'] else old['since'],decision_unix=now,target=target,
                   previous_target=old['target'],accepted=accepted,phase=phase,reason=reason)
        if extra:event.update(extra)
        save(monitor.OVERRIDE,event)
        with HISTORY.open('a') as o:o.write(json.dumps(event,separators=(',',':'))+'\n')
        return event
def demand(resources):
    cfg=read(POOL/'capacity.json')
    jobs=[read(f) for f in (POOL/'jobs').glob('*.json')]
    live=[j for j in jobs if j['state'] in ('running','waiting')]
    occupied=sum(len(j['slots']) for j in live if j['state']=='running')
    waiting=[j for j in live if j['state']=='waiting']
    heads=read(E/'independent-dispatch-live.json')['heads']
    active={j['job'].split('hybrid-m1-01-',1)[1].split('-train-v',1)[0] for j in live if j['job'].startswith('w61-e61-hybrid-m1-01-') and '-train-v' in j['job']}
    unassigned=[h for h,v in heads.items() if not v['frozen'] and not v['terminal'] and h not in active]
    # Only declared work: a true on-policy continuation, an eligible frozen
    # case or an existing pool request. No synthetic replicas fill spare slots.
    final=read(RUN/'parallel-final/live.json');ready=sum(st=='ready' for st in final['evaluations'].values())
    potential=sum(j['slots_requested'] for j in waiting)+2*len(unassigned)+ready
    scratch_claim=sum(j['demand']['scratch_gib'] for j in live if j['state']=='running')
    possible=[j['demand'] for j in waiting]
    if unassigned:possible.append(dict(cores=2.,ram_gib=4.75,gpu_mib=1500,scratch_gib=1.))
    if ready:possible.append(dict(cores=1.,ram_gib=5.,gpu_mib=800,scratch_gib=20.))
    spare=dict(cores=resources['quota_cores']-resources['total_cpu_cores']-cfg['spare_cpu'],
        ram_gib=resources['available_ram_gib']-cfg['spare_ram_gib'],gpu_mib=resources['free_gpu_mib']-cfg['spare_gpu_mib'],
        scratch_gib=resources['scratch_free_gib']-scratch_claim-cfg['spare_scratch_gib'])
    fits=any(all(spare[k]>=v for k,v in d.items()) for d in possible)
    return dict(occupied=occupied,waiting={j['job']:j['slots_requested'] for j in waiting},other_ready_training_heads=unassigned,ready_frozen=ready,
                potential_extra=potential,additional_demands=[dict(v) for v in {tuple(sorted(d.items())) for d in possible}],spare_after_other_projects_and_reserves=spare,
                feasible_extra=bool(fits and resources['io_pressure_pct']<=cfg['max_io_pressure_pct'] and resources['scratch_free_inodes']>=cfg['spare_inodes']),
                shared_resources=resources)
