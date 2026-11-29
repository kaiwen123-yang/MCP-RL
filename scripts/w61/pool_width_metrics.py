"""Measured, non-overlapping real-stream throughput for the W61 shared slot trial."""
from collections import defaultdict
from statistics import mean, median
from pathlib import Path
from pool_width_observer import E,RUN,WORK,SAMPLES,read,save

def reference_rates():
    from pool_width_observer import OUT
    frozen=OUT/'reference-rates.json'
    if frozen.is_file():return read(frozen)['rates']
    forecast=read(E/'final-evaluation/parallel-throughput-estimate.json')
    train=128/forecast['execution_generation']['mean_selected_pair_s']
    windows=[__import__('json').loads(l) for l in (RUN/'parallel-final/throughput.jsonl').read_text().splitlines()]
    six=[v for v in windows if v['width']==6 and v['endpoint_long']==6 and v['seconds']>0]
    long=sum(v['physical_s'] for v in six)/(6*sum(v['seconds'] for v in six))
    curve=[];qualification=[]
    from pool_width_observer import POOL
    from datetime import datetime
    for f in E.glob('*-s*/evaluate-[0-9][0-9][0-9].json'):
        r=read(f)
        if r.get('status')!='evaluated':continue
        name=f'w61-e61-hybrid-m1-01-{f.parent.name}-evaluate-v{r["version"]:03d}'
        jp=POOL/'jobs'/(name+'.json')
        if not jp.exists():continue
        j=read(jp)
        if j.get('state')!='ended' or (j.get('material_execution') or {}).get('name')!=forecast['execution_generation']['selected_runtime']:continue
        span=(datetime.fromisoformat(j['ended'])-datetime.fromisoformat(j['started'])).total_seconds()
        sim=sum(ep['physical_s'] for c in r['cases'] for ep in c.get('episodes',[]))
        if sim and span:curve.append(sim/(2*span))
    for f in (E/'final-evaluation').glob('*/*-physical.json'):
        if '-v032-' not in f.name or not any(k in f.name for k in ('-e30-','-e60-')):continue
        r=read(f);name=f.name.removesuffix('-physical.json');jp=POOL/'jobs'/(name+'.json')
        if not jp.is_file():continue
        j=read(jp)
        if j.get('state')!='ended':continue
        span=(datetime.fromisoformat(j['ended'])-datetime.fromisoformat(j['started'])).total_seconds()
        if span and r['physical_s']>0:qualification.append(r['physical_s']/span)
    return dict(training=train,curve=median(curve),long=long,qualification=median(qualification))

def records():
    import json
    if not SAMPLES.exists():return []
    return [json.loads(l) for l in SAMPLES.read_text().splitlines() if l]

def measured(rows,width,rates,since=0,until=float('inf')):
    total=0.;eligible=0.;physical=defaultdict(float);events=defaultdict(float)
    stream_rates=defaultdict(lambda:[0.,0.]);phase_rates=defaultdict(lambda:[0.,0.])
    resources=[];first=None;last=None;weighted=[];mix=defaultdict(float)
    for a,b in zip(rows,rows[1:]):
        dt=b['time']-a['time']
        if a['time']<since or b['time']>until or dt<=0 or dt>45:continue
        if a['occupied']!=width or b['occupied']!=width or a['target']!=width or b['target']!=width:continue
        eligible+=dt
        if a['jobs']!=b['jobs'] or a['streams'].keys()!=b['streams'].keys() or len(a['streams'])!=width:continue
        step=0.;block=[]
        for name,z in b['streams'].items():
            prev=a['streams'][name];dp=z['physical_s']-prev['physical_s'];de=z['events']-prev['events'];k=z['kind']
            if dp<-.00000001 or de<0 or k not in rates:break
            block.append((name,k,max(0.,dp),de,z,prev))
        if len(block)!=width:continue
        for name,k,dp,de,z,prev in block:
            physical[k]+=dp;events[k]+=de;mix[k]+=dt
            step+=(de if k=='training' else dp)/rates[k]
            pair=stream_rates[name];pair[0]+=dt;pair[1]+=dp
            if z['phase'] is not None and z['phase']==prev['phase']:
                phase=phase_rates[name+'|'+str(z['phase'])];phase[0]+=dt;phase[1]+=dp
        total+=dt;resources.append(b['resources']);weighted.append((dt,step))
        first=first or a['shanghai'];last=b['shanghai']
    if not total:return dict(width=width,seconds=0.,occupied_window_s=eligible)
    score=sum(s for _,s in weighted)/total
    return dict(width=width,seconds=total,occupied_window_s=eligible,windows=len(weighted),start=first,end=last,
       all_physical_s=sum(physical.values()),total_sim_s_per_wall_s=sum(physical.values())/total,
       training_events=int(events.get('training',0)),training_events_per_s=events.get('training',0)/total,
       equivalent_slot_seconds_per_wall_s=score,average_physical_slots_by_kind={k:v/total for k,v in mix.items()},
       physical_s_by_kind=dict(physical),kind_aggregate_sim_s_per_wall_s={k:v/total for k,v in physical.items()},
       resource_means={k:mean(v[k] for v in resources) for k in ('total_cpu_cores','quota_cores','available_ram_gib','free_gpu_mib','gpu_util_percent','io_pressure_pct','scratch_free_gib')},
       minimum_available_ram_gib=min(v['available_ram_gib'] for v in resources),minimum_free_gpu_mib=min(v['free_gpu_mib'] for v in resources),
       streams={k:dict(seconds=v[0],physical_s=v[1],rate=v[1]/v[0]) for k,v in stream_rates.items()},
       phases={k:dict(seconds=v[0],physical_s=v[1],rate=v[1]/v[0]) for k,v in phase_rates.items()})

def compare(base,trial):
    if not base['seconds'] or not trial['seconds']:return None
    def common(key,minimum):
        left=base[key];right=trial[key]
        both=[name for name in left.keys()&right.keys() if min(left[name]['seconds'],right[name]['seconds'])>=minimum and left[name]['rate']>0]
        weight=lambda n:min(left[n]['seconds'],right[n]['seconds'])
        before=sum(left[n]['rate']*weight(n) for n in both)
        after=sum(right[n]['rate']*weight(n) for n in both)
        return dict(count=len(both),ratio=after/before if before else None,
                    matched_stream_seconds=sum(weight(n) for n in both))
    return dict(raw_aggregate_ratio=trial['total_sim_s_per_wall_s']/base['total_sim_s_per_wall_s'],
        normalized_work_ratio=trial['equivalent_slot_seconds_per_wall_s']/base['equivalent_slot_seconds_per_wall_s'],
        resident_clocks=common('streams',24.),same_resident_and_phase=common('phases',24.))

def realized(rows,width,rates,since=0,until=float('inf')):
    """Actual progress over the entire time a cap was offered, including idle or partially occupied periods.

    Count only stream increments seen at both ends of a sampling interval.
    New and exiting streams' unsampled fractions are conservatively omitted.
    """
    total=0.;occupied=0.;full=0.;phys=defaultdict(float);events=defaultdict(float);mix=defaultdict(float)
    shared=[];first=None;last=None
    for a,b in zip(rows,rows[1:]):
        dt=b['time']-a['time']
        if a['target']!=width or b['target']!=width or a['time']<since or b['time']>until or not 0<dt<45:continue
        total+=dt;occupied+=dt*(a['occupied']+b['occupied'])/2
        if a['occupied']==width and b['occupied']==width:full+=dt
        first=first or a['shanghai'];last=b['shanghai'];shared.append(b['resources'])
        for name in a['streams'].keys()&b['streams'].keys():
            x,y=a['streams'][name],b['streams'][name];kind=y['kind']
            ds=y['physical_s']-x['physical_s'];de=y['events']-x['events']
            if kind not in rates or ds<0 or de<0:continue
            mix[kind]+=dt;phys[kind]+=ds;events[kind]+=de
    if not total:return dict(width=width,seconds=0.)
    score=sum((events[k] if k=='training' else phys[k])/rates[k] for k in mix)
    return dict(width=width,seconds=total,start=first,end=last,mean_occupied=occupied/total,full_occupancy_fraction=full/total,
                sim_s_per_wall_s=sum(phys.values())/total,equivalent_slot_seconds_per_wall_s=score/total,
                closed_training_events=int(events['training']),physical_s_by_kind=dict(phys),
                stream_slot_s_by_kind=dict(mix),resource_means={k:mean(s[k] for s in shared) for k in ('total_cpu_cores','available_ram_gib','gpu_util_percent','io_pressure_pct')})


if __name__=='__main__':
    import json
    rates=reference_rates();data=records();totals={k:measured(data,k,rates) for k in sorted({a['target'] for a in data})}
    print('observed',[(k,round(v['seconds']),round(v.get('equivalent_slot_seconds_per_wall_s',0),3),
          round(v.get('total_sim_s_per_wall_s',0),3),v.get('training_events')) for k,v in totals.items()])
    for w in sorted(totals):
        if w-2 in totals:print(w,json.dumps(compare(totals[w-2],totals[w])))
