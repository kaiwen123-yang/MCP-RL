"""Select productive W61 slot widths from the common physical ledger, without preempting jobs."""
import fcntl,json,os,time,sys
from collections import deque
from statistics import mean,median
from pathlib import Path
from pool_width_policy import (lease,POOL,OUT,WORK,read,save,frozen_rates,change,demand)
from pool_width_observer import SAMPLES,OVERRIDE,RUN
from pool_width_metrics import measured,compare,realized

STATUS=WORK/'width-assessment.json'
PUBLISHED=OUT/'width-selection.json'
TRIAL_SECONDS=210.
MARGIN=1.025

def short(summary):
    return {k:v for k,v in summary.items() if k not in ('streams','phases')}

def main():
    with (WORK/'governor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX if "--after-current" in sys.argv else fcntl.LOCK_EX|fcntl.LOCK_NB)
        rates=frozen_rates();cfg=read(POOL/'capacity.json')
        if not OVERRIDE.exists() and PUBLISHED.exists():
            previous=read(PUBLISHED);restore=previous['accepted']
            save(OVERRIDE,dict(target=restore,accepted=restore,phase='accepted',since=time.time(),at=lease.stamp(),
                               reason='Recovered the last confirmed resource setting from its compact receipt'))
        legacy=read(OUT/'ten-slot-comparison.json')['widths']
        accepted={int(k):v for k,v in legacy.items()}
        if PUBLISHED.exists():
            for k,v in read(PUBLISHED).get('reference_files',{}).items():
                p=OUT/v
                if p.exists():accepted[int(k)]=read(p)
        references={}
        for w,ref in accepted.items():
            name=f'full-width-{w}.json';p=OUT/name
            if not p.exists():save(p,ref)
            references[str(w)]=name
        rejected=read(PUBLISHED).get('declined',{}) if PUBLISHED.is_file() else {}
        for p in sorted(OUT.glob('resource-hold-*.json')):
            case=read(p);w=case['trial_width'];ref=accepted.get(w)
            if ref and ref.get('end','')>=case['retry_context']['at']:continue
            rejected[str(w)]=case['retry_context']
        for w,ref in accepted.items():
            if str(w) in rejected and ref.get('end','')>=rejected[str(w)]['at']:
                rejected.pop(str(w))
        rows=deque(maxlen=1500);offset=0;last_publish=0.;last_key=None
        while True:
            with SAMPLES.open('rb') as f:
                f.seek(offset)
                while True:
                    line=f.readline()
                    if not line or not line.endswith(b'\n'):break
                    rows.append(json.loads(line));offset=f.tell()
            if not rows:time.sleep(4);continue
            batch=list(rows);snap=batch[-1];policy=read(OVERRIDE);width=policy['target'];best=policy['accepted']
            cur=measured(batch,width,rates,since=policy['since']-1)
            base=accepted.get(best);comparison=compare(base,cur) if base and cur.get('seconds') else None
            whole=realized(batch,width,rates,since=policy['since']-1)
            prior_profile=OUT/f'all-time-width-{best}.json'
            reference_whole=read(prior_profile) if prior_profile.exists() else realized(batch,best,rates)

            whole_ratio=(whole['equivalent_slot_seconds_per_wall_s']/reference_whole['equivalent_slot_seconds_per_wall_s']
                         if whole.get('seconds',0)>0 and reference_whole.get('equivalent_slot_seconds_per_wall_s',0)>0 else None)
            res=demand(snap['resources']);ceiling=cfg['trial_ceiling']
            eligible=res['potential_extra'];phase=policy['phase'];action=None
            single_gap=(res['occupied']==width-1 and not res['ready_frozen'] and
                        all(n==2 for n in res['waiting'].values()) and
                        (bool(res['waiting']) or bool(res['other_ready_training_heads'])))
            next_width=width+(1 if single_gap else 2)

            trailing=[r for r in batch if r['time']>=snap['time']-70 and r['target']==width]
            pressure=False
            if len(trailing)>=5:
                obs=[v['resources'] for v in trailing]
                pressure=(sum(v['available_ram_gib']<cfg['spare_ram_gib'] or v['free_gpu_mib']<cfg['spare_gpu_mib']
                              or v['io_pressure_pct']>cfg['max_io_pressure_pct'] or v['total_cpu_cores']>v['quota_cores']-cfg['spare_cpu']
                              for v in obs)>=len(obs)-1 or trailing[-1]['oom_kill']>trailing[0]['oom_kill'])
            if len(trailing)>=5 and 'cpu_usage_usec' in trailing[0] and 'cpu_usage_usec' in trailing[-1]:
                interval=trailing[-1]['time']-trailing[0]['time']
                average_cpu=(trailing[-1]['cpu_usage_usec']-trailing[0]['cpu_usage_usec'])/1e6/interval
                pressure=pressure or average_cpu>snap['resources']['quota_cores']-cfg['spare_cpu']
            # A briefly full tier can look fast while its full shift delivers less.
            # Retain the tested lower width during such co-tenancy, then re-evaluate
            # only on a changed workload or sustained resource relief.
            limited=(phase=='trial' and whole_ratio is not None and whole['seconds']>=420 and
                     whole['full_occupancy_fraction']<.55 and whole_ratio<.985 and
                     any(r['waiting'] for r in trailing))
            underfilled=(phase=='trial' and whole.get('seconds',0)>=600 and cur.get('seconds',0)<TRIAL_SECONDS and
                         whole.get('full_occupancy_fraction',1)<.55 and (eligible<2 or any(v['waiting'] for v in trailing)))
            # A reduction changes *future admissions*. Do not charge pressure
            # from the still-draining higher population to the lower target again.
            lower_observed=(phase!='resource_hold' or
                            (len(trailing)>=5 and all(v['occupied']<=width for v in trailing)))
            if (limited or underfilled) and width>best:
                rejected[str(width)]=dict(at=snap['shanghai'],mix=cur.get('average_physical_slots_by_kind',{}),
                    ratio=whole_ratio,external_cpu=whole['resource_means']['total_cpu_cores']-whole['mean_occupied'],
                    available_ram=whole['resource_means']['available_ram_gib'],constraint='realized throughput or sustained occupancy under shared load')
                action=change(best,best,'resource_hold','The wider interval lacked sustained occupancy or measured net gain under current headroom. Drain to the last proven tier.')
                if action:save(OUT/f'trial-{width}-{int(policy["since"])}.json',dict(status='resource_limited',trial_width=width,reference_width=best,
                    full_width_comparison=comparison,whole_interval_ratio=whole_ratio,whole_baseline=reference_whole,whole_trial=whole,
                    full_target=cur,selection=action,resources=res))
            elif pressure and width>6 and lower_observed:
                lower=best if phase=='trial' and best<width else max((w for w in accepted if w<width),default=6);action=change(lower,lower,'resource_hold','Sustained shared pressure; stop admitting above the lower target and drain in place.',{'prior_target':width})
                if action and whole.get('seconds',0)>0:
                    retry=dict(at=snap['shanghai'],mix=cur.get('average_physical_slots_by_kind',{}),
                        ratio=whole_ratio,external_cpu=whole['resource_means']['total_cpu_cores']-whole['mean_occupied'],
                        available_ram=whole['resource_means']['available_ram_gib'],constraint='sustained cgroup pressure; admit only after actual relief')
                    rejected[str(width)]=retry
                    save(OUT/f'resource-hold-{width}-{int(policy["since"])}.json',dict(trial_width=width,reference_width=lower,
                        retry_context=retry,whole_baseline=reference_whole,whole_trial=whole,full_target=cur,selection=action))

            elif phase=='trial' and comparison and cur['seconds']>=TRIAL_SECONDS:
                raw=comparison['raw_aggregate_ratio'];net=comparison['normalized_work_ratio']
                matched=comparison['same_resident_and_phase']['ratio']
                first=next(v['time'] for v in batch if v['target']==width and v['time']>=policy['since']-1)
                half=(first+snap['time'])/2.
                windows=[measured(batch,width,rates,policy['since']-1,half),measured(batch,width,rates,half)]
                half_ratios=[v.get('equivalent_slot_seconds_per_wall_s',0)/base['equivalent_slot_seconds_per_wall_s']
                             for v in windows if v['seconds']>=45]
                enough_segments=len(half_ratios)==2
                status='continue'
                if enough_segments and net>=MARGIN and min(half_ratios)>=.94 and (whole_ratio is None or whole_ratio>=1.015) and (matched is None or matched>=.70):
                    status='accepted'
                    accepted[width]=cur;rejected.pop(str(width),None)
                    ref_name=f'full-width-{width}.json';save(OUT/ref_name,cur);references[str(width)]=ref_name
                    save(OUT/f'all-time-width-{width}.json',whole)
                    action=change(width,width,'accepted','Higher measured throughput on real work with protected resource headroom.')
                elif cur['seconds']>=480 and (net<1.025 or (matched is not None and matched<.70)):
                    status='declined'
                    rejected[str(width)]=dict(at=snap['shanghai'],mix=cur.get('average_physical_slots_by_kind',{}),ratio=net,external_cpu=cur['resource_means']['total_cpu_cores']-width,
                                              available_ram=cur['resource_means']['available_ram_gib'])
                    action=change(best,best,'accepted','No sustained marginal throughput gain in the measured mix; excess live jobs keep their slots to natural exit.')
                if action:
                    z=dict(status=status,reference_width=best,trial_width=width,comparison=comparison,
                           independent_half_ratios=half_ratios,baseline=short(base),trial=cur,whole_baseline=reference_whole,whole_trial=whole,whole_interval_ratio=whole_ratio,resources=res,selection=action)
                    save(OUT/f'trial-{width}-{int(policy["since"])}.json',z)
            elif phase in ('accepted','resource_hold') and width==best and next_width<=ceiling and eligible>=2 and res['feasible_extra'] and (res['occupied']>=width or single_gap):
                def available_for_real_request(sample):
                    s=sample['resources']
                    return (s['io_pressure_pct']<=cfg['max_io_pressure_pct'] and
                        any(s['quota_cores']-s['total_cpu_cores']>=cfg['spare_cpu']+d['cores'] and
                            s['available_ram_gib']>=cfg['spare_ram_gib']+d['ram_gib'] and
                            s['free_gpu_mib']>=cfg['spare_gpu_mib']+d['gpu_mib']
                            for d in res['additional_demands']))
                stable_room=(len(trailing)>=5 and sum(available_for_real_request(v) for v in trailing)>=.7*len(trailing))
                if width in accepted and (cur.get('seconds',0)>=90 or (single_gap and whole['seconds']>=90)) and not pressure and stable_room and lower_observed:
                    old=rejected.get(str(next_width));allow=True
                    if old:
                        mix=cur.get('average_physical_slots_by_kind',{})
                        # A previously negative tier is reconsidered only under
                        # genuinely different work or co-tenant pressure.
                        distance=sum(abs(mix.get(k,0)-old['mix'].get(k,0)) for k in set(mix)|set(old['mix']))
                        sustained=[v['resources'] for v in batch if v['target']==width and v['time']>=snap['time']-180]
                        ext=mean(v['total_cpu_cores'] for v in sustained)-width if sustained else float('inf')
                        ram=mean(v['available_ram_gib'] for v in sustained) if sustained else 0.
                        relief=(ext<=old['external_cpu']-2.5 and ram>=cfg['spare_ram_gib']+5)
                        allow=(len(sustained)>=15 and (relief or (distance>=4 and ext<=old['external_cpu']-1.)))

                    if allow:
                        action=change(next_width,width,'trial','Use an existing single vacancy plus one added slot for a real atomic pair.' if single_gap else 'Real registered or eligible work remains and sustained cgroup/VRAM/disk headroom permits the next tier.')
            effective=read(OVERRIDE)
            actuals={str(k):short(v) for k,v in accepted.items()}
            status=dict(as_of=snap['shanghai'],target=effective['target'],accepted=effective['accepted'],phase=effective['phase'],
                current_occupied=res['occupied'],peak_observed=max(v['occupied'] for v in batch),whole_trial=whole,whole_interval_ratio=whole_ratio,
                resources=res,latest_active_tier=short(cur),comparison_to_accepted=comparison,accepted_measurements=actuals,
                reference_files=references,declined=rejected,
                rules=dict(minimum_stable_trial_s=TRIAL_SECONDS,normalized_gain=MARGIN,
                           rate_units=rates,grouping='unchanged real jobs and complete per-stream clocks; direct physics, closed events and normalized work reported separately',
                           no_physical_job_signalled=True,automatic_high_slot_drain=True))
            historical=read(PUBLISHED) if PUBLISHED.exists() else None
            if historical:status['peak_observed']=max(status['peak_observed'],historical['peak_observed'])
            save(STATUS,status)
            key=(effective['target'],effective['accepted'],effective['phase'],status['peak_observed'])
            if action or key!=last_key or time.time()-last_publish>=1800:
                save(PUBLISHED,status);last_key=key;last_publish=time.time()
                print(status['as_of'],'target',effective['target'],'accepted',effective['accepted'],'actual',res['occupied'],'work',round(cur.get('equivalent_slot_seconds_per_wall_s',0),3), action and action['reason'],flush=True)
            final=RUN/'parallel-final/live.json'
            if final.exists() and (read(final).get('completed') or read(final).get('settled_with_blockers')) and not res['occupied'] and not res['waiting']:break
            time.sleep(16)
if __name__=='__main__':main()
