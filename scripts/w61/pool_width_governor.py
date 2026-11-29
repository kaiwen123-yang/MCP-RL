"""Select productive W61 slot widths from the common physical ledger, without preempting jobs."""
import fcntl,json,os,time
from collections import deque
from statistics import mean,median
from pathlib import Path
from pool_width_policy import (lease,POOL,OUT,WORK,read,save,frozen_rates,change,demand)
from pool_width_observer import SAMPLES,OVERRIDE,RUN
from pool_width_metrics import measured,compare

STATUS=WORK/'width-assessment.json'
PUBLISHED=OUT/'width-selection.json'
TRIAL_SECONDS=210.
MARGIN=1.025

def short(summary):
    return {k:v for k,v in summary.items() if k not in ('streams','phases')}

def main():
    with (WORK/'governor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rates=frozen_rates();cfg=read(POOL/'capacity.json')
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
            res=demand(snap['resources']);ceiling=cfg['trial_ceiling']
            eligible=res['potential_extra'];phase=policy['phase'];action=None
            trailing=[r for r in batch if r['time']>=snap['time']-70 and r['target']==width]
            pressure=False
            if len(trailing)>=5:
                obs=[v['resources'] for v in trailing]
                pressure=(sum(v['available_ram_gib']<cfg['spare_ram_gib'] or v['free_gpu_mib']<cfg['spare_gpu_mib']
                              or v['io_pressure_pct']>cfg['max_io_pressure_pct'] or v['total_cpu_cores']>v['quota_cores']-cfg['spare_cpu']
                              for v in obs)>=len(obs)-1 or trailing[-1]['oom_kill']>trailing[0]['oom_kill'])
            if pressure and width>6:
                lower=max(6,min(best,width-2));action=change(lower,lower,'resource_hold','Sustained shared pressure; stop admitting above the lower target and drain in place.',{'prior_target':width})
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
                if enough_segments and net>=MARGIN and min(half_ratios)>=.94 and (matched is None or matched>=.70):
                    status='accepted'
                    accepted[width]=cur
                    ref_name=f'full-width-{width}.json';save(OUT/ref_name,cur);references[str(width)]=ref_name
                    action=change(width,width,'accepted','Higher measured throughput on real work with protected resource headroom.')
                elif cur['seconds']>=480 and (net<1.025 or (matched is not None and matched<.70)):
                    status='declined'
                    rejected[str(width)]=dict(at=snap['shanghai'],mix=cur.get('average_physical_slots_by_kind',{}),ratio=net,external_cpu=cur['resource_means']['total_cpu_cores']-width,
                                              available_ram=cur['resource_means']['available_ram_gib'])
                    action=change(best,best,'accepted','No sustained marginal throughput gain in the measured mix; excess live jobs keep their slots to natural exit.')
                if action:
                    z=dict(status=status,reference_width=best,trial_width=width,comparison=comparison,
                           independent_half_ratios=half_ratios,baseline=short(base),trial=cur,resources=res,selection=action)
                    save(OUT/f'trial-{width}-{int(policy["since"])}.json',z)
            elif phase in ('accepted','resource_hold') and width==best and width+2<=ceiling and eligible>=2 and res['feasible_extra'] and res['occupied']>=width:
                if width in accepted and cur.get('seconds',0)>=90 and not pressure:
                    old=rejected.get(str(width+2));allow=True
                    if old:
                        mix=cur.get('average_physical_slots_by_kind',{})
                        # A previously negative tier is reconsidered only under
                        # genuinely different work or co-tenant pressure.
                        distance=sum(abs(mix.get(k,0)-old['mix'].get(k,0)) for k in set(mix)|set(old['mix']))
                        allow=(distance>=4 or res['shared_resources']['available_ram_gib']>=old['available_ram']+8 or
                               res['shared_resources']['total_cpu_cores']-width<=old['external_cpu']-3)
                    if allow:
                        action=change(width+2,width,'trial','Real registered or eligible work remains and measured cgroup/VRAM/disk headroom permits the next tier.')
            effective=read(OVERRIDE)
            actuals={str(k):short(v) for k,v in accepted.items()}
            status=dict(as_of=snap['shanghai'],target=effective['target'],accepted=effective['accepted'],phase=effective['phase'],
                current_occupied=res['occupied'],peak_observed=max(v['occupied'] for v in batch),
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
            if final.exists() and read(final).get('completed') and not res['occupied']:break
            time.sleep(16)
if __name__=='__main__':main()
