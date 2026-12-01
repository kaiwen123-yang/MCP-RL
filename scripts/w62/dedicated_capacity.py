"""Admit larger W62 physics tiers only against useful work, measured capacity and D57 resource headroom."""
import fcntl
import json
import os
from pathlib import Path
import time

from w61.lease import POOL, current_capacity, stamp, write, w62_cpu_margin
from w62.width_measurement import WORK, SAMPLES, latest_rows, window, compare, summary

BASE=Path('/root/autodl-tmp/MCP-RL-w62')
REGISTER=BASE/'experiments/terrain_memory/w62/operations/dedicated-gpu.json'
RECEIPTS=BASE/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/operations/dedicated-physics'
STATE=WORK/'tier-policy.json'


def read(p):
    return json.loads(p.read_bytes())


def initialize_layout():
    # Capacity is an administrative property of the shared lock namespace. Preserve
    # the historical W61 source/config file and the identities of all active slots.
    settings=read(REGISTER)
    with (POOL/'admission.lock').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        sampling=settings.get('E_sampling')
        if sampling:
            registration=POOL/'w62-sampling-target.json'
            active=read(registration) if registration.is_file() else {}
            if any(active.get(k)!=v for k,v in sampling.items()):
                write(registration,dict(**sampling,at=stamp(),source=str(REGISTER)))
        location=POOL/'capacity.json'
        old=read(location)
        maximum = max(settings['physical_tiers'])
        if old.get('W62_dedicated_gpu_policy') == str(REGISTER) and len(old['cpu_groups']) >= maximum:
            return
        allowed=os.sched_getaffinity(0)
        occupied=set(v for grp in old['cpu_groups'] for v in grp)|set(old.get('offpool_render_cpus',[]))
        def core(cpu):
            path=Path('/sys/devices/system/cpu')/f'cpu{cpu}'/'topology/thread_siblings_list'
            return path.read_text().strip()
        seen={core(c) for c in occupied}
        groups=[list(g) for g in old['cpu_groups']]
        for c in sorted(allowed-occupied):
            if len(groups)>=max(settings['physical_tiers']):break
            identity=core(c)
            if identity not in seen:
                groups.append([c]);seen.add(identity)
        cfg=dict(old,cpu_groups=groups,trial_ceiling=len(groups),W62_dedicated_gpu_policy=str(REGISTER),
                 preceding_configuration=str(location.resolve()))
        new=WORK/'shared-capacity.json';write(new,cfg)
        link=location.with_name('capacity.w62-link')
        link.symlink_to(new);os.replace(link,location)
        write(WORK/'placement.json',dict(at=stamp(),prior=old['cpu_groups'],active_layout=groups,
            cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),prior_config=cfg['preceding_configuration'],
            capacity_target=current_capacity(cfg),peak_testable=len(groups)))


def publication(ref,cur,comp,verdict):
    RECEIPTS.mkdir(parents=True,exist_ok=True)
    receipt=dict(measured_at=stamp(),verdict=verdict,reference=summary(ref),trial=summary(cur),comparison=comp,
       intervals='Both endpoints at exact target occupancy; prefix, signed queries and both physical collectors are independently identified. '
                 'Clock changes at task boundaries are a lower bound. Identical job/branch ratios omit ended jobs.',
       raw_log=str(SAMPLES))
    write(RECEIPTS/f"width-{ref['width']}-{cur['width']}-{int(cur['last_unix'])}.json",receipt)


def resource_candidates(row,cfg):
    s=row['resources']; demands=row['waiting'].values()
    # Physical locks always make the final admission. Sums below only decide if another measured trial makes sense.
    return [d for d in demands if s['quota_cores']-s['total_cpu_cores']>=w62_cpu_margin(cfg)+d['cores']
            and s['available_ram_gib']>=cfg['spare_ram_gib']+d['ram_gib']
            and (d['gpu_mib']==0 or s['free_gpu_mib']>=cfg['spare_gpu_mib']+d['gpu_mib'])
            and s['scratch_free_gib']>=cfg['spare_scratch_gib']+d['scratch_gib']]


def write_target(old,target,accepted,why,row):
    with (POOL/'admission.lock').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        cfg=read(POOL/'capacity.json')
        if current_capacity(cfg)!=old:return
        instant=time.time()
        record=dict(at=stamp(),since=instant,decision_unix=instant,target=target,previous_target=old,accepted=accepted,
                    phase='w62_dedicated',reason=why,sample=row['resources'],waiting=len(row['waiting']))
        write(POOL/'capacity-target.json',record)
        with (BASE/'work/w62/pool/decisions.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        return instant


def adjust(row,recent):
    width=row['width'];cfg=read(POOL/'capacity.json');settings=read(REGISTER)
    direct=settings.get('production_dispatch',{})
    if direct.get('mode')=='direct':
        target=min(direct['maximum_physical_slots'],cfg.get('trial_ceiling',len(cfg['cpu_groups'])),len(cfg['cpu_groups']))
        state=read(STATE)
        if width!=target:
            since=write_target(width,target,state['accepted'],'Direct production admission authorized by user',row)
            if since is not None:state['since']=since
        state.update(mode='direct',direct_target=target)
        row.update(eligible_requests=len(resource_candidates(row,cfg)),last_change_unix=state['since'],
                   measured_accepted_width=state['accepted'],paired_ratio=None,dispatch_mode='direct')
        write(STATE,state);return
    tiers=[n for n in settings['physical_tiers'] if n<=len(cfg['cpu_groups'])]
    target=read(POOL/'capacity-target.json')
    if STATE.exists():state=read(STATE)
    else:state=dict(accepted=target.get('accepted',18),since=target['since'],declined={},last_result='initial measured 16/18 comparison')
    available=resource_candidates(row,cfg);p=row['resources']
    row['eligible_requests']=len(available)
    now=row['wall']
    pressure=all(r['resources']['io_pressure_pct']>cfg['max_io_pressure_pct'] or
                 r['resources']['available_ram_gib']<cfg['spare_ram_gib'] or
                 r['resources']['scratch_free_gib']<cfg['spare_scratch_gib'] for r in recent[-3:])
    next_width=None;why=None
    if len(recent)>=3 and pressure and width>min(tiers):
        next_width=max(n for n in tiers if n<width);state['accepted']=min(state['accepted'],next_width)
        why='Measured sustained RAM, disk or I/O pressure; above-target holders drain naturally'
    elif width>state['accepted']:
        if now-state['since']>=120:
            rows=latest_rows(SAMPLES,min(5400,max(1200,int(now-state['since'])+60)))
            trial=window(rows,width,state['since'])
            refpath=WORK/f"qualified-{state['accepted']}.json"
            if refpath.is_file() and trial['measured_wall_s']>=150:
                ref=read(refpath);ratio=compare(ref,trial)
                # Scheduling targets can exceed actual occupancy while storage drains.
                # An earlier interval with the same *observed* reference width in
                # this rollout often retains more of the currently active job families.
                prev=[dict(r,target=len(r['slots'])) for r in rows
                      if state['since']<=r['wall']<=trial['first_unix']]
                near=window(prev,state['accepted'])
                if near['measured_wall_s']>=120 and near['clock_slot_coverage']>=.7:
                    second=compare(near,trial)
                    if second['common_mix_fraction']>ratio['common_mix_fraction']:
                        second['previous_full_target_reference']={k:v for k,v in ratio.items() if k!='family_rates'}
                        second['chosen_reference']='preceding actual occupancy in the same trial, selected by workload overlap'
                        ref,ratio=near,second
                gain=ratio.get('same_mix_capacity_ratio')
                supported=ratio.get('common_mix_fraction',0)>=.6 or (
                    ratio.get('common_mix_fraction',0)>=.5 and ratio.get('matched_streams',0)>=4 and
                    (ratio.get('raw_rate_ratio') or 0)>1. and (ratio.get('matched_stream_speed_ratio') or 0)*width/ref['width']>1.)
                if gain is not None and supported and min(trial['clock_slot_coverage'],ref['clock_slot_coverage'])>=.7:
                    raw=ratio['raw_rate_ratio'];same=ratio['matched_stream_speed_ratio']
                    if (gain>=1.015 and (raw>=.96 or (same or 0.)*width/ref['width']>=1.015)):
                        publication(ref,trial,ratio,'accepted')
                        write(WORK/f'qualified-{width}.json',trial);state['accepted']=width
                        state['last_result']=dict(accepted=width,comparison=ratio)
                    elif trial['measured_wall_s']>=420 and gain<1.015:
                        publication(ref,trial,ratio,'return to measured tier')
                        state['declined'][str(width)]=dict(at=now,job_families=dict(trial['slot_seconds_by_family']),
                            reference_cpu=p['total_cpu_cores'],mix=sorted(set(row['waiting_job_families'])))
                        next_width=state['accepted'];why='No sustained increase in standardized simulation work'
    elif available and not pressure and width<max(tiers) and len(row['slots'])>=width-1 and now-state['since']>=90:
        up=min(n for n in tiers if n>width)
        old=state['declined'].get(str(up))
        changed=not old or (old['mix']!=sorted(set(row['waiting_job_families'])) or p['total_cpu_cores']<old['reference_cpu']-2)
        if changed and (not old or now-old['at']>=180):
            # Rebuild a same-work baseline after pressure previously drained the pool.
            refpath=WORK/f'qualified-{width}.json'
            if not refpath.exists():
                ref=window(latest_rows(SAMPLES,1800),width,state['since'])
                if ref['measured_wall_s']>=90:write(refpath,ref)
            if refpath.is_file():next_width=up;why='Measure the next tier with actual queued work and live resource admission'
    if next_width is not None:
        changed=write_target(width,next_width,state['accepted'],why,row)
        if changed is not None:state['since']=changed
    row.update(last_change_unix=state['since'],paired_ratio=None,measured_accepted_width=state['accepted'])
    write(STATE,state)
