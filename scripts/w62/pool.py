"""Size the existing kernel-lock pool from pending real workloads and cgroup/physical-clock samples."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from w61.lease import POOL, current_capacity, resources, stamp, write

BASE=Path('/root/autodl-tmp/MCP-RL-w62')
WORK=BASE/'work/w62/pool'
TIERS=(2,4,6,8,10,12,14,16)


def read(p):
    return json.loads(p.read_text())


def sample(previous):
    with (POOL/'admission.lock').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        cfg=read(POOL/'capacity.json')
        slots={}
        for i in range(len(cfg['cpu_groups'])):
            with (POOL/f'slot-{i}.lock').open('a+') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    f.seek(0);slots[i]=json.load(f)['job']
        live={};waiting={}
        for f in (POOL/'jobs').glob('*.json'):
            d=read(f)
            if d['state']=='waiting' and Path('/proc',str(d['owner_pid'])).exists():waiting[d['job']]=d['demand']
            if d['job'] in slots.values():live[d['job']]=d
        width=current_capacity(cfg)
    snap=resources();clocks={}
    for job,r in live.items():
        runtime=Path(r['runtime']); cmd=r['command'];paths=[]
        if job.startswith('w62-'):
            paths.extend((runtime/'work/w62-results').glob('*/raw/'+job+'/live.json'))
            for flag in ('--out','--output'):
                if flag in cmd:
                    top=Path(cmd[cmd.index(flag)+1])
                    paths.extend([top/'live.json',top/'query/live.json',top/'support/live.json'])
        found=[p for p in paths if p.is_file()]
        if found:
            p=max(found,key=lambda q:q.stat().st_mtime)
            d=read(p);v=d.get('physical_s',d.get('physical_time_s'))
            if v is not None:clocks[job]=dict(sim_s=v,updated=p.stat().st_mtime,path=str(p))
    rates={}
    if previous:
        for job in clocks.keys() & previous['clocks'].keys():
            old=previous['clocks'][job];new=clocks[job]
            dt=new['updated']-old['updated']
            if dt>0 and new['sim_s']>=old['sim_s']:
                rates[job]=(new['sim_s']-old['sim_s'])/dt
    return dict(at=stamp(),wall=time.time(),width=width,slots={str(k):v for k,v in slots.items()},
        waiting=waiting,resources=snap,clocks=clocks,sim_s_per_wall_s_by_job=rates)


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    lock=(WORK/'service.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prev=None;samples=[];switched=0.;baseline={};last_width=None
    if (WORK/'state.json').is_file():switched=read(WORK/'state.json').get('last_change_unix',0.)
    while True:
        row=sample(prev);s=row['resources'];width=row['width']
        if last_width!=width:samples=[];last_width=width
        samples=(samples+[row])[-12:]
        eligible=[d for d in row['waiting'].values() if s['quota_cores']-s['total_cpu_cores']-3>=d['cores'] and
            s['available_ram_gib']-3>=d['ram_gib'] and s['free_gpu_mib']-1200>=d['gpu_mib'] and
            s['scratch_free_gib']-6>=d['scratch_gib']]
        recent=samples[-3:]
        stress=all(x['resources']['io_pressure_pct']>12 or x['resources']['available_ram_gib']<3 or
                   x['resources']['scratch_free_gib']<6 for x in recent)
        rates={}
        for job in {j for x in samples for j in x['sim_s_per_wall_s_by_job']}:
            v=[x['sim_s_per_wall_s_by_job'][job] for x in samples if job in x['sim_s_per_wall_s_by_job']]
            if len(v)>=2:rates[job]=float(np.median(v))
        paired=[rates[j]/baseline[j] for j in rates.keys()&baseline.keys() if baseline[j]>0]
        ratio=float(np.median(paired)) if paired else None
        change=None
        if len(recent)==3 and stress and width>2:change=(max(v for v in TIERS if v<width),'sustained measured shared resource pressure')
        elif (len(eligible)>0 and len(row['slots'])>=width-1 and len(recent)>=2 and row['wall']-switched>=90
              and width<16 and all(x['resources']['io_pressure_pct']<=12 for x in recent)):
            up=min(v for v in TIERS if v>width)
            if (ratio is None or ratio*width/max(2,width-2)>=1.02) and (up<16 or (len(paired)>=2 and ratio>=.88)):
                change=(up,'ready physics with cgroup headroom; measured width trial')
        if change:
            target,why=change
            with (POOL/'admission.lock').open('a') as gate:
                fcntl.flock(gate,fcntl.LOCK_EX)
                cfg=read(POOL/'capacity.json')
                if current_capacity(cfg)==width:
                    switched=time.time()
                    decision=dict(at=stamp(),since=switched,decision_unix=switched,target=target,previous_target=width,
                        phase='w62_real_work',reason=why,sample=s,paired_previous_ratio=ratio,waiting=len(eligible),rates=rates)
                    write(POOL/'capacity-target.json',decision)
                    with (WORK/'decisions.jsonl').open('a') as out:out.write(json.dumps(decision)+'\n')
                    baseline=rates
        row.update(last_change_unix=switched,eligible_requests=len(eligible),paired_ratio=ratio)
        write(WORK/'state.json',row)
        with (WORK/'samples.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
        prev=row
        time.sleep(18)


if __name__=='__main__':main()
