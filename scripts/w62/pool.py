"""Size the existing kernel-lock pool from pending real workloads and cgroup/physical-clock samples."""
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from w61.lease import POOL, current_capacity, resources, stamp, write

BASE=Path('/root/autodl-tmp/MCP-RL-w62')
WORK=BASE/'work/w62/pool'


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
    from w62.dedicated_capacity import initialize_layout, adjust
    from w62.pool_workload import job_family,settled

    WORK.mkdir(parents=True,exist_ok=True)
    lock=(WORK/'service.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    initialize_layout()
    previous=None
    recent=[]
    while True:
        row=sample(previous)
        row['waiting_job_families']=sorted({job_family(j) for j in row['waiting']})
        recent=(recent+[row])[-3:]
        adjust(row,recent)
        write(WORK/'state.json',row)
        with (WORK/'samples.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
        previous=row
        if not row['slots'] and not row['waiting'] and settled():return
        time.sleep(18)


if __name__=='__main__':main()
