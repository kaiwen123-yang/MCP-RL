"""Credit already allocated immutable P2 arms against the original four-arm scratch reservation."""
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat

from w61.lease import GIB, POOL, stamp

JOB_ROOT=Path('/root/autodl-tmp/MCP-RL-w63/work/w63/jobs')
ARMS=('A0C0','A0C1','A1C0','A1C1')
KIND='w63_sealed_p2_arms'
OUTPUT=POOL/'w63-p2-sealed-arms.json'

def read(path):
    return json.loads(path.read_bytes())

def live_holders():
    holders=[]
    with (POOL/'admission.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for index in range(len(read(POOL/'capacity.json')['cpu_groups'])):
            with (POOL/f'slot-{index}.lock').open('r') as f:
                try:
                    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    slot=json.load(f)
                    if slot['job'].startswith('w63-p2-ac-'):
                        holders.append((index,slot))
    return holders

def sealed_arm(path,device,start):
    digest=hashlib.sha256()
    files=allocated=0
    for root,dirs,names in os.walk(path,followlinks=False):
        dirs.sort()
        for name in sorted(names):
            file=Path(root)/name
            s=file.lstat()
            if (not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or s.st_dev!=device
                    or min(s.st_ctime,s.st_mtime)<start):continue
            digest.update(json.dumps([str(file.relative_to(path)),s.st_dev,s.st_ino,s.st_size,s.st_blocks,s.st_mtime_ns],separators=(',',':')).encode()+b'\n')
            allocated+=s.st_blocks*512
            files+=1
    return dict(files=files,allocated_bytes=allocated,source_stat_sha256=digest.hexdigest(),
                receipt_sha256=hashlib.sha256((path/'result.json').read_bytes()).hexdigest())

def measure():
    maxima=Counter();rows={}
    for index,slot in live_holders():
        job=slot['job'];ticket=read(POOL/'jobs'/(job+'.json'))
        if ticket['state']!='running' or ticket['slots_requested']!=1:continue
        name=job.removeprefix('w63-')
        folder=JOB_ROOT/name
        running=folder/'running.json'
        if not running.exists():continue
        started=slot['start'];device=POOL.stat().st_dev
        arms={}
        for entry in read(running)['queries']:
            arm=entry['arm'];path=folder/arm
            if arm not in ARMS or Path(entry['file']).resolve()!=(path/'result.json').resolve():continue
            result=read(path/'result.json')
            if result['query_steps']!=entry['physical_steps']:continue
            arms[arm]=sealed_arm(path,device,started)
            maxima[arm[-2:]]=max(maxima[arm[-2:]],arms[arm]['allocated_bytes'])
        if arms:
            rows[job]=dict(slot=index,slot_started_unix_s=started,declared_gib=slot['scratch_gib'],
                           physical_pid=ticket['pid'],runtime=ticket['runtime'],device=device,arms=arms)
    for row in rows.values():
        remaining=[a for a in ARMS if a not in row['arms']]
        # Retain at least the empirical maximum per unfinished planner arm.
        # If no matching completed arm exists, retain the full gross reservation.
        gross=int(row['declared_gib']*GIB)
        floor=sum(maxima[a[-2:]] for a in remaining) if all(a[-2:] in maxima for a in remaining) else gross
        allocated=sum(v['allocated_bytes'] for v in row['arms'].values())
        row.update(future_output_floor_bytes=floor,credited_bytes=max(0,min(allocated,gross-floor)))
    data=dict(schema=KIND,observed=stamp(),completed_maximum_by_planner=dict(maxima),jobs=rows,
              credited_bytes=sum(v['credited_bytes'] for v in rows.values()))
    tmp=OUTPUT.with_name(OUTPUT.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(OUTPUT)
    return data

if __name__=='__main__':
    evidence=measure()
    print(evidence['observed'],len(evidence['jobs']),round(evidence['credited_bytes']/GIB,3),'GiB sealed')
