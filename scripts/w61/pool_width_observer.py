"""Clock the actual W61 physics streams while changing only the shared pool width."""
import fcntl, json, os, sys, time
from pathlib import Path
from datetime import datetime
from statistics import mean, median
from collections import defaultdict
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
import lease
POOL=lease.POOL
LEARN=ROOT.parent/'MCP-RL-w61-learning'
RUN=LEARN/'work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01'
E=LEARN/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/e61-hybrid-m1-01'
OUT=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/capacity-20261129'
WORK=ROOT/'work/w61/pool/width-study-20261129'
SAMPLES=WORK/'clocks.jsonl'
OVERRIDE=POOL/'capacity-target.json'
def read(p):return json.loads(p.read_bytes())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.pending')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def classified(name):
    if name.startswith('w61-e-final-'):
        return 'long' if ('-short-' in name or '-recovered-' in name) else 'qualification'
    if name.startswith('w61-e61-hybrid-m1-01-'):
        return 'training' if '-train-v' in name else 'curve'
    return 'other'
def stamps(job):
    name=job['job'];kind=classified(name);out={}
    if kind in ('long','qualification'):
        p=RUN/'final-originals'/name/'live.json'
        if p.exists():
            x=read(p);out[name]=dict(kind=kind,physical_s=x['physical_time_s'],events=0,phase=x.get('phase'),pid=job['pid'])
    elif kind in ('training','curve'):
        h,role,v=name.removeprefix('w61-e61-hybrid-m1-01-').removesuffix('-solver-continuation').rsplit('-',2)
        for case in ('A','B'):
            base=RUN/h/f'{role}-{v[1:]}-{case}'
            duration=0.;events=0;phase=None;pid=None;sub=0
            for live in sorted(base.glob('*/live.json')):
                closed=live.with_name('result.json')
                a=read(closed) if closed.is_file() else read(live)
                duration+=a.get('physical_s',0);events+=a.get('observed',0);sub+=1
                if not closed.is_file():phase=a.get('phase');pid=a.get('pid')
            if sub:out[name+'/'+case]=dict(kind=kind,physical_s=duration,events=events,phase=phase,pid=pid)
    return out
def snapshot():
    config=read(POOL/'capacity.json');selection=read(OVERRIDE) if OVERRIDE.is_file() else {}
    target=selection.get('target',config['physical_slots'])
    jobs=[read(p) for p in (POOL/'jobs').glob('*.json')]
    running=[j for j in jobs if j['state']=='running'];waiting=[j for j in jobs if j['state']=='waiting']
    streams={}
    for j in running:streams.update(stamps(j))
    r=lease.resources()
    pressures={}
    for f in ('cpu','memory','io'):
        pressure=Path('/sys/fs/cgroup',f+'.pressure').read_text().splitlines()
        pressures[f]=[float(row.split()[1].split('=')[1]) for row in pressure]
    mem=lease.fields('memory.events');cpu=lease.fields('cpu.stat')
    return dict(time=time.time(),shanghai=lease.stamp(),target=target,
        occupied=sum(len(j['slots']) for j in running),jobs={j['job']:j['slots'] for j in running},
        waiting={j['job']:j['slots_requested'] for j in waiting},streams=streams,
        resources=r,pressure=pressures,oom_kill=int(mem['oom_kill']),cpu_usage_usec=int(cpu['usage_usec']),cpu_throttled_us=int(cpu.get('throttled_usec',0)))
def sample():
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'monitor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX if "--after-current" in sys.argv else fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            x=snapshot()
            with SAMPLES.open('a') as out:out.write(json.dumps(x,separators=(',',':'))+'\n')
            final=RUN/'parallel-final/live.json'
            if final.is_file() and (read(final).get('completed') or read(final).get('settled_with_blockers')) and not x['jobs'] and not x['waiting']:return
            time.sleep(8)
if __name__=='__main__':sample()
