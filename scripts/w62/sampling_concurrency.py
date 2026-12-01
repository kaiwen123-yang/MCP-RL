"""Measure independent live on-policy A/B collectors by process lineage, physical clocks and closed events."""
from collections import Counter,deque
import fcntl
import json
from pathlib import Path
import time

from w61.lease import POOL,stamp,write
from w62.pool_workload import BASE,settled

WORK=BASE/'work/w62/dedicated-gpu'
OUT=BASE/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/operations/dedicated-physics'
STUDY='w62-e-b0-execution-v1'


def read(p):return json.loads(p.read_bytes())


def process_info(pid,root):
    current=int(pid);start=None;seen=set()
    try:
        while current>1 and current not in seen:
            seen.add(current)
            fields=(Path('/proc')/str(current)/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0] in ('Z','X'):return None
            if start is None:start=int(fields[19])
            if current==int(root):return start
            current=int(fields[1])
    except FileNotFoundError:return None
    return None


def snapshot():
    slot_ids={}
    with (POOL/'admission.lock').open('r') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        for n in range(len(read(POOL/'capacity.json')['cpu_groups'])):
            path=POOL/f'slot-{n}.lock'
            if not path.exists():continue
            with path.open('r') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    key=json.load(f)['job']
                    if key.startswith('w62-e-streams-'):slot_ids.setdefault(key,[]).append(n)
    pairs={}
    for job,slots in sorted(slot_ids.items()):
        r=read(POOL/'jobs'/(job+'.json'))
        if len(slots)!=2 or r['state']!='running' or set(slots)!=set(r['slots']):continue
        method,seed,v=r['command'][-3:]
        head=f"{method.lower()}-s{seed}"
        root=Path(r['runtime'])/'work/w62/learning'/STUDY/head
        cases={}
        for arm in ('A','B'):
            paths=sorted((root/f'train-{int(v):03d}-{arm}').glob('*/live.json'),key=lambda p:p.stat().st_mtime,reverse=True)
            for p in paths:
                live=read(p);ticks=process_info(live['pid'],r['pid'])
                if ticks is not None:
                    cases[arm]=dict(pid=live['pid'],start_ticks=ticks,physics_s=live['physical_s'],closed=live['observed'],
                        requested=live.get('requested'),clock=str(p),episode=p.parent.name)
                    break
        if len(cases)==2 and cases['A']['pid']!=cases['B']['pid']:
            pairs[job]=dict(head=head,version=int(v),slots=slots,lease_pid=r['owner_pid'],worker_parent_pid=r['pid'],cases=cases)
    return dict(at=stamp(),wall=time.time(),live_slots=slot_ids,live_pairs=pairs,
                distinct_collector_pids=len({v['pid'] for p in pairs.values() for v in p['cases'].values()}))


def compare(old,now):
    advanced=[]
    for key in old['live_pairs'].keys() & now['live_pairs'].keys():
        a,b=old['live_pairs'][key],now['live_pairs'][key];cs={}
        for arm in ('A','B'):
            x,y=a['cases'][arm],b['cases'][arm]
            if (x['pid'],x['start_ticks'],x['episode'])!=(y['pid'],y['start_ticks'],y['episode']):break
            if y['physics_s']<=x['physics_s'] or y['closed']<=x['closed']:break
            cs[arm]=dict(pid=y['pid'],process_start_ticks=y['start_ticks'],sim_from=x['physics_s'],sim_to=y['physics_s'],
                        closed_from=x['closed'],closed_to=y['closed'],delta_closed=y['closed']-x['closed'],clock=y['clock'])
        if len(cs)==2:advanced.append(dict(lease=key,head=b['head'],version=b['version'],slots=b['slots'],cases=cs))
    return sorted(advanced,key=lambda p:p['lease'])


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with (WORK/'sampling-observer.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        history=deque(maxlen=18)
        while True:
            now=snapshot()
            write(WORK/'current-e-collectors.json',now)
            for old in history:
                elapsed=now['wall']-old['wall']
                if not 25<=elapsed<=120:continue
                valid=compare(old,now)
                registration=read(POOL/'w62-sampling-target.json')
                target=registration['preferred_active_E_collectors']
                measurements=[(n,OUT/f'E-collectors-{n}.json',False) for n in (6,8,10,12)]
                if old['at']>=registration['at']:
                    measurements.append((target,OUT/f'E-sampling-target-{target}.json',True))
                for n,dst,is_current_target in measurements:
                    if len(valid)*2<n:continue
                    if dst.exists() and (not is_current_target or read(dst).get('registration')==registration):continue
                    chosen=valid[:n//2]
                    assert len({r['head'] for r in chosen})==len(chosen)
                    ids={arm['pid'] for row in chosen for arm in row['cases'].values()}
                    assert len(ids)==n and len({s for row in chosen for s in row['slots']})==n
                    count=sum(arm['delta_closed'] for row in chosen for arm in row['cases'].values())
                    write(dst,dict(confirmed_collectors=n,distinct_policy_heads=len(chosen),from_shanghai=old['at'],to_shanghai=now['at'],
                        wall_s=elapsed,newly_closed_events_in_observed_streams=count,observed_closed_per_wall_min=60*count/elapsed,
                        definition='Same live native child PIDs, original A/B locks and same per-head version at both timestamps; each physical clock and closed event count strictly advanced. Observed progress is not an additional update-batch credit.',
                        registration=registration,pairs=chosen))
                    print(n,old['at'],now['at'],count,flush=True)
            history.append(now)
            if settled():return
            time.sleep(6)


if __name__=='__main__':main()
