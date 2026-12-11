"""Use two supplemental W61 slots for the already issued 005/006 physics children."""
import json,os,select,time
from pathlib import Path
from .resident import ROOT,DATA,POOL,FLAGS,read,put,head
from .storage import check,now
from .tail6 import TAIL,PAIR

def follow():
    src='0b5e5053d0d162fc9369da23ed3c2a4596e4f3d0'
    d=ROOT.parent/('MCP-RL-p02x-'+src[:12])
    g=read(d/'work/p02x/graph.json')
    parent=read(POOL/'jobs'/('p02x-'+g['hash'][:12]+'-'+TAIL+'-1.json'))
    check(g['sha']==src and parent['state']=='running' and parent['runtime']==str(d),'owner')
    check(parent['demand']['cores']==3 and len(parent['cpu_groups'])==len(parent['cpu_groups'][0])==1,'original affinity')
    groups=json.loads(os.environ['W61_PAIR_CPUS'])
    check(len(groups)==2 and set(groups[0]).isdisjoint(groups[1]),'supplemental lease')
    initial=set(parent['cpu_groups'][0])
    chosen=[a[0] for a in groups]
    check(set(chosen)<=os.sched_getaffinity(0) and initial.isdisjoint(chosen),'not granted')
    track={};poll=select.poll()
    try:
        for i,cpu in zip([5,6],chosen):
            folder=d/'work/p02x/artifacts'/TAIL/PAIR/f'attempt-{i:03d}'
            ident=read(folder/'identity.json')
            pid=ident['worker_pid'];proc=Path('/proc')/str(pid)
            fd=os.pidfd_open(pid)
            fields=(proc/'stat').read_text().split()
            check(ident['code']==src and (proc/'cwd').resolve()==d and int(fields[3])==parent['pid'] and
                  read(folder/'live.json')['pid']==pid and read(folder.with_suffix('.issued'))['id']==i and
                  os.sched_getaffinity(pid)==initial and len(list((proc/'task').iterdir()))==1,'foreign child')
            track[fd]=dict(id=i,pid=pid,birth=fields[21],cpu=cpu,steps=read(folder/'live.json')['steps'])
            poll.register(fd,select.POLLIN)
        for child in track.values():
            os.sched_setaffinity(child['pid'],{child['cpu']})
            check(os.sched_getaffinity(child['pid'])=={child['cpu']},'worker binding')
        record=dict(at=now(),source=head(),parent=parent['job'],initial=sorted(initial),granted=groups,
                    slots=os.environ['W61_SLOTS'],workers=list(track.values()),**FLAGS)
        put(DATA/'cpu-handoff.json',record)
        print(json.dumps(record),flush=True)
        while track:
            for fd,_ in poll.poll():
                poll.unregister(fd);os.close(fd);track.pop(fd)
        put(DATA/'cpu-released.json',dict(at=now(),ok=True,started=record['at'],**FLAGS))
    finally:
        for fd,child in track.items():
            f=Path('/proc')/str(child['pid'])/'stat'
            if f.is_file() and f.read_text().split()[21]==child['birth']:
                os.sched_setaffinity(child['pid'],initial)
            os.close(fd)
if __name__=='__main__':follow()
