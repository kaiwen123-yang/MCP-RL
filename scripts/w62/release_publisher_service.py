"""Switch administrative W62 publishers between completed scans on D57."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time

BASE=Path('/root/autodl-tmp')
ROOTS={'af':BASE/'MCP-RL-w62','control':BASE/'MCP-RL-w62-control','motion':BASE/'MCP-RL-w62-motion'}
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
ENTRY={'af':'w62.publish_material_joint','control':'scripts/w62/deliver_control.py','motion':'w62.motion.publish'}
LANES={'af':('material','joint'),'control':('control',),'motion':('motion',)}


def process_state(p):
    try:return (p/'stat').read_text().rsplit(')',1)[1].split()[0]
    except FileNotFoundError:return None


def descendants_or_payload(p):
    for task in (p/'task').iterdir():
        try:
            children=(task/'children').read_text().split()
            if any(process_state(Path('/proc')/c) not in (None,'Z','X') for c in children):return True
        except FileNotFoundError:continue
    for fd in (p/'fd').iterdir():
        try:path=os.readlink(fd)
        except FileNotFoundError:continue
        if '/dev/shm/w59-parts-' in path or path.endswith(('.npz','.mp4','.zip','.pkl.gz')):return True
    return False


def partial(root,lane):
    for group in LANES[lane]:
        for p in (root/REL/group/'delivery').glob('*.json'):
            try:d=json.loads(p.read_text())
            except (json.JSONDecodeError,FileNotFoundError):return True
            if d.get('status')=='partial':return True
    return False


def closed_video_read(pid,root):
    """A finished D native movie can be handed over while its closed NPZs are read for the summary."""
    if descendants_or_payload_for_upload(pid):return False
    for fd in (pid/'fd').iterdir():
        try:
            path=Path(os.readlink(fd))
            flags=next(l for l in (pid/'fdinfo'/fd.name).read_text().splitlines() if l.startswith('flags:')).split()[1]
        except (FileNotFoundError,StopIteration):continue
        if (int(flags,8)&os.O_ACCMODE)!=os.O_RDONLY or path.suffix!='.npz':continue
        for d in (path.parent,*path.parents):
            if not d.is_relative_to(root/'work/w62'):break
            if d.parent.name!='raw':continue
            marker=d/'video-asset.json'; result=d.parents[1]/'episodes'/(d.name+'.json')
            lease=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'/(d.name+'.json')
            if marker.is_file() and result.is_file() and lease.is_file():
                media=json.loads(marker.read_text());mp4=Path(media['path'])
                if json.loads(lease.read_text())['state']=='ended' and mp4.is_file() and mp4.stat().st_size==media['size']:return True
    return False


def descendants_or_payload_for_upload(p):
    for task in (p/'task').iterdir():
        try:
            if any(process_state(Path('/proc')/s) not in (None,'Z','X') for s in (task/'children').read_text().split()):return True
        except FileNotFoundError:continue
    for fd in (p/'fd').iterdir():
        try:
            name=os.readlink(fd)
            mode=next(l for l in (p/'fdinfo'/fd.name).read_text().splitlines() if l.startswith('flags:')).split()[1]
        except (FileNotFoundError,StopIteration):continue
        if '/dev/shm/w59-parts-' in name:return True
        if (int(mode,8)&os.O_ACCMODE)!=os.O_RDONLY and name.endswith(('.pending','.mp4','.zip','.npz','.json')):return True
    return False


def retire_old(pid,lane):
    p=Path('/proc')/str(pid)
    root=ROOTS[lane]
    while process_state(p) not in (None,'Z','X'):
        args=[os.fsdecode(a) for a in (p/'cmdline').read_bytes().split(b'\0') if a]
        embedded=any(Path(a).name=='release_publisher_service.py' for a in args)
        if embedded:
            receipt=BASE/'MCP-RL-w62/work/w62/release-volumes/services'/(lane+'.json')
            current=json.loads(receipt.read_text())
            matches=lane in args and current['pid']==pid and current['entry']==ENTRY[lane]
        else:matches=ENTRY[lane] in args
        if (p/'cwd').resolve()!=root or not matches:
            raise ValueError('Publisher PID or command changed; inspect its current ownership')
        # These two native loops sleep only outside a completed scan or during interrupted
        # transfer handling. A partial receipt, live child, open payload or native pack excludes handoff.
        asleep=(p/'wchan').read_text().strip()=='hrtimer_nanosleep' and not descendants_or_payload(p)
        reading_closed=(lane=='control' and closed_video_read(p,root))
        if not (asleep or reading_closed) or partial(root,lane):
            time.sleep(2);continue
        os.kill(pid,signal.SIGSTOP)
        try:
            while process_state(p) not in ('T','t',None,'Z','X'):time.sleep(.02)
            if process_state(p) in (None,'Z','X'):break
            if partial(root,lane):continue
            if reading_closed and not closed_video_read(p,root):continue
            if not reading_closed and descendants_or_payload(p):continue
            os.kill(pid,signal.SIGTERM)
            break
        finally:
            if process_state(p) not in (None,'Z','X'):os.kill(pid,signal.SIGCONT)
    while process_state(p) not in (None,'Z','X'):time.sleep(.1)


def main(lane, previous, adopted=None):
    root=ROOTS[lane]
    os.chdir(root)
    sys.path[:0]=[str(root/'scripts'),str(root/'scripts/w61/learning'),str(root/'src')]
    import publish_s1_w59 as publisher
    from w62 import release_volumes as route
    # Read a real remote catalog before releasing the previous administrative owner.
    releases=route.snapshot()
    if previous:
        retire_old(previous,lane)
        # Fresh imports after a long native bundle drains bind the final on-disk router.
        os.execv(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve()),lane,'--adopted-from',str(previous)])
    sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    registration=dict(lane=lane,pid=os.getpid(),previous_pid=adopted,started=route.timestamp(),root=str(root),
                      entry=ENTRY[lane],router=str(Path(route.__file__).resolve()),router_sha256=sha(route.__file__),
                      publisher=str(Path(publisher.__file__).resolve()),publisher_sha256=sha(publisher.__file__),
                      observed_volume_ids=[v['id'] for v in releases['volumes']],deadline=None,
                      wall_deadline_enabled=False,kill_on_conversation_end=False)
    route.write(route.WORK/'services'/(lane+'.json'),registration)
    print(json.dumps(registration),flush=True)
    if lane=='control':
        sys.argv=[str(root/ENTRY[lane]),'--watch']
        runpy.run_path(sys.argv[0],run_name='__main__')
    else:
        sys.argv=[ENTRY[lane]]
        runpy.run_module(ENTRY[lane],run_name='__main__',alter_sys=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('lane',choices=ROOTS)
    p.add_argument('--previous-pid',type=int)
    p.add_argument('--adopted-from',type=int)
    a=p.parse_args()
    main(a.lane,a.previous_pid,a.adopted_from)
