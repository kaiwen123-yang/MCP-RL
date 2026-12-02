"""Account for sealed W62 E native blocks once in the existing physical slot records."""
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time

from w61.lease import POOL, stamp, write
from w62.pool_workload import BASE, clock_paths, settled

WORK=BASE/'work/w62/dedicated-gpu'
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
REFERENCE=WORK/'native-disk-reference.json'
GIB=2**30


def read(p):return json.loads(p.read_bytes())


def reference():
    if REFERENCE.is_file():return read(REFERENCE)
    control=BASE.parent/'MCP-RL-w62-control'
    old=read(BASE.parent/'MCP-RL-w62-publish'/REL/'operations/native-e600-block-reference.json')
    refs=[]
    for src in sorted((control/REL/'control/attempts').glob('w62-bd-*e600.json')):
        d=read(src);root=Path(d['raw']);receipt=control/REL/'control'/d['receipt'];rec=read(receipt)
        if not (d['stage_status']=='passed' and rec['status']=='verified'):continue
        chunks=list(root.glob('material-[0-9][0-9][0-9][0-9].npz'))
        if len(chunks)<600:continue
        total=sum(p.stat().st_blocks*512 for p in root.rglob('*') if p.is_file() and not p.is_symlink())
        # The video can already be archived separately before the native stream handoff.
        if not list(root.glob('*.mp4')):
            total+=sum(((a['size']+4095)//4096)*4096 for a in rec['assets'] if a['name'].endswith('.mp4'))
        refs.append(dict(attempt=d['attempt'],allocated_B=total,receipt=str(receipt),chunks=len(chunks)))
    floor=max([old['largest_entire_historic_E600_allocated_B']]+[v['allocated_B'] for v in refs])
    result=dict(at=stamp(),e600_reference_floor_B=floor,previous_floor_B=old['largest_entire_historic_E600_allocated_B'],verified_references=refs)
    write(REFERENCE,result);return result


def live_slots(kinds):
    answer=[]
    for i in range(len(read(POOL/'capacity.json')['cpu_groups'])):
        p=POOL/f'slot-{i}.lock'
        if not p.exists():continue
        with p.open('r') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                slot=json.load(f);job=slot['job']
                if job.startswith('w62-e-final-') and any(kind in job for kind in kinds):
                    answer.append((i,slot))
    return answer


def closed_bytes(root,start,dev):
    count=0;allocated=0; names=[]
    for folder,pattern in [(root,'material'),(root,'physical'),(root/'w55-f','control')]:
        numbered=sorted((int(p.stem.rsplit('-',1)[1]),p) for p in folder.glob(pattern+'-[0-9]*.npz') if p.stem.rsplit('-',1)[1].isdigit())
        for serial,p in numbered[:-1]:
            try:s=p.lstat()
            except FileNotFoundError:continue
            if s.st_dev!=dev or s.st_nlink!=1 or not stat.S_ISREG(s.st_mode) or min(s.st_ctime,s.st_mtime)<start:continue
            names.append((str(p.relative_to(root)),s.st_ino,s.st_blocks*512))
            allocated+=s.st_blocks*512;count+=1
    sig=hashlib.sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()
    return allocated,count,sig


def reconcile(floor, kinds, latest_name, first_name):
    with (POOL/'admission.lock').open('a') as g:
        fcntl.flock(g,fcntl.LOCK_EX);owners=live_slots(kinds)
    measured=[]
    for i,entry in owners:
        name=entry['job'];r=read(POOL/'jobs'/(name+'.json'))
        if r['state']!='running' or r['slots_requested']!=1:continue
        candidates={p.parent.resolve() for p in clock_paths(r) if p.is_file()}
        if len(candidates)!=1:continue
        root=candidates.pop();declared=float(r['demand']['scratch_gib'])
        alloc,n,sig=closed_bytes(root,entry['start'],POOL.stat().st_dev)
        credit=max(0,min(alloc,int(declared*GIB)-floor))
        measured.append(dict(slot=i,job=name,started=entry['start'],declared_GiB=declared,closed_native_alloc_B=alloc,
                             files=n,identity_sha256=sig,credited_B=credit,remaining_GiB=declared-credit/GIB,root=str(root)))
    accepted=[]
    with (POOL/'admission.lock').open('a') as g:
        fcntl.flock(g,fcntl.LOCK_EX)
        for item in measured:
            p=POOL/f"slot-{item['slot']}.lock"
            with p.open('r+b',buffering=0) as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:continue
                old=f.read();entry=json.loads(old)
                if (entry['job'],entry['start'])!=(item['job'],item['started']):continue
                if entry.get('original_total_scratch_gib',entry['scratch_gib'])!=item['declared_GiB']:continue
                # Preserve the kernel lock inode and its original size commitment. All
                # readers share the admission mutex; the holder and child are untouched.
                entry.update(original_total_scratch_gib=item['declared_GiB'],scratch_gib=item['remaining_GiB'],
                             sealed_E_native_credit_B=item['credited_B'])
                new=json.dumps(entry,separators=(',',':')).encode()
                os.pwrite(f.fileno(),new.ljust(max(len(new),len(old)),b' '),0)
                accepted.append(item)
    out=dict(at=stamp(),retained_entire_E600_floor_B=floor,active_holders=accepted,
        credited_B=sum(v['credited_B'] for v in accepted),unchanged_shared_free_margin_GiB=read(POOL/'capacity.json')['spare_scratch_gib'],
        meaning='Declared whole-run commitment minus measured closed exclusive chunks already counted as allocated disk. Every live holder also retains a full historical native E600 floor. No output is moved.')
    write(WORK/latest_name,out)
    proof=BASE/REL/'operations/dedicated-physics'/first_name
    if out['credited_B'] and not proof.exists():write(proof,dict(reference=reference(),**out))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--medium-outputs',action='store_true')
    medium=parser.parse_args().medium_outputs
    if medium:
        kinds=('-short-', '-e300-nominal-')
        service,latest,first='medium-native-credit.lock','current-medium-native-commitment.json','first-medium-native-disk-reconciliation.json'
    else:
        kinds=('-recovered-','-e600-nominal-')
        service,latest,first='native-credit.lock','current-native-commitment.json','first-native-disk-reconciliation.json'
    with (WORK/service).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        floor=reference()['e600_reference_floor_B']
        while True:
            reconcile(floor,kinds,latest,first)
            if settled():break
            time.sleep(20)
