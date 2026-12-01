"""Read ordinary W62 training receipts until a cached A/B pair advances and credits a real update."""
import hashlib
import json
import os
from pathlib import Path
import time

from w61.lease import POOL,stamp,write

ROOT=Path(__file__).resolve().parents[2]
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
OUT=ROOT/REL/'operations/formal-m1-cache'
REG=POOL/'w62-production-execution.json'
STUDY='w62-e-b0-execution-v1'


def read(path):
    return json.loads(path.read_bytes())


def ancestry(pid):
    chain=[]
    while pid>1 and pid not in chain:
        chain.append(pid)
        try:parts=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        except FileNotFoundError:break
        pid=int(parts[1])
    return chain


def physical_rows(j,base):
    method,seed,version=j['command'][-3:]
    folder=base/(method.lower()+'-s'+seed)
    result={}
    for case in ('A','B'):
        proofs=sorted((folder/f'train-{int(version):03d}-{case}').glob('*/w62-m1-execution.json'),
                      key=lambda p:p.stat().st_mtime,reverse=True)
        for p in proofs:
            hit=read(p)
            if hit['cache_hits']<=0 or hit['lease']!=j['job']:continue
            live=p.with_name('live.json');identity=p.with_name('identity.json')
            if not live.is_file() or not identity.is_file():continue
            clock=read(live);model=read(identity)
            result[case]=dict(pid=hit['pid'],ancestry=ancestry(hit['pid']),impl=hit,
                physical_clock_s=clock['physical_s'],closed_events=clock['observed'],
                source_commit=model['source_commit'],actor_sha=model['actor_sha'],
                case=model['case'],episode=model['episode'],raw=str(p.parent))
            break
    return result


def finish_record(j,rows,stamp_file,ledger):
    method,seed,v=j['command'][-3:]
    receipt=ledger/(method.lower()+'-s'+seed)/f'train-{int(v):03d}.json'
    if not receipt.is_file():return False
    u=read(receipt)
    if u.get('status')!='updated' or j.get('state')!='ended':return False
    write(stamp_file,dict(recorded=stamp(),job=j['job'],implementation=j['w62_m1_execution'],
        parent_lease_pid=j['owner_pid'],native_parent_pid=j['pid'],slots=j['slots'],start=j['started'],end=j['ended'],
        exit_code=j['exit_code'],actual_update_time_unix=receipt.stat().st_mtime,training_receipt=str(receipt),
        receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),requested=u['requested'],closed=u['closed'],used=u['new_used'],
        cumulative_used_this_head=u['cumulative_used'],physical_steps=u['new_physical_steps'],
        training_simulated_s=u['new_training_simulation_s'],checkpoint_sha256=u['new_checkpoint_sha256'],cases=rows))
    return True


def main():
    registration=read(REG);runtime=Path(registration['runtime'])
    base=runtime/'work/w62/learning'/STUDY;ledger=runtime/REL/'learning'/STUDY
    first=OUT/'first-live-sampling.json';closed=OUT/'first-credited-batch.json';seen={}
    while not (first.is_file() and closed.is_file()):
        jobs=[]
        for p in (POOL/'jobs').glob('w62-e-streams-*.json'):
            j=read(p)
            if j.get('w62_m1_execution') and j['state'] in ('running','ended'):jobs.append(j)
        for j in sorted(jobs,key=lambda r:r['started']):
            rows=physical_rows(j,base)
            if len(rows)!=2:continue
            if not closed.exists() and finish_record(j,rows,closed,ledger):print('ordinary update',j['job'],flush=True)
            if first.exists() or j['state']!='running':continue
            if not all(j['pid'] in v['ancestry'] for v in rows.values()):continue
            key=(j['job'],rows['A']['pid'],rows['B']['pid'])
            if key not in seen:
                seen[key]=(time.time(),stamp(),rows)
                continue
            t0,begin,old=seen[key];elapsed=time.time()-t0
            if elapsed<15:continue
            if not all(rows[c]['physical_clock_s']>old[c]['physical_clock_s'] and
                       rows[c]['closed_events']>old[c]['closed_events'] for c in rows):continue
            write(first,dict(from_shanghai=begin,to_shanghai=stamp(),wall_s=elapsed,job=j['job'],
                tmux='w62-e-93c793039076',lease_pid=j['owner_pid'],native_parent_pid=j['pid'],slots=j['slots'],
                registered=j['registered'],started=j['started'],implementation=j['w62_m1_execution'],
                raw_clock_from={c:{k:a[k] for k in ('pid','physical_clock_s','closed_events')} for c,a in old.items()},
                raw_clock_to=rows,additional_comparison_or_test_episodes=0))
            print('native observer hits and physical progression',j['job'],flush=True)
        if not(first.exists() and closed.exists()):time.sleep(12)


if __name__=='__main__':main()
