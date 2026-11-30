"""Summarize H readback and source disposition for each exact E path authorized at d81a5cbd."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import time
from zoneinfo import ZoneInfo

BASE=Path('/root/autodl-tmp')
CONTROL=BASE/'MCP-RL-w62-control'
E=BASE/'MCP-RL-w62-learning'
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
DOC=REL/'learning/w62-e-b0-execution-v1/runs/93c793039076/retirement-candidates.json'
COMMIT='d81a5cbd097cb5cf3af5c0f77a92eec68a87f282'
ARCH=BASE/'.mcp-rl-w62-closed-20261130'


def read(p):return json.loads(p.read_text())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def summarize(commit,output=None):
    commit=subprocess.check_output(['git','rev-parse',commit+'^{commit}'],cwd=E,text=True).strip()
    data=subprocess.check_output(['git','show',commit+':'+DOC.as_posix()],cwd=E)
    notice=json.loads(data)
    directories={c['exact_source_directory']:{'candidate':c,'rows':{}} for c in notice['candidates']}
    batches={}
    all_historical=Counter()
    for batch in sorted(ARCH.glob('batch-*')):
        ack=batch/'H-client-final.json';proof=batch/'complete-H-proof.json';final=batch/'D57-final.json'
        if not ack.exists():continue
        h,rd,out=read(ack),read(proof),read(final)
        if not rd['all_readback'] or rd['manifest_sha256']!=h['source_manifest_sha256'] or out['manifest_sha256']!=rd['manifest_sha256']:raise ValueError(batch)
        unique=0
        with sqlite3.connect((batch/'source.sqlite').as_uri()+'?mode=ro',uri=True) as db:
            for root,entry in directories.items():
                rows=db.execute('select path,n,h,status,freed from files where path>=? and path<?',(root+'/',root+'0'))
                for path,n,obj,status,freed in rows:
                    unique+=1;entry['rows'][path]=(n,obj,status,freed,batch.name)
        if unique:
            batches[batch.name]=dict(matched_E_paths=unique,whole_batch_files=rd['files'],
                whole_batch_logical_bytes=rd['bytes'],whole_batch_unique_objects=rd['objects'],
                previously_existing_H_unique_bytes=rd['reused_unique_bytes'],H_final_sha256=h['H_final_sha256'],
                manifest_sha256=rd['manifest_sha256'],H_complete_at=rd['at'],D57_complete_at=out['at'],
                H_catalog=f'H:/MPC+RL/00_catalog/migration-20261130-w62-closed-{batch.name[-4:]}')
    groups=[];hashes={};after=Counter(); release_verified=set()
    for root,entry in directories.items():
        x=entry['candidate'];rows=entry['rows']
        if len(rows)!=x['current_source_file_count']:
            return None
        statuses=Counter(v[2] for v in rows.values());region=sum(v[0] for v in rows.values())
        existing={str(p) for p in Path(root).rglob('*') if p.is_file()}
        known_online={s for s,v in rows.items() if v[2].startswith('retained')}
        if existing!=known_online: raise RuntimeError(f'Actual source disposition changed in {root}')
        if x.get('current_logical_bytes',region)!=region:raise ValueError('Logical size differs for '+root)
        for n,k,_,_,b in rows.values():hashes[k]=n;all_historical[b]+=1
        kept=[dict(path=str(k),sha256=v[1],bytes=v[0],reason=v[2]) for k,v in rows.items() if v[2]!='removed']
        for successor in x.get('preserved_successor_inputs',[]):
            path=Path(successor['path'])
            if not path.is_file() or digest(path)!=successor['sha256']:raise ValueError('Preserved E60 prerequisite differs')
        rec=E/x['release_receipt']
        if digest(rec)!=x['release_receipt_sha256'] or read(rec)['status']!='verified':raise ValueError('Release receipt drift')
        release_verified.add(x['release_receipt'])
        group=dict(label=x['label'],exact_source_directory=root,matched_H_release_receipt=x['release_receipt'],
                   sha256_of_release_receipt=x['release_receipt_sha256'],H_verified_files=len(rows),H_logical_bytes=region,
                   D57_outcomes=dict(statuses),D57_freed_bytes=sum(v[3] for v in rows.values()),H_batches=sorted(set(v[4] for v in rows.values())),
                   online_after=kept,verified_successor_compact_inputs=len(x.get('preserved_successor_inputs',[])))
        groups.append(group);after.update(statuses)
    holds=[]
    for x in notice['explicit_holds']:
        p=Path(x['exact_source_directory'])
        holds.append(dict(path=str(p),exists_on_D57=p.is_dir(),reason=x['reason']))
        if not p.is_dir():raise ValueError('Pinned source absent: '+str(p))
    study=Path(notice['first_physics_path_manifest']['path']).parent.parent
    heads=sorted(list(study.glob('*/policy-001.pt')))
    if len(heads)!=15:raise ValueError('Frozen resumable first-update heads not present')
    for held in notice['explicit_holds']:
        if '/e-exec-s6202/train-000-A' in held['exact_source_directory']:
            held_root=Path(held['exact_source_directory'])
            if not any(held_root.glob('*/trajectory.npz')):raise ValueError('Raw margin replay source unavailable')
    original=json.loads(subprocess.check_output(['git','show',COMMIT+':'+DOC.as_posix()],cwd=E))
    previous_dirs={c['exact_source_directory'] for c in original['candidates']}
    added=[g for g in groups if g['exact_source_directory'] not in previous_dirs]
    increment=dict(relative_to=COMMIT,new_directories=len(added),new_H_paths=sum(g['H_verified_files'] for g in added),
        new_logical_bytes=sum(g['H_logical_bytes'] for g in added),new_D57_freed_bytes=sum(g['D57_freed_bytes'] for g in added),
        new_retired_paths=sum(g['D57_outcomes'].get('removed',0) for g in added))

    report=dict(asof=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),owner_commit=commit,increment_since_first_45=increment,
        candidate_manifest=DOC.as_posix(),candidate_manifest_sha256=hashlib.sha256(data).hexdigest(),
        included_directories=len(groups),H_verified_original_paths=sum(g['H_verified_files'] for g in groups),
        H_logical_bytes=sum(g['H_logical_bytes'] for g in groups),content_distinct_sha256=len(hashes),
        content_unique_bytes=sum(hashes.values()),D57_outcomes=dict(after),D57_freed_bytes=sum(g['D57_freed_bytes'] for g in groups),
        verified_preexisting_relative_paths_from_batch_0002=all_historical.get('batch-0002',0),
        new_paths_after_old_paired_response_batch=sum(v for b,v in all_historical.items() if b!='batch-0002'),
        preserved_E60_predecessors=sum(g['verified_successor_compact_inputs'] for g in groups),
        preserved_first_update_heads=len(heads),runtime_qualified_physics_by_this_transfer=0,holds=holds,
        release_receipts=sorted(release_verified),batches=batches,groups=groups)
    out=output or CONTROL/REL/'control/storage/e-closed-raw.json'
    previous=read(out) if out.is_file() else {}
    if previous.get('owner_commit')!=commit or previous.get('batches')!=batches or previous.get('D57_outcomes')!=dict(after):
        tmp=out.with_suffix('.pending');tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(out)
        subprocess.run(['git','add','--',str(out)],cwd=CONTROL,check=True)
        staged=subprocess.run(['git','diff','--cached','--quiet','--',str(out)],cwd=CONTROL)
        if staged.returncode==1:
            subprocess.run(['git','commit','-qm','Reconcile release-closed E sources against H readback and live recovery inputs','--',str(out)],cwd=CONTROL,check=True)
        elif staged.returncode:staged.check_returncode()
        print(json.dumps({k:report[k] for k in ['owner_commit','included_directories','H_verified_original_paths','H_logical_bytes','content_unique_bytes','D57_outcomes','D57_freed_bytes','increment_since_first_45','preserved_E60_predecessors','preserved_first_update_heads']}),flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--owner-commit')
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    event=None
    while True:
        commit=a.owner_commit or subprocess.check_output(['git','log','-1','--format=%H','--',DOC.as_posix()],cwd=E,text=True).strip()
        observed=(commit,tuple(sorted(p.parent.name for p in ARCH.glob('batch-*/H-client-final.json'))))
        if observed!=event:
            data=summarize(commit);event=observed
            if not a.watch and data is None:raise SystemExit('Pending H readback in the named owner manifest')
        if not a.watch:break
        time.sleep(30)


if __name__=='__main__':main()
