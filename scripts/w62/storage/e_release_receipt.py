"""Summarize H readback and source disposition for each exact E path authorized at d81a5cbd."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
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


def main():
    data=subprocess.check_output(['git','show',COMMIT+':'+DOC.as_posix()],cwd=E)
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
            raise SystemExit(f"{x['label']}: verified H paths {len(rows)}/{x['current_source_file_count']}. Await the current batch.")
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
    basis=read(E/DOC)
    holds=[]
    for x in notice['explicit_holds']:
        p=Path(x['exact_source_directory'])
        holds.append(dict(path=str(p),exists_on_D57=p.is_dir(),reason=x['reason']))
        if not p.is_dir():raise ValueError('Pinned source absent: '+str(p))
    study=Path(notice['first_physics_path_manifest']['path']).parent.parent
    heads=sorted(list(study.glob('*/policy-001.pt')))
    if len(heads)!=15:raise ValueError('Frozen resumable first-update heads not present')
    held=next(x for x in notice['explicit_holds'] if '/e-exec-s6202/train-000-A' in x['exact_source_directory'])
    held_root=Path(held['exact_source_directory'])
    if not any(held_root.glob('*/trajectory.npz')):raise ValueError('Raw margin replay source unavailable')
    report=dict(asof=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),owner_commit=COMMIT,
        candidate_manifest=DOC.as_posix(),candidate_manifest_sha256=hashlib.sha256(data).hexdigest(),
        included_directories=len(groups),H_verified_original_paths=sum(g['H_verified_files'] for g in groups),
        H_logical_bytes=sum(g['H_logical_bytes'] for g in groups),content_distinct_sha256=len(hashes),
        content_unique_bytes=sum(hashes.values()),D57_outcomes=dict(after),D57_freed_bytes=sum(g['D57_freed_bytes'] for g in groups),
        verified_preexisting_relative_paths_from_batch_0002=all_historical.get('batch-0002',0),
        new_paths_after_old_paired_response_batch=sum(v for b,v in all_historical.items() if b!='batch-0002'),
        preserved_E60_predecessors=sum(g['verified_successor_compact_inputs'] for g in groups),
        preserved_first_update_heads=len(heads),runtime_qualified_physics_by_this_transfer=0,holds=holds,
        release_receipts=sorted(release_verified),batches=batches,groups=groups)
    out=CONTROL/REL/'control/storage/e-first-physics-d81a5cbd.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ['included_directories','H_verified_original_paths','H_logical_bytes','content_distinct_sha256','content_unique_bytes','D57_outcomes','D57_freed_bytes','verified_preexisting_relative_paths_from_batch_0002','new_paths_after_old_paired_response_batch','preserved_E60_predecessors','preserved_first_update_heads']}))


if __name__=='__main__':main()
