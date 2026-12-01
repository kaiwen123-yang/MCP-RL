"""MCP-RL closed process products only. No robot/support/checkpoint arrays enter this selection."""
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
import zipfile
import zlib
from zoneinfo import ZoneInfo

BASE=Path('/root/autodl-tmp')
CONTROL=BASE/'MCP-RL-w62-control'
CTL=BASE/'.mcp-rl-w62-closed-20261130'
OLD=BASE/'.mcp-rl-project-process-20261130'
S=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12')
DATA=CONTROL/S/'w62/control'
POOL=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
TAG='w62-research'
W62_PREFIX=BASE/'MCP-RL-w62'
os.environ.setdefault('GH_PROMPT_DISABLED','1')

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')

def read(p):
    return json.loads(p.read_text())

def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(x,ensure_ascii=False)+'\n');tmp.replace(p)

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def links_open():
    found=set()
    for folder in Path('/proc').glob('[0-9]*/fd'):
        try: items=list(folder.iterdir())
        except OSError:continue
        for p in items:
            try: st=p.stat();found.add((st.st_dev,st.st_ino))
            except OSError:pass
    return found

from raw_policy import list_candidates, valid_row
from owner_members import verified_publication, part_identity
from disturbance_closure import nominal_pin

def old_candidates():
    rows=[]
    base=BASE/'MCP-RL-w42'
    receipt=CONTROL/S/'w43-optimizer-inputs/delivery.json'
    original=read(receipt);p=base/original['archive']
    if p.is_file() and original['status']=='published':
        rows.append(dict(path=str(p),kind='expanded_W43_release_package',source=str(receipt),
                         sha256=original['sha256'],size=original['size'],asset_id=original['asset_id'],
                         release=original['release_url'],replica=str(base)))
    owner=BASE/'MCP-RL-w61-learning'
    for rec in (owner/S/'w61/learning/delivery').glob('w61-E-*-real-*.json'):
        d=read(rec)
        if d['status']!='verified':continue
        for k,path in d['roots'].items():
            if not k.startswith('physics/train-'):continue
            for log in Path(path).glob('*/r60-python-stacks.log'):
                if log.is_symlink() or not log.is_file() or not log.stat().st_size:continue
                tail=log.parent/'result.json'
                if not tail.is_file(): continue
                ident=read(tail)
                if ident.get('error') is None and ident['reason'] in ('batch_cut','horizon','success'):
                    rows.append(dict(path=str(log),kind='closed_E_training_diagnostic_stack_log',
                             source=str(rec),terminal=str(tail),released_root=path,release=d['release']))
    return rows

def closed_videos():
    rows=[]
    for rec in (DATA/'delivery').glob('*.json'):
        d=read(rec)
        if d.get('status')!='verified':continue
        lease=POOL/(d['label']+'.json')
        if not lease.is_file() or read(lease)['state']!='ended':continue
        raw=Path(d['roots']['episode'])
        f=raw/'full-mission-material-overlay.mp4'
        if not f.is_file() or f.is_symlink() or not verified_publication(d):continue
        for asset in d['assets']:
            if asset['name']==d['label']+'-full.mp4':
                rows.append(dict(path=str(f),kind='verified_closed_W62_render',source=str(rec),lease=str(lease),
                        sha256=asset['digest'].removeprefix('sha256:'),size=asset['size'],
                        asset_id=asset['asset_id'],release=part_identity(d,dict(asset=asset['name']))['release'],video_name=asset['name']))
    return rows

def replica_ok(row):
    path=Path(row['path']);root=Path(row['replica'])
    checked=0
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            if item.is_dir() or item.filename=='work/r11-frozen/S5-r32/build.log':continue
            target=root/item.filename
            if not target.is_file() or not target.resolve().is_relative_to(BASE) or target.stat().st_size!=item.file_size:return False
            crc=0
            with target.open('rb') as f:
                for blob in iter(lambda:f.read(2**20),b''):crc=zlib.crc32(blob,crc)
            if crc!=item.CRC:return False
            checked+=1
    return checked==147

def valid(row):
    p=Path(row['path'])
    if not p.is_file() or p.is_symlink() or p.parent!=p.parent.resolve():return False
    kind=row['kind']
    if kind=='H_verified_prior_consumer_released':
        data=read(Path(row['prior_receipt']))
        return (data.get('phase')=='H_verified_D57_retired' and not nominal_pin(p,DATA/'comparisons') and
                sha(p)==row['sha256'] and verified_publication(read(Path(row['release_receipt']))))
    if kind=='verified_closed_W62_native_source':return valid_row(row)
    if kind=='expanded_W43_release_package':
        d=read(Path(row['source']))
        return d['status']=='published' and d['remote_digest']=='sha256:'+row['sha256'] and replica_ok(row)
    if kind=='closed_E_training_diagnostic_stack_log':
        d=read(Path(row['source']));result=read(Path(row['terminal']))
        # This periodic native-stack progress log is never a training or recovery input.
        return (d['status']=='verified' and p.name=='r60-python-stacks.log' and
                p.parent.parent==Path(row['released_root']) and row['released_root'] in d['roots'].values()
                and result['reason'] in ('batch_cut','horizon','success') and result.get('error') is None)
    if kind=='verified_closed_W62_render':
        d=read(Path(row['source']))
        return (verified_publication(d) and read(Path(row['lease']))['state']=='ended' and
                any(a['name']==row['video_name'] and a['size']==p.stat().st_size and a['digest']=='sha256:'+row['sha256'] for a in d['assets'])
                and (DATA/'attempts'/(d['label']+'.json')).is_file())
    return False

def historical_paths(paths):
    """Disjoint ownership against the still-running W61 and already-receipted batches."""
    seen=set()
    for db in [OLD/'source.sqlite',BASE/'.mcp-rl-w61-settled-20261130/source.sqlite',*CTL.glob('batch-*/source.sqlite')]:
        if not db.is_file():continue
        with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as c:
            if not c.execute("select 1 from sqlite_master where type='table' and name='files'").fetchone():continue
            for i in range(0,len(paths),500):
                batch=paths[i:i+500]; query="select path from files where status not like 'retained_%' and path in ("+','.join('?' for _ in batch)+')'
                seen.update(x for (x,) in c.execute(query,batch))
    return seen

def project_pins():
    a=read(BASE/'.mcp-rl-h-archive-20261123/dependency-pins.json')
    b=read(BASE/'MCP-RL-w59/work/w59/archive-process-20261128/protected-replay-paths.json')
    p=read(OLD/'protected-replay-paths.json')
    return {str(Path(x).resolve()) for x in [*a,*b['required_queries'],*b['registered_source_plans']]},set(p['directories'])

def retirement_evidence(directory):
    from raw_policy import _owner_notice, owner_members
    began = time.monotonic()
    rec=read(directory/'candidate-provenance.json');pinned,dirs=project_pins()
    live=links_open()
    validation_began = time.monotonic()
    retained=set()
    for row in rec:
        p=Path(row['path'])
        if not p.is_file():continue
        st=p.lstat()
        if (str(p) in pinned or any(str(v) in dirs for v in p.parents) or (st.st_dev,st.st_ino) in live or not valid(row)):
            retained.add(str(p))
    save(directory/'retirement-evidence-timing.json', dict(
        at=now(), files=len(rec), retained=len(retained),
        local_inventory_and_pins_s=validation_began-began,
        all_per_file_eligibility_and_release_s=time.monotonic()-validation_began,
        owner_notice_parse=_owner_notice.cache_info()._asdict(),
        remote_inventory=owner_members._github_inventory.cache_info()._asdict(),
        individual_remote_assets=owner_members._github_asset.cache_info()._asdict()))
    return retained,dirs

def select(historical):
    rows=(old_candidates() if historical else [])+closed_videos()+list_candidates()
    for older in CTL.glob('batch-*'):
        ack=older/'H-client-final.json'
        if not ack.is_file():continue
        with sqlite3.connect((older/'source.sqlite').as_uri()+'?mode=ro',uri=True) as db:
            waiting=db.execute("select path,h,n from files where status like 'retained_%'").fetchall()
        reasons={x['path']:x for x in read(older/'candidate-provenance.json')} if waiting else {}
        for path,dig,n in waiting:
            prior=reasons[path]
            # Only the precisely identified D nominal comparison was held by this rule.
            if (Path(path).name!='trajectory.npz' or 'w62-c0-d80f11c159' not in path or not Path(path).is_file()
                    or nominal_pin(path,DATA/'comparisons')):continue
            rows.append(dict(path=path,kind='H_verified_prior_consumer_released',sha256=dig,size=n,prior_receipt=str(ack),
                release_receipt=prior['source'],release=prior['release']))
    paths=[r['path'] for r in rows]
    seen=historical_paths(paths);pinned,dirs=project_pins();opens=links_open();out={}
    for row in rows:
        p=Path(row['path'])
        if row['path'] in seen or str(p) in pinned or any(str(d) in dirs for d in p.parents):continue
        st=p.lstat()
        if (st.st_dev,st.st_ino) in opens:continue
        if not valid(row):continue
        if 'sha256' in row and (row['size']!=st.st_size or sha(p)!=row['sha256']):continue
        out[row['path']]=row
    return list(out.values())

def launch(rows):
    index=len(list(CTL.glob('batch-*')))+1
    dest=CTL/f'batch-{index:04d}';dest.mkdir()
    stamp=now()
    data=(OLD/'d57_process.py').read_text()
    old='2026-11-30T20:00:00+08:00'
    if data.count(old)!=2:raise ValueError('Unexpected transfer program cutoff structure')
    # File identity is frozen at inventory time. Compare to the next integer second
    # to include files already created before this selection within the current second.
    from datetime import timedelta
    cutoff=(datetime.fromisoformat(stamp)+timedelta(seconds=1)).isoformat()
    (dest/'d57_process.py').write_text(data.replace(old,cutoff))
    shutil.copyfile(Path(__file__),dest/'closed_policy.py')
    shutil.copyfile(Path(__file__).with_name('raw_policy.py'),dest/'raw_policy.py')
    shutil.copyfile(Path(__file__).with_name('owner_members.py'),dest/'owner_members.py')
    router=Path(__file__).with_name('release_volume_identity.py')
    shutil.copyfile(router if router.is_file() else CONTROL/'scripts/w62/release_volumes.py',dest/'release_volume_identity.py')
    shutil.copyfile(Path(__file__).with_name('disturbance_closure.py'),dest/'disturbance_closure.py')
    (dest/'dependencies.py').write_text("from pathlib import Path\nfrom closed_policy import retirement_evidence as check\ndef retirement_evidence(meta,connection):return check(Path(__file__).resolve().parent)\n")
    names=sorted(row['path'] for row in rows)
    blob=b''.join((json.dumps(p)+'\n').encode() for p in names);(dest/'eligible.jsonl').write_bytes(blob)
    save(dest/'approved-lists.json',[dict(name='eligible.jsonl',sha256=hashlib.sha256(blob).hexdigest())])
    roots={str(BASE/Path(p).relative_to(BASE).parts[0]) for p in names}
    save(dest/'approved-roots.json',sorted(roots))
    save(dest/'candidate-provenance.json',rows)
    protected=['All training, models, raw support and native data with open case, calibration, response, failure or interaction dependencies. Closed native sources require exact ZIP membership, completed consumers, live recheck and full H readback.',
               'W59 frozen queries; W61 failed matrix, inverse and F prefix inputs; active W62 train/dev/factorial dependencies',
               'Other projects, existing H batches, simulator and code worktrees']
    save(dest/'protected-replay-paths.json',dict(policy=protected,preexisting_manifest_overlap=0))
    sizes=Counter();counts=Counter()
    for row in rows:
        counts[row['kind']]+=1;sizes[row['kind']]+=Path(row['path']).stat().st_size
    save(dest/'selection.json',dict(at=stamp,files=len(rows),logical_bytes=sum(sizes.values()),by_class=dict(counts),
         class_bytes=dict(sizes),protected=protected,detail='candidate-provenance.json'))
    save(dest/'aliases.json',{})
    save(dest/'videos-plan.json',[dict(path=r['path'],name=r['video_name'],release_sha256=r['sha256']) for r in rows if 'video_name' in r])
    save(dest/'transfer-start.json',dict(at=stamp,scope='User-authorized closed MCP-RL process products alongside W62'))
    subprocess.run([sys.executable,'d57_process.py','prepare'],cwd=dest,check=True)
    with (dest/'archive.log').open('a') as log:
        proc=subprocess.Popen([sys.executable,'-u','d57_process.py','watch'],cwd=dest,stdout=log,stderr=subprocess.STDOUT)
    print(stamp,dest.name,len(rows),dict(sizes),proc.pid,flush=True)
    return dest

def supervise():
    CTL.mkdir(exist_ok=True)
    with (CTL/'discovery.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        historical=not (CTL/'historical-scan.json').is_file()
        while True:
            batches=sorted(CTL.glob('batch-*'))
            pending=[p for p in batches if not (p/'H-client-final.json').is_file()]
            if pending:
                current=pending[0];state='H-transfer-or-readback'
                if (current/'archive-error.json').is_file():raise RuntimeError(read(current/'archive-error.json'))
            else:
                rows=select(historical)
                if rows:
                    current=launch(rows);state='H-transfer-or-readback'
                else:
                    current=None;state='waiting-for-verified-closed-products'
                if historical:save(CTL/'historical-scan.json',dict(at=now(),scope='W43 expanded package and closed W61 E process logs; W41 G5 contains unavailable native science inputs and stays live.',selected=len(rows)))
                historical=False
            complete=[]
            for p in batches:
                if (p/'H-client-final.json').is_file():
                    d=read(p/'D57-final.json'); h=read(p/'H-client-final.json')
                    complete.append(dict(batch=p.name,files=d['files'],counts=d['counts'],manifest_sha256=d['manifest_sha256'],H_final_sha256=h['H_final_sha256']))
            report=dict(at=now(),pid=os.getpid(),state=state,current=current.name if current else None,completed=complete,
                 deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
            save(CTL/'state.json',report)
            if complete:
                target=DATA/'storage'/'H-closed-batches.json'
                if not target.is_file() or read(target)['completed']!=complete:
                    save(target,dict(asof=now(),completed=complete,receiver_catalog='H:/MPC+RL/00_catalog/migration-20261130-w62-closed'))
                    # The single control receipt writer commits this atomically completed document.
            time.sleep(30)


if __name__=='__main__':supervise()
