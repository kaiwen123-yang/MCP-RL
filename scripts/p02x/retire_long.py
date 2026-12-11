"""Separate W63 contract. Only completed old D2 long-run numbered telemetry.
Stream checksums in memory in publication order. Never store a second TAR.
"""
import os, hashlib, json, re, sys, tarfile, contextlib, shutil, subprocess
from pathlib import Path
from .storage import (BASE,POOL,WORK,safe_stat,unoccupied,locked,file_sha,read,save,
    append,now,sha,check,KEYS,GH,REPO,encode)
from w63 import delivery as original
W=BASE/'MCP-RL-w63/work/w63'
OUT=WORK/'storage/long'
SRC='2c553dbc97ff9cb7edcd2debcd7199d41dbb1b7d'
PAT=re.compile(r'd2-(base|both|queue|transient)-(delay-only|bias-only|friction|load|nominal)-[ab]-e(300|600)')
CHUNK=re.compile(r'(?:(?:physical|material)-\d+|w55-f/(?:control|drift|w62-horizons|w63-port)-\d+)\.npz')
def header(name,size):
    h=tarfile.TarInfo(name);h.size=size
    return h.tobuf(format=tarfile.PAX_FORMAT)
def binding(k):
    check(PAT.fullmatch(k) and W.resolve()==W,'unexpected historical run')
    s=read(W/'state'/(k+'.json')); a=read(W/'published'/k/'complete.json')
    r=read(W/'jobs'/k/'receipt.json'); src=read(W/'jobs'/k/'source.json')
    check(s['state']==a['lease_state']=='closed' and s['source_commit']==a['source_commit']==SRC and
          s['id']==a['job']==r['job']==k and r['passed'] and r['stage_status']=='passed' and
          r['physics_steps']==int(k.split('-e')[-1])*5000,'not a closed long-run result')
    raw=Path(src['raw']).resolve(strict=True)
    check(raw==Path(r['raw']).resolve() and raw.parent.parent.parent==W/'d-original' and
          raw.name==src['attempt'] and raw.parent.name=='raw','external stream')
    check(sha(Path(r['native_result']).read_bytes())==r['native_sha256'],'native digest')
    for prefix in ('w63-','w63-video-'):
        ticket=POOL/'jobs'/(prefix+k+'.json')
        if prefix=='w63-' or ticket.exists():check(read(ticket)['state']=='ended','active consumer')
    return raw,a['assets']

def plan(k):
    raw,assets=binding(k)
    original.WORK=W
    items=original.originals(k)
    selected=[]
    for index,(part,asset) in enumerate(zip(original.volumes(items),assets,strict=True),1):
        check(asset['name']==f'{k}-{SRC[:12]}-p{index:04d}.tar' and asset['source_commit']==SRC,'volume binding')
        members=[]; h=hashlib.sha256();n=0
        def stream(b):
            nonlocal n
            h.update(b);n+=len(b)
        for f,arc,offset,length,total in part:
            check(f.resolve(strict=True)==f and f.is_relative_to(W),'foreign stream')
            name=arc if total<=original.LIMIT else arc+'.offset-'+str(offset)
            stream(header(name,length))
            candidate=f.is_relative_to(raw) and CHUNK.fullmatch(str(f.relative_to(raw))) and offset==0 and length==total
            digest=hashlib.sha256()
            with f.open('rb') as fd:
                if candidate:identity=safe_stat(os.fstat(fd.fileno()))
                fd.seek(offset); left=length
                while left:
                    b=fd.read(min(left,2**20))
                    check(b,'short original');stream(b);left-=len(b)
                    if candidate:digest.update(b)
                if candidate:
                    check(identity==safe_stat(f.lstat()),'source changed')
                    selected.append(dict(path=str(f.relative_to(W)),member=name,bytes=length,sha256=digest.hexdigest(),
                        identity=identity,volume=index-1))
            stream(bytes(-length%512))
            members.append(dict(member=name,source=arc,offset=offset,bytes=length,original_bytes=total))
        payload=json.dumps(dict(job=k,source_commit=SRC,members=members),ensure_ascii=False).encode()
        stream(header('W63-members.json',len(payload)));stream(payload);stream(bytes(-len(payload)%512+1024))
        stream(bytes(-n%10240))
        check(asset['size']==n and asset['digest']=='sha256:'+h.hexdigest(),f'unmatched published volume {index}')
    check(selected,'no numbered telemetry')
    doc=dict(job=k,source=SRC,assets=assets,members=selected,checked_files=len(items),
             consumers='old D2 terminal streams only; no P01, P02, rv3, MPPI, E/F, checkpoint or parent data')
    save(OUT/(k+'.plan.json'),doc)
    return len(selected)

def inventory():
    out={}
    for f in sorted((W/'published').glob('d2-*/complete.json')):
        k=f.parent.name
        if not PAT.fullmatch(k):continue
        d=OUT/(k+'.plan.json')
        try:
            out[k]=len(read(d)['members']) if d.exists() else plan(k)
        except (ValueError, FileNotFoundError,KeyError) as exc:
            out[k]=str(exc)
        save(OUT/'dry-run.json',out)
        print(k,out[k],flush=True)
    return out

def verify(assets,cache):
    for x in assets:
        tag=x['tag']
        if tag not in cache:
            result=subprocess.check_output([GH,'api',f'repos/{REPO}/releases/tags/{tag}'])
            live=json.loads(result)
            check(live['tag_name']==tag and not live['draft'],'release mismatch')
            cache[tag]={a['id']:a for a in live['assets']}
        a=cache[tag][x['id']]
        check(a['state']=='uploaded' and all(a[f]==x[f] for f in KEYS),'remote change')

def apply(k,remote):
    path=OUT/(k+'.plan.json')
    doc=read(path)
    check(doc['job']==k and doc['source']==SRC,'plan identity')
    raw,assets=binding(k);check(assets==doc['assets'],'local release drift')
    verify(assets,remote)
    plan_digest=sha(path.read_bytes());audit=OUT/(k+'.jsonl')
    completed=set()
    if audit.exists():
        pending=set()
        for line in audit.open():
            x=json.loads(line);check(x['plan_sha256']==plan_digest,'plan changed')
            if x['event']=='intent':pending.add(x['path'])
            else:completed.add(x['path']);pending.remove(x['path'])
        check(not pending,'unresolved unlink')
    rows=[r for r in doc['members'] if r['path'] not in completed]
    with locked([POOL/'jobs'/('w63-'+k+'.lock'),POOL/'jobs'/('w63-video-'+k+'.lock')]):
        for j in range(0,len(rows),48):
            with contextlib.ExitStack() as stack:
                batch=rows[j:j+48]; files=[]
                for x in batch:
                    f=W/x['path']
                    check(f.resolve(strict=True)==f and f.is_relative_to(raw)
                          and CHUNK.fullmatch(str(f.relative_to(raw))) and x['member']=='run/'+str(f.relative_to(W)),'scope')
                    fd=stack.enter_context(f.open('rb'));st=os.fstat(fd.fileno())
                    check(safe_stat(st)==x['identity'] and file_sha(fd)==x['sha256'],'identity changed')
                    files.append((f,x,st.st_blocks*512))
                unoccupied([f for f,x,b in files])
                for f,x,b in files:
                    record=dict(at=now(),path=x['path'],bytes=x['bytes'],sha256=x['sha256'],member=x['member'],
                        plan_sha256=plan_digest,remote={m:assets[x['volume']][m] for m in KEYS})
                    append(audit,dict(record,event='intent'))
                    check(f.resolve()==f and safe_stat(f.lstat())==x['identity'],'file drift')
                    f.unlink()
                    parent=os.open(f.parent,os.O_RDONLY|os.O_DIRECTORY)
                    try:os.fsync(parent)
                    finally:os.close(parent)
                    append(audit,dict(record,event='unlinked',removed_allocated_bytes=b))
    return len(rows)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with locked([OUT/'lock']):
        if sys.argv[1]=='plan':inventory()
        elif sys.argv[1]=='apply':
            remote={}
            mark=OUT/'apply.json'
            batch=read(mark) if mark.exists() else dict(start=now(),free_before=shutil.disk_usage(W).free,closed={},held={})
            save(mark,batch)
            for f in sorted(OUT.glob('*.plan.json')):
                name=f.name.removesuffix('.plan.json')
                if name in batch['closed']:continue
                try:
                    count=apply(name,remote)
                    rows=[json.loads(x) for x in (OUT/(name+'.jsonl')).open() if 'unlinked' in x]
                    rows=[x for x in rows if x['event']=='unlinked']
                    batch['closed'][name]=dict(unlinked=len(rows),logical_bytes=sum(x['bytes'] for x in rows),
                        removed_allocated_bytes=sum(x['removed_allocated_bytes'] for x in rows),at=now(),plan=sha(f.read_bytes()))
                    batch['held'].pop(name,None)
                    print(name,count,flush=True)
                except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
                    batch['held'][name]=dict(reason=str(exc)[:220],at=now())
                    print('protected',name,type(exc).__name__,flush=True)
                batch.update(free_after=shutil.disk_usage(W).free,at=now())
                save(mark,batch)
        else:raise SystemExit('plan | apply')
