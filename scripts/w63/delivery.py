"""Upload closed W63 originals directly from D57. Verify each GitHub-assigned asset digest."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time

from w63.schedule import WORK, ROOT, now, read, save

GH='/usr/local/bin/gh'
REPO='kaiwen123-yang/MCP-RL'
LIMIT=256*1024**2
PUB=WORK/'published'

def gh(*args):
    result=subprocess.run([GH,*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if result.returncode: raise RuntimeError(result.stderr[-1400:])
    return result.stdout

from threading import Lock
volume_lock=Lock()
def release():
    with volume_lock:
        return choose_volume()

def choose_volume():
    tag='w63-simulation-originals-001'
    group=len(list(PUB.glob('*/*.ack.json')))//700+1
    tag=f'w63-simulation-originals-{group:03d}'
    cached=PUB/(tag+'-volume.json')
    if cached.exists():return read(cached)
    for existing in (PUB).glob('*/0001.release.json'):
        prior=read(existing)
        if prior['tag_name']==tag:
            save(cached,prior)
            return prior
    try:
        return json.loads(gh('api',f'repos/{REPO}/releases/tags/{tag}','--jq','{id,tag_name}'))
    except RuntimeError as exc:
        if '404' not in str(exc):raise
    gh('release','create',tag,'-R',REPO,'--target','4ca37440874caca1511a304d1caaf905acf0bb79','--title',f'S1 W63 · raw simulation originals {group:03d}',
       '--notes','W63 original data and per-volume source manifests are uploaded directly from D57. Compact results and scientific denominators are maintained on main.')
    return json.loads(gh('api',f'repos/{REPO}/releases/tags/{tag}','--jq','{id,tag_name}'))

def originals(name):
    directory=WORK/'jobs'/name
    items={p:'job/'+str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file()}
    record=read(directory/'receipt.json') if (directory/'receipt.json').exists() else {}
    # D original-route episodes write the recorder streams outside of the ticket directory.
    if (directory/'source.json').exists():
        source=read(directory/'source.json')
        for k in ('raw','episode_result','series'):
            if not source.get(k):continue
            p=Path(source[k]).resolve()
            if not p.is_relative_to(WORK.resolve()):continue
            if k=='series':
                episode=source.get('attempt')
                if not episode:continue
                candidates=list((p/'episodes').glob(episode+'*'))+list((p/'streams'/episode).rglob('*'))
            else:candidates=list(p.rglob('*')) if p.is_dir() else [p]
            for f in candidates:
                if f.is_file():items.setdefault(f,'run/'+str(f.relative_to(WORK)))
    return sorted(items.items(),key=lambda item:item[1])

def volumes(items):
    group=[];size=0
    for file,path in items:
        length=file.stat().st_size
        for offset in range(0,max(length,1),LIMIT):
            n=min(length-offset,LIMIT)
            if group and size+n>LIMIT:
                yield group;group=[];size=0
            group.append((file,path,offset,n,length));size+=n
    if group:yield group

def tarball(path,part,source_commit,name):
    members=[]
    with tarfile.open(path,'w') as tar:
        for file,arc,offset,n,total in part:
            entry=tarfile.TarInfo(arc if total<=LIMIT else arc+'.offset-'+str(offset))
            entry.size=n
            with file.open('rb') as body:
                body.seek(offset);tar.addfile(entry,body)
            members.append(dict(member=entry.name,source=arc,offset=offset,bytes=n,original_bytes=total))
        data=json.dumps(dict(job=name,source_commit=source_commit,members=members),ensure_ascii=False).encode()
        info=tarfile.TarInfo('W63-members.json');info.size=len(data)
        tar.addfile(info,io.BytesIO(data))

def asset_meta(row):
    keys=('id','name','size','digest','browser_download_url')
    return {k:row[k] for k in keys}

def publish(state):
    name=state['id'];dest=PUB/name;dest.mkdir(parents=True,exist_ok=True)
    saved=[]
    for i,part in enumerate(volumes(originals(name)),1):
        label=f'{name}-{state["source_commit"][:12]}-p{i:04d}.tar'
        ack_path=dest/f'{i:04d}.ack.json'
        if ack_path.exists():saved.append(read(ack_path));continue
        plan=dest/f'{i:04d}.release.json'
        if not plan.exists():save(plan,release())
        rel=read(plan);tag=rel['tag_name']
        with tempfile.TemporaryDirectory(dir=PUB) as tmp:
            path=Path(tmp)/label
            tarball(path,part,state['source_commit'],name)
            with path.open('rb') as f:wanted='sha256:'+hashlib.file_digest(f,'sha256').hexdigest()
            # Metadata confirmation handles interrupted POSTs without clobbering a published asset.
            query=f'repos/{REPO}/releases/tags/{tag}'
            attempted=dest/f'{i:04d}.attempted'
            found=''
            if attempted.is_file():
                found=gh('api',query,'--jq',f'.assets[]|select(.name=="{label}")|{{id,name,size,digest,browser_download_url}}').strip()
            if not found:
                attempted.touch()
                url=f'https://uploads.github.com/repos/{REPO}/releases/{rel["id"]}/assets?name={label}'
                found=gh('api','--method','POST',url,'-H','Content-Type: application/octet-stream','--input',str(path),
                         '--jq','{id,name,size,digest,browser_download_url}').strip()
            if not found:raise RuntimeError('No GitHub metadata for '+label)
            row=asset_meta(json.loads(found))
            if row['size']!=path.stat().st_size or row['digest']!=wanted:raise ValueError('Remote digest/size mismatch '+label)
            row.update(tag=tag,verified=now(),source_commit=state['source_commit'])
            save(ack_path,row);saved.append(row)
            print(now(),'verified',row['name'],row['size'],flush=True)
    save(dest/'complete.json',dict(job=name,source_commit=state['source_commit'],lease_state=state['state'],assets=saved,verified=now()))

def main():
    PUB.mkdir(exist_ok=True)
    lock=(WORK/'delivery.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    while True:
        pending=sorted((p for p in (WORK/'state').glob('*.json') if not (PUB/p.stem/'complete.json').is_file()),
                       key=lambda p:p.stat().st_mtime)
        pending=[(p,read(p)) for p in pending if read(p)['state'] in ('closed','technical_interruption')]
        with ThreadPoolExecutor(max_workers=3) as transfers:
            tasks={transfers.submit(publish,s):p.stem for p,s in pending[:12]}
            for item in as_completed(tasks):
                try:item.result()
                except (OSError,RuntimeError,ValueError) as exc:
                    name=tasks[item]
                    save(PUB/('last-error-'+name+'.json'),dict(at=now(),job=name,error=str(exc)))
                    print(now(),name,str(exc),flush=True)
        time.sleep(12)
if __name__=='__main__':main()
