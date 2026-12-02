"""Overlap independent metadata reads inside one existing W62 inventory-lock acquisition."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import release_asset_pages as pages

API = 'repos/kaiwen123-yang/MCP-RL/releases/'
ROOT = pages.WORK.parent
META = '{id,tag_name,html_url,target_commitish}'


def holds_capacity(pid):
    file = ROOT/'capacity'/(hashlib.sha256(b'shared').hexdigest()+'.lock')
    if not file.exists():
        return False
    suffix = ':'+str(file.stat().st_ino)
    for line in Path('/proc/locks').read_text().splitlines():
        fields = line.split()
        if len(fields)>5 and fields[1]=='FLOCK' and fields[3]=='WRITE' and fields[4]==str(pid) and fields[5].endswith(suffix):
            return True
    return False


def save(path, obj):
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,separators=(',',':')))
    tmp.replace(path)


def forward(result):
    sys.stdout.buffer.write(result.stdout)
    sys.stderr.buffer.write(result.stderr)
    return result.returncode


def main(args):
    pid=os.getppid()
    raw_id=args[3].removeprefix(API).split('/')[0]
    if not raw_id.isdigit() or not holds_capacity(pid):
        if len(args)==7:
            return pages.main(args)
        os.execv(pages.GH,[pages.GH,*args])
    loc=pages.WORK/'in-progress'/str(pid)
    loc.mkdir(parents=True,exist_ok=True)
    marker=loc/'pass.json'
    inventory=ROOT/'inventory.json'
    if not inventory.is_file():
        os.execv(pages.GH,[pages.GH,*args])
    if raw_id=='463527757' and len(args)==6 and args[-1]==META:
        # The shared inventory always begins with the primary numeric metadata GET.
        # This is a new traversal even for the same persistent publisher/process ID.
        catalog=json.loads(inventory.read_bytes())
        volumes=catalog['volumes']
        ids=[str(v['id']) for v in volumes]
        claims=[]
        for claim in (ROOT/'claims').glob('*.json'):
            try:
                claims.append(json.loads(claim.read_bytes())['release_id'])
            except FileNotFoundError:
                continue
        # Already-full historical volumes cannot receive new allocations. Re-read
        # them if they have unfinished work or the next volume may be required.
        unfinished={r['release_id'] for r in catalog['assets'].values()
                    if r['state']=='starter' and '-incomplete-upload-' not in r['name']}
        sealed={}
        if volumes[-1]['observed_count']+len(claims)<1000:
            sealed={str(v['id']):v for v in volumes[:-1] if v['observed_count']==1000
                    and v['id'] not in claims and v['id'] not in unfinished}
        generation=time.time_ns()
        state=dict(ids=ids,generation=generation,meta={},assets={},sealed=list(sealed))
        save(marker,state)
        from official_release_metadata import get
        primary = None
        for release_id in ids:
            try:
                if release_id in sealed:
                    known=sealed[release_id]
                    response=dict(id=known['id'],tag_name=known['tag'],html_url=known['url'],target_commitish=known['target'])
                else:
                    response=get(API+release_id).json()
            except RuntimeError:
                if release_id==raw_id:
                    raise
                break
            value=json.dumps({key:response.get(key) for key in ('id','tag_name','html_url','target_commitish')})+'\n'
            if release_id==raw_id:
                primary=value
            else:
                state['meta'][release_id]=value
        if primary is None:
            os.execv(pages.GH,[pages.GH,*args])
        save(marker,state)
        sys.stdout.write(primary)
        return 0
    state=json.loads(marker.read_bytes()) if marker.exists() else {}
    if not state or (time.time_ns()-state['generation'])/1e9>120:
        if len(args)==7:return pages.main(args)
        os.execv(pages.GH,[pages.GH,*args])
    if len(args)==6 and args[-1]==META and raw_id in state['meta']:
        reply=state['meta'].pop(raw_id)
        save(marker,state)
        sys.stdout.write(reply)
        return 0
    if len(args)!=7 or args[-1]!=pages.PROJECTION:
        os.execv(pages.GH,[pages.GH,*args])
    if raw_id in state.get('sealed',[]):
        # This traversal holds the same capacity lock as all catalog mutations.
        inv=json.loads(inventory.read_bytes())
        for row in inv['assets'].values():
            if str(row['release_id'])==raw_id:
                print(json.dumps(row,separators=(',',':')))
        return 0
    if raw_id in state['assets']:
        data=(loc/state['assets'].pop(raw_id)).read_bytes()
        save(marker,state)
        sys.stdout.buffer.write(data)
        return 0
    if raw_id!=state['ids'][0] or len(state['ids'])<2:
        return pages.main(args)
    # A fetch of the full first sealed volume identifies an authoritative full scan.
    # Fetch all registered volumes in the same locked traversal; no rows survive
    # for reuse by another traversal without new server requests.
    def collect(r):
        cmd=[sys.executable,str(Path(pages.__file__).resolve()),*args[:3],API+r+'/assets?per_page=100',*args[4:]]
        return r,subprocess.run(cmd,capture_output=True,env=os.environ)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=min(4,len(state['ids']))) as pool:
        for r,res in pool.map(collect,state['ids']):
            if r==raw_id:
                primary=res
            elif res.returncode==0:
                file=loc/(r+'.jsonl')
                file.write_bytes(res.stdout)
                state['assets'][r]=file.name
    if primary.returncode==0:
        save(marker,state)
    with (pages.WORK/'volume-observations.jsonl').open('a') as log:
        log.write(json.dumps(dict(at=time.time(),pid=pid,known_volumes=len(state['ids']),
                                  prefetched=len(state['assets']),wall_s=time.monotonic()-start))+'\n')
    return forward(primary)


if __name__=='__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except RuntimeError as error:
        print(error,file=sys.stderr)
        sys.exit(1)

