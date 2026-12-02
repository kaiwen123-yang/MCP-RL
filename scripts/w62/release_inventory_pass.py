"""Overlap independent metadata reads inside one existing W62 inventory-lock acquisition."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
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


def timed(args, command):
    res=subprocess.run(command,capture_output=True)
    return args, res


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
        ids=[str(v['id']) for v in json.loads(inventory.read_bytes())['volumes']]
        generation=time.time_ns()
        state=dict(ids=ids,generation=generation,meta={},assets={})
        save(marker,state)
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending=[pool.submit(timed,r,[pages.GH,*args[:3],API+r,*args[4:]]) for r in ids]
            primary=None
            for future in pending:
                r,res=future.result()
                if r==raw_id:
                    primary=res
                elif res.returncode==0:
                    state['meta'][r]=res.stdout.decode()
        if primary is None or primary.returncode:
            if primary is not None:return forward(primary)
            os.execv(pages.GH,[pages.GH,*args])
        save(marker,state)
        return forward(primary)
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
        return r,subprocess.run(cmd,capture_output=True,env={**os.environ,'W62_GH_PAGE_CONCURRENCY':'3'})
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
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

