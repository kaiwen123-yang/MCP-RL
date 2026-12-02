"""Use the formal H receiver's pack writer, SHA readback and content catalog for sealed E groups."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import importlib.util
import json
import msvcrt
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from transfer_owner import physical_archive_writer
MASTER=Path('H:/MPC+RL/00_catalog/migration-20261130-w62-closed')
ROOT=MASTER.parents[1]
REMOTE='/root/autodl-tmp/.mcp-rl-w62-closed-20261130'
SSH=[sys.executable,str(MASTER/'tools/h_direct_ssh.py')]
DIRECT=f'exec ionice -c 2 -n 7 nice -n 8 /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python {REMOTE}/h_sealed_readback.py '
PREFIX='migration-20261130-w62-sealed-'
BASE=ROOT/'00_catalog/migration-20261130-w62-closed-0236/tools'
sys.path.insert(0,str(BASE))
spec=importlib.util.spec_from_file_location('h_formal',BASE/'receive_process.py')
formal=importlib.util.module_from_spec(spec);spec.loader.exec_module(formal)

def pending_formal():
    return any(not (p/'final.json').is_file() for p in MASTER.parent.glob('migration-20261130-w62-closed-[0-9]*'))

def receive(plan):
    key=plan['key']; tag=PREFIX+key;cat=MASTER.parent/tag
    formal.TAG=tag;formal.CAT=cat;formal.PAY=ROOT/'40_support_evidence'/tag.removeprefix('migration-')
    formal.INC=ROOT/'90_incoming'/tag;formal.OPS=ROOT/'99_transfer_logs'/tag;formal.TOOL=DIRECT+key+' '
    for path in (cat,formal.PAY,formal.INC):path.mkdir(exist_ok=True,parents=True)
    formal.media()
    if (cat/'final.json').is_file():return
    formal.save(cat/'sealed-source.json',plan)
    with formal.db() as c:
        c.executescript("""CREATE TABLE IF NOT EXISTS files(id INTEGER PRIMARY KEY,path TEXT,n INTEGER,h TEXT);
            CREATE INDEX IF NOT EXISTS files_h ON files(h);
            CREATE TABLE IF NOT EXISTS objects(h TEXT PRIMARY KEY,n INTEGER,archive TEXT,member TEXT,reused INTEGER);
            CREATE TABLE IF NOT EXISTS packs(name TEXT PRIMARY KEY,n INTEGER,files INTEGER,verified TEXT);
            CREATE VIEW IF NOT EXISTS archive_lookup AS SELECT f.id AS id,f.path AS server_path,f.n AS bytes,
            f.h AS sha256,o.archive AS archive_relative_to_H_MPC_RL,o.member AS zip_member,'file' AS kind,
            NULL AS link,'sealed_copy' AS server_status,(o.h IS NOT NULL) AS archive_verified
            FROM files f LEFT JOIN objects o ON f.h=o.h;""")
        c.executemany('insert or ignore into files values(?,?,?,?)',plan['files'])
    transfer=cat/'transfer-plan.json'
    if not transfer.exists():
        reused=formal.old_matches()
        seen={h for group in reused.values() for h,n,m in group}
        todo=[]
        for fid,path,n,h in plan['files']:
            if h not in seen:todo.append([fid,h,n]);seen.add(h)
        workers=json.loads((MASTER/'transfer-width.json').read_text())['workers']
        bins=[[] for _ in range(min(workers,len(todo)))];sizes=[0]*len(bins)
        for entry in sorted(todo,key=lambda row:-row[2]):
            pos=min(range(len(bins)),key=sizes.__getitem__)
            bins[pos].append(entry);sizes[pos]+=entry[2]
        formal.save(transfer,dict(old=reused,new=bins,source_sha256=key))
    stored=json.loads(transfer.read_text())
    with formal.db() as c:done={h for h, in c.execute('select h from objects')}
    width=json.loads((MASTER/'transfer-width.json').read_text())['workers']
    nbytes=sum(row[2] for g in stored['new'] for row in g)
    print(formal.now(),'sealed-start',key,'packs',len(stored['new']),'bytes',nbytes,flush=True)
    formal.status('sealed-transferring',new_transfer_bytes=nbytes)
    with ThreadPoolExecutor(width) as net,ThreadPoolExecutor(1) as disk:
        futures=[disk.submit(formal.reuse,(a,rows)) for a,rows in stored['old'].items() if any(h not in done for h,n,m in rows)]
        for i,g in enumerate(stored['new']):
            if any(h not in done for fid,h,n in g):
                futures.append(net.submit(formal.register_pack,f'process-{i+1:05d}.zip',g))
        for future in as_completed(futures):
            future.result();formal.status('sealed-transferring',new_transfer_bytes=nbytes)
    with formal.db() as c:
        total,size,covered=c.execute('select count(*),coalesce(sum(f.n),0),count(o.h) from files f left join objects o on o.h=f.h and o.n=f.n').fetchone()
        if total!=covered:raise RuntimeError('Unverified sealed members')
        c.commit()
    formal.save(cat/'final.json',dict(at=formal.now(),status='sealed_group_H_readback_completed',files=total,logical_bytes=size,
        new_transfer_bytes=nbytes,source_signature=plan['source_signature'],release_asset_id=plan['asset_id'],
        source_retirement=False))
    print(formal.now(),'sealed-completed',key,total,nbytes,flush=True)

def main():
    with (MASTER/'sealed-reader.lock').open('a+b') as guard:
        guard.seek(0);msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        while True:
            if pending_formal():
                time.sleep(5);continue
            known=[p.name[len(PREFIX):] for p in MASTER.parent.glob(PREFIX+'*') if (p/'final.json').is_file()]
            unfinished = next((p/'sealed-source.json' for p in MASTER.parent.glob(PREFIX+'*') if (p/'sealed-source.json').is_file() and not (p/'final.json').exists()), None)
            plan = json.loads(unfinished.read_text()) if unfinished else json.loads(subprocess.check_output(SSH+[DIRECT+'prepare'],input=json.dumps(known).encode()))
            if not plan:
                time.sleep(30);continue
            with physical_archive_writer():
                if not pending_formal():
                    try:
                        receive(plan)
                    except OSError as error:
                        if 'Interrupted SSH stream' not in str(error):raise
                        print(formal.now(),'resume interrupted unverified pack',error,flush=True)
            time.sleep(1)

if __name__=='__main__':main()

