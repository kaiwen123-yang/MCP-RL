import hashlib
import json
import os
import zipfile

def receive_pack(engine,name,group,source):
    PAY,INC,ROOT,LOCK=engine.PAY,engine.INC,engine.ROOT,engine.LOCK
    media,sha,db,now=engine.media,engine.sha,engine.db,engine.now
    final=PAY/name;part=INC/(name+'.part');media()
    if not final.exists():
        with source() as ps:
            ps.stdin.write(json.dumps([fid for fid,h,n in group]).encode());ps.stdin.close()
            with part.open('wb') as f:
                with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as out:
                    for fid,h,n in group:
                        left=n;dig=hashlib.sha256()
                        with out.open(h,'w',force_zip64=True) as entry:
                            while left:
                                b=ps.stdout.read(min(left,1024*1024))
                                if not b:raise IOError('Interrupted SSH stream '+name+' '+ps.stderr.read().decode(errors='replace')[-260:])
                                entry.write(b);dig.update(b);left-=len(b)
                        if dig.hexdigest()!=h:raise ValueError('D57 stream hash mismatch '+name)
                f.flush();os.fsync(f.fileno())
            if ps.stdout.read(1) or ps.wait()!=0:raise IOError('Incomplete pack '+name)
    target=final if final.exists() else part
    media()
    with zipfile.ZipFile(target) as z:
        if set(z.namelist())!={h for _,h,_ in group}:raise ValueError('H member list differs')
        for _,h,n in group:
            with z.open(h) as f:
                if z.getinfo(h).file_size!=n or sha(f)!=h:raise ValueError('H readback failed '+h)
    if target==part:os.replace(part,final)
    rel=final.relative_to(ROOT).as_posix()
    with LOCK,db() as c:
        c.executemany('insert or ignore into objects values(?,?,?,?,0)',[(h,n,rel,h) for _,h,n in group])
        c.execute('insert or replace into packs values(?,?,?,?)',(name,final.stat().st_size,len(group),now()))
