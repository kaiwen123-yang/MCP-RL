"""Verify release tar streams without making an archive. Retire only designated
per-branch scratch telemetry. No weights, source, compact signals or inputs."""
from pathlib import Path
import os,re,hashlib,io,json,tarfile,stat,sys,time,fcntl
from p04.delivery import closed
from p07.cache_pages import busy_files,available
from p08.queue import read,put,sha,check,now,BASE,PUB,J
D=BASE/'P08-clean-20261215'
OLD='2cf62c9ff9ccbd0d32032b316086733fbd8ded05'
PERF='b0d509a99f07b98ccd5b8a9730858100f26c2a8c'
class HashOnly:
    def __init__(self):self.pos=0;self.digest=hashlib.sha256()
    def tell(self):return self.pos
    def write(self,b):
        self.digest.update(b);self.pos+=len(b)
        return len(b)
    def flush(self):pass
def verify_group(files,asset):
    sink=HashOnly();rows=[]
    with tarfile.open(fileobj=sink,mode='w') as tar:
        for f in files:
            name=f.relative_to(BASE).as_posix()
            info=tarfile.TarInfo(name);info.size=f.stat().st_size;info.mode=0o600
            with f.open('rb') as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
                stream.seek(0);tar.addfile(info,stream)
                if f.suffix=='.npz' and info.size>=262144:
                    os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            rows.append(dict(path=name,bytes=info.size,sha256=digest))
        b=json.dumps(rows,sort_keys=True).encode()
        info=tarfile.TarInfo('members.json');info.size=len(b);tar.addfile(info,io.BytesIO(b))
    check(asset['size']==sink.pos and asset['sha256']==sink.digest.hexdigest() and
        asset['members']==len(files),'different release material')
def check_job(k,online):
    legacy=k.startswith('P04-dev-P7X-x-')
    if legacy:
        check(re.fullmatch(r'P04-dev-P7X-x-7[0-9]{2}',k) and 700<=int(k[-3:])<764
            and int(k[-3:]) not in (713,715,745),'reserved case')
    else:check(re.fullmatch(r'P04-dev-P8-b(3|6|9|12)-8[0-3][0-9]',k) and int(k[-3:])<836,'bench only')
    ticket=J/(k+'.json')
    rev,files=closed(ticket)
    check(rev==(OLD if legacy else PERF),'unexpected revision')
    w=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    d=w/k
    record=read(d/'result.json')
    check(record['source']==rev and record['id']==k and record['status']=='complete'
        and not record['blocked'] and record['physical']==(24 if legacy else 8)
        and all(v['success'] for v in record['rows'].values()),'not a clean complete case')
    if legacy:
        reg=w/'P7X-queue'
        state=read(reg/'status.json')
        check(state['finished'] and state['rows'][k]['receipt']==sha(d/'result.json'),'closed parent')
    else:
        reg=w/'P08-bench'
        state=read(reg/'status.json')
        for width in (3,6,9,12):
            t=state['tasks'][f'P04-dev-P8-b{width}-'+k[-3:]]
            check(t.get('assets') and t['stage']=='done' and t['signature']==record['signature'],'not fully consumed')
    receipt=read(PUB/'complete'/ticket.name)
    check(receipt['ticket_sha256']==sha(ticket) and receipt['job']==k and receipt['source']==rev,'receipt')
    groups=[[]];size=0
    for f in files:
        n=f.stat().st_size
        if n+size>1150*1024**2:groups.append([]);size=0
        groups[-1].append(f);size+=n
    check(len(receipt['assets'])==len(groups),'parts')
    selected=[]
    for f in files[2:]:
        rel=f.relative_to(d).as_posix()
        if re.fullmatch(r'(short_brake|hidden_hold)-[a-z0-9_]+/((material|actuation)-[0-9]+|w55-f/(control|drift)-[0-9]+)\.npz',rel):
            z=f.lstat()
            check(f.resolve()==f and stat.S_ISREG(z.st_mode) and z.st_nlink==1,'protected')
            selected.append(dict(rel=rel,inode=z.st_ino,size=z.st_size,mtime=z.st_mtime_ns))
    for i,(group,a) in enumerate(zip(groups,receipt['assets'])):
        check(a['name']==f'{k}-{i:04d}.tar' and a['source']==rev and a['state']=='uploaded'
            and read(PUB/'proofs'/(a['name']+'.json'))==a,'asset metadata')
        if legacy:
            check(online[str(a['id'])]==[a['name'],a['size'],a['sha256'],a['url']],'online mismatch')
        verify_group(group,a)
    return d,selected,receipt['assets']
def handle(k,online,apply):
    receipt=D/(k+'.json')
    if receipt.exists():return read(receipt)
    d,items,assets=check_job(k,online)
    busy=busy_files()
    check(all(str(d/i['rel']) not in busy for i in items),'busy')
    record=dict(job=k,at=now(),count=len(items),bytes=sum(i['size']for i in items),
        ids=[a['id'] for a in assets],proof='complete recomputed release SHA-256',deleted=False)
    if not apply:return record
    put(D/(k+'.manifest.json'),dict(items=items,assets=assets))
    for i in items:
        f=d/i['rel'];z=f.lstat()
        check(f.resolve()==f and f.is_relative_to(d) and z.st_nlink==1 and
            (z.st_ino,z.st_size,z.st_mtime_ns)==(i['inode'],i['size'],i['mtime']),'changed')
        f.unlink()
    record.update(deleted=True,ended=now());put(receipt,record)
    return record
def main(mode):
    check(mode in ('pilot','p7','bench') and os.environ.get('CODEX_HOOK')=='0','mode')
    D.mkdir(exist_ok=True)
    lock=(D/'retire.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    online=read(D/'online.json')
    if mode=='pilot':
        print(handle('P04-dev-P7X-x-700',online,False));return
    tasks=[f'P04-dev-P7X-x-{i}' for i in range(700,764) if i not in (713,715,745)]
    if mode=='bench':
        w=BASE/('MCP-RL-p04-'+PERF[:12])/'work/p04/P08-bench'
        state=read(w/'status.json')
        check(state.get('outcome')=='complete','only after full benchmark')
        tasks=[k for k in state['tasks'] if k.startswith('P04-dev-P8-b')]
    rec=dict(start=now(),before=available(),rows=[],skipped={},bytes=0)
    for k in tasks:
        try:
            r=handle(k,online,True);rec['rows'].append(r);rec['bytes']+=r['bytes']
        except Exception as e:rec['skipped'][k]=repr(e)
        rec.update(at=now(),after=available());put(D/(mode+'.json'),rec)
        print(k,rec.get('bytes'),rec['skipped'].get(k,''),flush=True)
    rec.update(finished=now());put(D/(mode+'.json'),rec)
if __name__=='__main__':main(sys.argv[1])
