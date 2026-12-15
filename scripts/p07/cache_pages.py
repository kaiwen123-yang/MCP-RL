"""P07 operator sidecar. Advise clean, uploaded trace pages away. Never unlink data."""
from pathlib import Path
import datetime, fcntl, hashlib, json, os, re, stat, sys, time

B = Path('/root/autodl-tmp')
POOL = B/'MCP-RL-w61-joint/work/w61/pool/jobs'
PUB = B/'P04-release-20261212-d57'
OPS = B/'P07-cache-20261215-d57'
REG = {
    'S7-rigid': ('ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52','4b90a526eeeb08ef4710911b576498dc8f5897b1d98e1f9db50eacca94adde96'),
    'S7-night': ('7ee742344082023f290fb9b3426e87810dff66ee','fe2081c1c33adb84a3d7717e8abb5a8b5ccc4456d7149d228c006e1a03062e81'),
    'P7X-queue': ('2cf62c9ff9ccbd0d32032b316086733fbd8ded05','0473b294e04b842f413342cf894fcd376cf3608afe2ed3f2fbb827410720eba5')
}

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def available():
    cg = Path('/sys/fs/cgroup')
    m = dict(a.split() for a in (cg/'memory.stat').read_text().splitlines())
    return round((int((cg/'memory.max').read_text()) - int((cg/'memory.current').read_text()) + int(m['inactive_file']))/2**30,3)

def busy_files():
    in_use = set()
    for proc in Path('/proc').glob('[0-9]*'):
        for fd in (proc/'fd').glob('*'):
            try:
                f = os.readlink(fd)
                if '/P04-dev-' in f and f.endswith('.npz'):
                    in_use.add(f)
            except OSError:
                continue
        try:
            with (proc/'maps').open(errors='replace') as maps:
                for line in maps:
                    if '/P04-dev-' in line and line.rstrip().endswith('.npz'):
                        in_use.add(line.split(None,5)[-1].strip())
        except OSError:
            continue
    return in_use

def eligible(root, rev, tag, entry, phys):
    """Quiescent, successful ticket and complete per-shard delivery proofs."""
    d = root/'work/p04'/tag
    ticket = POOL/(tag+'.json')
    ended = read(ticket)
    require(ended['job']==tag and ended['runtime']==str(root) and ended['state']=='ended' and ended['exit_code']==0, 'ticket')
    require(d.resolve()==d and (d.parent/(tag+'.issued')).read_text().strip()==rev, 'source')
    proof = read(PUB/'complete'/ticket.name)
    require(proof['job']==tag and proof['source']==rev and proof['ticket_sha256']==digest(ticket) and proof['assets'], 'receipt')
    assets = sorted(proof['assets'],key=lambda a:a['name'])
    for idx,a in enumerate(assets):
        name = tag+f'-{idx:04d}.tar'
        require(a['name']==name and a['source']==rev and a['state']=='uploaded' and a['size']>0 and a['id']>0 and
                re.fullmatch('[0-9a-f]{64}',a['sha256']) and read(PUB/'proofs'/(name+'.json'))==a, 'shard')
    result = d/('result.json' if phys else 'receipt.json')
    require(entry['receipt']==digest(result), 'result digest')
    r = read(result)
    require(r['id']==tag and r['source']==rev, 'identity')
    if not phys:
        require(r['ok'] and r['original']==tag and r['stops']['n']==320, 'panel')
        return [d/n for n in ('recordings/native500.npz','recordings/commands.npz') if n in r['files']]
    require(not r['blocked'] and r['status'] in ('complete','no_decision','no_source'), 'unresolved parent')
    files = []
    for label in r['rows']:
        require(re.fullmatch(r'(?:short_brake|hidden_hold)-[a-z0-9_]+',label), 'branch name')
        u = d/label
        if not (u/'result.json').is_file():
            continue
        files.extend(u.glob('material-*.npz'))
        files.extend(u.glob('actuation-*.npz'))
        files.extend((u/'w55-f').glob('control-*.npz'))
        files.extend((u/'w55-f').glob('drift-*.npz'))
    return files

def release(paths, busy, dry):
    n = size = skipped = 0
    for f in paths:
        if str(f) in busy:
            skipped += 1
            continue
        info = f.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size<262144 or f.resolve()!=f:
            continue
        if not dry:
            fd = os.open(f,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                cur = os.fstat(fd)
                require(os.path.samestat(info,cur) and cur.st_nlink==1 and (cur.st_size,cur.st_mtime_ns)==(info.st_size,info.st_mtime_ns),'changed')
                os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        n += 1
        size += info.st_size
    return n, size, skipped

def sweep(done, dry):
    queued, errors, finished = [], {}, True
    for group,(rev,plan) in REG.items():
        root = B/('MCP-RL-p04-'+rev[:12])
        folder = root/'work/p04'/group
        doc = read(folder/'status.json')
        require(doc['source']==rev and doc['plan']==plan==digest(folder/'plan.json'),group)
        finished = finished and bool(doc.get('finished'))
        phys = group=='P7X-queue'
        for k,entry in doc['rows'].items():
            if entry.get('stage' if phys else 'state')!='done':
                continue
            if not phys and not k.startswith('panel-'):
                continue
            tag = k if phys else 'P04-dev-S7-'+k
            require(re.fullmatch(r'P04-dev-(P7X-x-7[0-9]{2}|S7-panel-[a-z]+-791[1-6]-(now|straight|lag30))',tag), 'tag')
            if tag in done:
                continue
            if not (PUB/'complete'/(tag+'.json')).is_file():
                finished = False
                continue
            queued.append((root,rev,tag,entry,phys))
    busy = busy_files() if queued else set()
    before = available()
    files = volume = busy_count = 0
    for args in queued:
        tag = args[2]
        try:
            fs = eligible(*args)
            n, size, skipped = release(fs,busy,dry)
            files += n
            volume += size
            busy_count += skipped
            if not skipped:
                done.add(tag)
        except Exception as e:
            errors[tag] = repr(e)
    return dict(at=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),dry=dry,finished=finished and not errors and not busy_count,
                eligible=len(queued),processed=len(done),files=files,bytes=volume,open_skipped=busy_count,
                before_gib=before,after_gib=available(),errors=errors)

def main():
    require(os.environ.get('CODEX_HOOK')=='0','hook')
    if sys.argv[1:]==['--check']:
        print(json.dumps(sweep(set(),True)))
        return
    require(sys.argv[1:]==['--watch'] and Path(__file__).resolve()==OPS/'pages.py','mode')
    with (OPS/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fp = OPS/'state.json'
        prior = read(fp) if fp.exists() else {}
        done = set(prior.get('jobs',[]))
        while True:
            if (OPS/'HOLD').exists():
                break
            row = sweep(done,False)
            if row['eligible'] or row['finished'] or not fp.exists():
                print(json.dumps(row),flush=True)
            tmp = OPS/'state.tmp'
            tmp.write_text(json.dumps(dict(row,jobs=sorted(done),pid=os.getpid())))
            tmp.replace(fp)
            if row['finished'] or row['errors']:
                break
            time.sleep(60)

if __name__=='__main__':
    main()
