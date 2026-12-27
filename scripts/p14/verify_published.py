"""Verify received motion jobs even when the rest of a campaign is still running.
The only optional cache contains file identities, never original payloads.
"""
from .common import BASE, POOL, PUB, ROOT, check, read, put, sha, now
from .motion_export import OUT, SOURCES, write
from .certify import closed, github, verify_publication
from .study_audit import unbounded
from p08.retire import HashOnly
import hashlib, io, json, tarfile, argparse, stat


class Tapped:
    def __init__(self,stream):
        self.stream=stream
        self.digest=hashlib.sha256()
    def read(self,n):
        block=self.stream.read(n)
        self.digest.update(block)
        return block


def signature(files):
    rows=[]
    for path in files:
        st=path.lstat()
        check(stat.S_ISREG(st.st_mode)and path.resolve()==path and path.is_relative_to(BASE),'path')
        rows.append([str(path.relative_to(BASE)),st.st_dev,st.st_ino,st.st_size,st.st_ctime_ns,st.st_mtime_ns])
    return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()


def pack(files):
    sink=HashOnly();members=[]
    with tarfile.open(fileobj=sink,mode='w')as output:
        for f in files:
            entry=tarfile.TarInfo(f.relative_to(BASE).as_posix())
            entry.size=f.stat().st_size;entry.mode=0o600
            with f.open('rb')as src:
                tap=Tapped(src)
                output.addfile(entry,tap)
                check(not src.read(1),'file increased')
            members.append(dict(path=entry.name,bytes=entry.size,sha256=tap.digest.hexdigest()))
        doc=json.dumps(members,sort_keys=True).encode()
        entry=tarfile.TarInfo('members.json');entry.size=len(doc)
        output.addfile(entry,io.BytesIO(doc))
    return sink.pos,sink.digest.hexdigest(),len(members)


def expected_assets(rev,wanted):
    tag='p04-dev-'+rev[:12]
    r=github('releases/tags/'+tag)
    check(r['tag_name']==tag and not r['draft']and github('commits/'+tag)['sha']==rev,'release source')
    items={}
    for page in range(1,101):
        section=github('releases/'+str(r['id'])+'/assets?per_page=100&page='+str(page))
        for item in section:
            if item['id']in wanted:items[item['id']]=item
        if len(section)<100 or set(items)==wanted:break
    check(set(items)==wanted,'missing asset')
    return r['id'],items


def status(lane):
    rev=SOURCES[lane];b=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'/('P14'+lane.upper())
    q=read(b/'status.json');h=read(b/'boundary.json')
    check(q['source']==rev==h['source']and q['registry']==h['registry'],'bound task graph')
    unbounded(q);unbounded(h)
    return q


def check_lane(lane,q,cache):
    rev=SOURCES[lane]
    items={k:v for k,v in q['tasks'].items()if v.get('assets')}
    if not items:return []
    expected=[i for r in items.values() for i in r['assets']]
    check(len(expected)==len(set(expected)),'duplicate asset in '+lane)
    rid,online=expected_assets(rev,set(expected))
    out=[]
    for key,r in sorted(items.items()):
        path=POOL/(key+'.json');sig=sha(path);unbounded(read(path))
        check(key.startswith('P04-dev-PX14'+lane.upper()+'-')and sig==r['lease']and
              verify_publication(key,rev,sig)==r['assets'],'receipt')
        source,files=closed(path)
        check(source==rev and r['stage']in ('done','error'),'closed owner')
        proof=read(PUB/'complete'/path.name)
        groups=[[]];n=0
        for f in files:
            size=f.stat().st_size
            if n+size>1150*1024**2:groups.append([]);n=0
            groups[-1].append(f);n+=size
        check(len(groups)==len(proof['assets']),'archive count')
        for part,a in zip(groups,proof['assets']):
            h=online[a['id']]
            check(a['rid']==rid and h['name']==a['name'] and h['state']=='uploaded'and
                  h['digest']=='sha256:'+a['sha256'] and h['size']==a['size'] and
                  h['browser_download_url']==a['url'],'remote metadata')
            stamp=signature(part)
            cached=cache/str(a['id'])if cache else None
            expect=[a['size'],a['sha256'],a['members']]
            prior=read(cached) if cached and cached.exists() else {}
            if (prior.get('file_set')==stamp and prior.get('archive')==expect and
                prior.get('ticket')==sig and prior.get('source')==rev):
                hashed=prior['hashed']
            else:
                actual=list(pack(part))
                check(actual==expect and signature(part)==stamp,'changed contents for '+key)
                hashed=now()
                if cached:
                    put(cached,dict(file_set=stamp,archive=actual,source=rev,ticket=sig,hashed=hashed))
            out.append(dict(lane=lane,job=key,status=r['stage'],asset=a['id'],members=a['members'],
                bytes=a['size'],digest=h['digest'],url=h['browser_download_url'],source=rev,
                ticket_sha256=sig,last_stream_check=hashed))
    print(lane,len(items),sum(x['members']for x in out),sum(x['bytes']for x in out),flush=True)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',action='store_true',help='Reuse previous full stream checks with identical source, ticket, archive and file identities.')
    parser.add_argument('--write',action='store_true',help='Write the compact public ledger only after all checks pass.')
    args=parser.parse_args()
    cache=ROOT/'work/study28/verified-files' if args.cache else None
    if cache:cache.mkdir(exist_ok=True,parents=True)
    t=now();states={k:status(k)for k in SOURCES};out=[]
    for lane,q in states.items():out+=check_lane(lane,q,cache)
    check(len(out)==len({r['asset']for r in out}) and len({r['job']for r in out})==
          sum(bool(t.get('assets'))for r in states.values()for t in r['tasks'].values()),'coverage')
    d=dict(start=t,end=now(),archives=len(out),jobs=len({r['job']for r in out}),
            errors=len({r['job']for r in out if r['status']=='error'}),members=sum(r['members']for r in out),
            bytes=sum(r['bytes']for r in out),scope='Published task records at each named checkpoint. Pending jobs excluded.',
            reused_unchanged_streams=sum(r['last_stream_check']<t for r in out),
            per_lane_at={k:v['at']for k,v in states.items()})
    if args.write:
        write('audit/published.csv',out);put(OUT/'audit/published.json',d)
    print({k:v for k,v in d.items() if k!='per_lane_at'},flush=True)


if __name__=='__main__':main()
