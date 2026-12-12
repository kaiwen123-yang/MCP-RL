"""P03-dev. Compact observational index and server-only, incremental GitHub handoff.
Run via the W61 lease. Only close data whose owning ticket is ended. No deletion,
no relay, no overwrites and no reissue of physical jobs.
"""
import os,json,sys,time,hashlib,subprocess,io,tempfile,tarfile,fcntl
from pathlib import Path
import requests
from p02x.resident import put,read,head
from p02x.storage import GH,REPO
BASE=Path('/root/autodl-tmp')
POOL=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
STORE=Path.cwd()/'work/p03/evidence'
SOURCE=['3db40070633b','a2533144c84f','c48eac517843','17722c759943','2f077b2c8539','86eedac1d387','f61fd474c3d0']
PPO=('straight-7311','speed-7311','speed-7312','straight-7312')
PLAN={'E01':(0,'P03-dev-E01'),'AB01-b':(1,'P03-dev-AB01/b'),'CD01-audit':(1,'P03-dev-CD01'),
      'CD01-run':(2,'P03-dev-CD01'),'AB01-a':(3,'P03-dev-AB01/a'),'F02-r1':(3,'F02'),
      'CD02-audit':(4,'P03-dev-CD02-audit'),'B02':(5,'P03-dev-B02'),'F04':(6,'F04'),
      'A02':(6,'P03-dev-A02'),'CD02-run':(6,'P03-dev-CD02-run'),'E03':(6,'P03-dev-E03')}
PLAN.update({'F03-'+str(i):(4,'F03/parent-'+str(i)) for i in range(4)})
PLAN.update({'E02-'+n:(2,'P03-dev-E02/'+n) for n in PPO})
for g in ('portB','biasguard'):
    for stage in ('E300','E600'):PLAN['F01-'+g+'-'+stage]=(0,None)
def root(i):return BASE/('MCP-RL-p03-'+SOURCE[i])
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inventory():
    ready={}; pending=[]; bad=[]; skipped=[]
    for key,(i,name) in PLAN.items():
        job='P03-dev-'+key
        ticket=POOL/(job+'.json')
        if not ticket.exists() or read(ticket)['state']!='ended':
            if key.startswith('F01-'):
                group=key.split('-')[1]
                status=read(root(i)/'work/p03/F01'/group/'status.json')
                if status['state'] in ('negative','reconcile','complete'):
                    skipped.append(key);continue
            pending.append(key);continue
        d=read(ticket)
        if d['exit_code']!=0:bad.append(key);continue
        if name:
            assert Path(d['runtime'])==root(i)
            folders=[root(i)/'work/p03'/name]
        else:
            r=Path(d['runtime'])
            assert r.parent==BASE and r.name.startswith('MCP-RL-p03-f01-')
            ep=r/'work/w63/jobs'/job
            if not (ep/'receipt.json').exists():bad.append(key);continue
            raw=list((r/'work/w63/d-original').glob('*/raw/*-'+key.split('-')[-1].lower()))
            assert len(raw)==1
            folders=[ep,*raw]
            folders.append(Path(read(ep/'receipt.json')['native_result']))
        if not all(f.exists() for f in folders):bad.append(key);continue
        ready[key]=[ticket,*folders]
    return ready,pending,bad,skipped
def chunks(folders):
    n=0;part=[]
    for folder in folders:
        for p in sorted(folder.rglob('*')) if folder.is_dir() else [folder]:
            if p.is_symlink() or not p.is_file() or p.suffix not in ('.pt','.json','.jsonl','.npz','.xml','.csv'):continue
            if not p.resolve().is_relative_to(BASE) or p.name.startswith('.'):continue
            size=p.stat().st_size
            if size>1200*1024**2:raise RuntimeError('split member required')
            if n+size>1200*1024**2 and part:
                yield part
                part=[];n=0
            part.append(p);n+=size
    if part:yield part
def pack(f,files):
    with tarfile.open(fileobj=f,mode='w') as t:
        rows=[]
        for p in files:
            name=p.relative_to(BASE).as_posix()
            h=tarfile.TarInfo(name);h.size=p.stat().st_size;h.mode=0o600
            rows.append(dict(path=name,bytes=h.size,sha256=sha(p)))
            with p.open('rb') as s:t.addfile(h,s)
        b=json.dumps(rows,sort_keys=True).encode()
        h=tarfile.TarInfo('members.json');h.size=len(b)
        t.addfile(h,io.BytesIO(b))
    f.flush();size=f.tell();f.seek(0)
    digest=hashlib.file_digest(f,'sha256').hexdigest();f.seek(0)
    return size,digest
class Client:
    def __init__(self):
        assert os.getenv('W62_EFFECTIVE_EGRESS')=='autodl-academic'
        env=subprocess.check_output(['bash','-c','source /etc/network_turbo >/dev/null && printf %s "$https_proxy"'],text=True)
        assert env and env==os.environ['https_proxy']
        self.s=requests.Session();self.s.trust_env=False;self.s.proxies={'https':env}
        token=subprocess.check_output([GH,'auth','token','--hostname','github.com'],stderr=subprocess.DEVNULL).decode().strip()
        self.s.headers.update({'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','User-Agent':'D57-P03'})
    def call(self,suffix,*,obj=None,data=None,missing=False):
        upload=data is not None
        url='https://'+('uploads' if upload else 'api')+'.github.com/repos/'+REPO+'/'+suffix
        post=upload or obj is not None
        req=self.s.request('POST' if post else 'GET',url,json=obj,data=data,
              headers={'Content-Type':'application/octet-stream'} if upload else {},timeout=(10,120),allow_redirects=False)
        if missing and req.status_code==404:return None
        if req.status_code!=(201 if post else 200):raise RuntimeError('github HTTP '+str(req.status_code))
        return req.json()
    def catalog(self,src):
        tag='p03-dev-'+src[:12]
        r=self.call('releases/tags/'+tag,missing=True)
        if not r:
            assert self.call('commits/'+src)['sha']==src
            r=self.call('releases',obj=dict(tag_name=tag,target_commitish=src,name='P03 development '+src[:12],
                body='Simulation records and training checkpoints. See S1_DAILY_WORKLOG.md for scope.',make_latest='false'))
        assert r['tag_name']==tag and not r['draft'] and self.call('commits/'+tag)['sha']==src
        rid=r['id'];catalog={}
        for page in range(1,101):
            a=self.call(f'releases/{rid}/assets?per_page=100&page={page}')
            catalog.update({v['name']:v for v in a})
            if len(a)<100:return rid,catalog
        raise RuntimeError('catalog too large')
def publish(client,key,folders):
    i=PLAN[key][0]
    src=subprocess.check_output(['git','-C',root(i),'rev-parse','HEAD'],text=True).strip()
    assert src.startswith(SOURCE[i])
    rid,live=client.catalog(src)
    parts=[]
    for j,files in enumerate(chunks(folders)):
        name=f'{key}-{j:04d}.tar'
        proof=STORE/(name+'.json')
        if proof.exists():
            row=read(proof)
        else:
            with tempfile.TemporaryFile(dir=STORE) as f:
                n,h=pack(f,files)
                a=live.get(name)
                if a is None:
                    a=client.call(f'releases/{rid}/assets?name={name}',data=f)
                row=dict(id=a['id'],name=name,size=n,digest='sha256:'+h,source=src,members=len(files))
        a=client.call('releases/assets/'+str(row['id']))
        assert a['state']=='uploaded' and all(a[k]==row[k] for k in ('id','name','size','digest'))
        put(proof,row);parts.append(row)
    assert parts
    put(STORE/(key+'.verified.json'),dict(key=key,source=src,parts=parts,at=time.time()))
def main():
    assert os.getenv('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0'
    STORE.mkdir(exist_ok=True,parents=True)
    lk=(STORE/'lock').open('a');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def mark(state):
        put(STORE/'status.json',dict(at=time.time(),state=state,source=head(),ready=list(ready),pending=pending,
            issues=bad,skipped=skipped,verified=[k for k in ready if (STORE/(k+'.verified.json')).exists()],
            failures=errors,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
    errors={};next_try=0;tries=0;last=None
    while True:
        ready,pending,bad,skipped=inventory()
        todo=[k for k in ready if not (STORE/(k+'.verified.json')).exists()]
        if list(ready)!=last:next_try=0;tries=0;last=list(ready)
        mark('waiting' if not todo else 'outbox')
        if todo and time.time()>=next_try and tries<6:
            try:
                c=Client()
                # Check the official path before creating any local pack.
                assert c.call('commits/'+head())['sha']==head()
                errors.pop('route',None)
                for key in todo:
                    try:publish(c,key,ready[key]);errors.pop(key,None)
                    except Exception as exc:errors[key]=type(exc).__name__
                    mark('delivering')
            except Exception as exc:errors['route']=type(exc).__name__
            tries+=1;next_try=time.time()+[60,180,480,900,1800,3600][tries-1]
            mark('deferred' if errors else 'checked')
        if not pending and (not todo or tries>=6):
            mark('incomplete' if errors or bad else 'verified');return
        time.sleep(30)
if __name__=='__main__':main()
