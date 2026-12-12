"""D57-only release I/O. Tokens stay in the authenticated GitHub session."""
from pathlib import Path
from p03.official_resume import official,source
from p03 import evidence as e
from p02x.resident import read,put
import os,sys, tempfile,hashlib,tarfile,json,time,threading,subprocess,io,requests,fcntl,datetime
from urllib.parse import urlsplit
DIR=Path(__file__).resolve().parent
ST=DIR/'states';OK=DIR/'proofs';PL=DIR/'plans'
CA='/etc/ssl/certs/ca-certificates.crt'
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def check(v,label):
    if not v: raise ValueError(label)
def save(p,r):
    tmp=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(r,sort_keys=True,allow_nan=False));tmp.replace(p)
def error(exc):
    return str(exc)[:120] if type(exc) in (ValueError,RuntimeError) else type(exc).__name__
def pick():
    proxy,ca=official()
    ses=requests.Session();ses.trust_env=False;ses.proxies={'https':proxy};ses.verify=ca
    try:
        for host in ('api.github.com','uploads.github.com'):
            r=ses.head('https://'+host+'/',timeout=(5,10),allow_redirects=False)
            check(r.status_code in (200,204,301,302,400,404,405),'academic_http_'+str(r.status_code))
        save(DIR/'route.json',dict(at=now(),route='academic'));return proxy
    except (requests.exceptions.ConnectionError,requests.exceptions.Timeout,ValueError) as exc:
        save(DIR/'route.json',dict(at=now(),route='direct',failure=error(exc)));return None
    finally:ses.close()
write_guard=threading.Lock();last_write=0
def pace():
    global last_write
    with write_guard:
        time.sleep(max(0,last_write+1.1-time.monotonic()));last_write=time.monotonic()
class Client:
    def __init__(self,proxy):
        self.proxy=proxy;self.route='academic' if proxy else 'direct'
        self.s=self.session()
        token=subprocess.check_output([e.GH,'auth','token','--hostname','github.com'],stderr=subprocess.DEVNULL).decode().strip()
        self.s.headers.update({'Authorization':'Bearer '+token})
    def session(self):
        s=requests.Session();s.trust_env=False;s.verify=CA
        s.proxies={'https':self.proxy} if self.proxy else {}
        s.headers.update({'Accept':'application/vnd.github+json','User-Agent':'MCP-RL-D57-P03','Accept-Encoding':'identity','Cache-Control':'no-cache'})
        return s
    def call(self,path,*,body=None,obj=None,missing=False,stream=False):
        host='uploads.github.com' if body is not None else 'api.github.com'
        post=body is not None or obj is not None
        if post:pace()
        url='https://'+host+'/repos/'+e.REPO+'/'+path
        hdr={'Content-Type':'application/octet-stream'} if body is not None else {}
        if stream:hdr['Accept']='application/octet-stream'
        r=self.s.request('POST' if post else 'GET',url,headers=hdr,json=obj,data=body,stream=stream,allow_redirects=False,timeout=(12,150))
        if stream:return r
        if r.status_code==404 and missing:return None
        if r.status_code!=(201 if post else 200):
            raise RuntimeError('HTTP_'+str(r.status_code)+'_'+host+'_'+path.split('/')[0]+'_quota_'+r.headers.get('X-RateLimit-Remaining','?'))
        return r.json()
    def catalog(self,src):
        check(self.call('commits/'+src)['sha']==src,'source_mismatch')
        tag='p03-dev-'+src[:12]
        r=self.call('releases/tags/'+tag,missing=True)
        if r is None:
            old=self.call('git/ref/tags/'+tag,missing=True)
            if old is not None:check(self.call('commits/'+tag)['sha']==src,'tag_conflict')
            r=self.call('releases',obj=dict(tag_name=tag,target_commitish=src,name='P03 development '+src[:12],
                body='Simulation records and training checkpoints. See S1_DAILY_WORKLOG.md for scope.',make_latest='false'))
        check(r['tag_name']==tag and not r['draft'] and self.call('commits/'+tag)['sha']==src,'wrong_release')
        rid=r['id']
        return rid,self.listing(rid)
    def listing(self,rid):
        out={}
        for page in range(1,200):
            rows=self.call(f'releases/{rid}/assets?per_page=100&page={page}')
            for a in rows:out[a['name']]=a
            if len(rows)<100:return out
        raise ValueError('too_many_pages')

def bind(a,name,n,h):
    check(a['state']=='uploaded' and a['name']==name and a['size']==n and a.get('digest')=='sha256:'+h,'metadata_mismatch')
