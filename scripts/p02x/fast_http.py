"""Fixed GitHub endpoints. Separate workers reuse connections; no secrets in argv, disk or telemetry."""
from collections import deque
from pathlib import Path
import os,time,threading,subprocess as sp
import requests
from .storage import GH,REPO,check
from .resident import DATA,PLAN,ROOT,read
from .release5 import inherited
from .release_queue import OFFICIAL

class LinkError(RuntimeError):
    pass

def route(i):
    if i==0:
        return 'http://127.0.0.1:17985' if inherited() else None
    data=DATA
    if os.getenv('P02_UPLOADS') in ('base','focus6','tail6','strain7','stride7','return7','chart7','seal7'):
        spec=read(PLAN/'upload-pool.json')
        data=ROOT.parent/('MCP-RL-p02x-'+spec['newer_pool'][:12])/'work/p02x'
    f=data/f'link-{i}.json'
    if not f.is_file():return None
    x=read(f)
    if x.get('retire'):return None
    p=Path('/proc')/str(x['pid'])
    try:
        a=(p/'stat').read_text().split()
        if (int(a[3])==x['parent'] and a[21]==x['start'] and
            (p/'cwd').resolve()==data.parents[1] and b'p02x.fast_delivery' in (p/'cmdline').read_bytes()):
            return f'http://127.0.0.1:{17985+i}'
    except FileNotFoundError:
        return None

class Client:
    def __init__(self):
        self.local=threading.local()
        self.guard=threading.Lock()
        self.starts=deque()
        self.pause=0.
        self.last=0.
        self.auth=sp.check_output([GH,'auth','token','--hostname','github.com'],stderr=sp.DEVNULL).decode().strip()

    def pool(self,url):
        if getattr(self.local,'proxy',None)!=url:
            if hasattr(self.local,'session'):self.local.session.close()
            session=requests.Session()
            session.trust_env=False
            session.proxies={'https':url}
            session.headers.update({'Authorization':'Bearer '+self.auth,'Accept':'application/vnd.github+json',
                                    'User-Agent':'MCP-RL-D57-release'})
            self.local.session=session
            self.local.proxy=url
        return self.local.session

    def reserve(self,write):
        while True:
            with self.guard:
                t=time.time()
                while self.starts and self.starts[0]<=t-3600:self.starts.popleft()
                wait=self.pause-t
                if write:
                    wait=max(wait,self.last+1.1-t)
                    if len(self.starts)>=420:wait=max(wait,self.starts[0]+3600-t)
                if wait<=0:
                    if write:
                        self.last=t;self.starts.append(t)
                    return
            time.sleep(wait)

    def call(self,link,path,body=None,missing=False):
        proxy=route(link)
        if not proxy:proxy=route(0) or OFFICIAL
        if not proxy:raise LinkError('route unavailable')
        write=body is not None
        self.reserve(write)
        host='uploads.github.com' if write else 'api.github.com'
        url='https://'+host+'/repos/'+REPO+'/'+path
        session=self.pool(proxy)
        # Connect and socket inactivity bounds only. No deadline on an upload or process.
        try:
            r=session.request('POST' if write else 'GET',url,data=body,allow_redirects=False,
                headers={'Content-Type':'application/octet-stream'} if write else {},
                timeout=(10.,120.))
        except requests.RequestException as e:
            session.close()
            self.local.proxy=None
            raise LinkError(type(e).__name__) from None
        if missing and r.status_code==404:return None
        if r.status_code in (403,429):
            t=time.time()
            wait=int(r.headers.get('Retry-After',60))
            if r.headers.get('X-RateLimit-Remaining')=='0':
                wait=max(wait,int(r.headers.get('X-RateLimit-Reset',0))-t+1)
            with self.guard:self.pause=max(self.pause,t+wait)
        if r.status_code!=(201 if write else 200):raise LinkError('http '+str(r.status_code))
        try:return r.json()
        except ValueError:raise LinkError('response not JSON') from None

    def assets(self,link,rid):
        seen={};page=1
        while True:
            items=self.call(link,'releases/'+str(rid)+'/assets?per_page=100&page='+str(page))
            for a in items:
                if a['state']=='uploaded' or a['name'] not in seen:seen[a['name']]=a
            if len(items)<100:return seen
            page+=1

    def catalog(self,link,src):
        tag='p02x-'+src[:12]
        item=self.call(link,'releases/tags/'+tag,missing=True)
        if item is None:
            # Same frozen source and tag as the original publisher.
            check(self.call(link,'commits/'+src)['sha']==src,'unpublished source')
            env=dict(os.environ)
            url=route(link) or route(0) or OFFICIAL
            env.update(HTTPS_PROXY=url,https_proxy=url,HTTP_PROXY=url,http_proxy=url)
            self.reserve(True)
            result=sp.run([GH,'release','create',tag,'--repo',REPO,'--target',src,'--latest=false',
                '--title','P02 development '+src[:12],'--notes','Original simulation data and member manifests.'],
                env=env,stdout=sp.DEVNULL,stderr=sp.DEVNULL)
            item=self.call(link,'releases/tags/'+tag)
        check(item['tag_name']==tag and not item['draft'],'wrong release')
        check(self.call(link,'commits/'+tag)['sha']==src,'moved tag')
        rid=item['id']
        return rid,self.assets(link,rid)

    def verify(self,link,row):
        live=self.call(link,'releases/assets/'+str(row['id']))
        check(live['id']==row['id'],'changed asset')
        return live
