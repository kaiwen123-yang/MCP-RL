from transport import *
route_guard=threading.Lock(); cache=[0,None];meta_lock=threading.RLock()
targets={};rids={};locks={};queue_live={};failures={};metrics={}
def proxy():
    with route_guard:
        if time.monotonic()>cache[0]:
            cache[:]=[time.monotonic()+240,pick()]
        return cache[1]
def explicit(name):
    return ST/(name+'.json')
def mark(name,stage,**kw):
    with meta_lock:
        goal=targets[name]
        d=metrics.setdefault(name,dict(name=name,source=goal['source'],members=goal['count'],start=now()))
        d.update(stage=stage,at=now(),**kw)
        save(explicit(name),d)
        if stage in ('verified','error'):queue_live.pop(name,None)
        else:queue_live[name]=stage
def ensure_rid(c,src):
    with locks[src]:
        if src not in rids:rids[src]=c.catalog(src)[0]
        return rids[src]
def send(name):
    src=targets[name]['source'];files=targets[name]['files']
    c=Client(proxy());mark(name,'catalog',route=c.route)
    rid=ensure_rid(c,src)
    spec=PL/(name+'.json');posted=DIR/(name+'.posted')
    with tempfile.TemporaryFile(dir=DIR) as f:
        if spec.exists():
            d=read(spec)
            check(d['rid']==rid and d['source']==src and d['members']==len(files),'wrong_release')
            n,h=d['size'],d['sha256']
            a=c.listing(rid).get(name)
        else:
            a=None;n=h=None
        if a is None:
            check(not posted.exists() and not (OK/(name+'.json')).exists(),'previous_id_missing')
            mark(name,'preparing',rid=rid)
            z,w=e.pack(f,files);expected=dict(size=z,sha256=w,source=src,members=len(files),rid=rid)
            if spec.exists():check(expected==read(spec),'input_changed')
            else:save(spec,expected)
            n,h=z,w
            mark(name,'reconcile',rid=rid,size=n,sha256=h)
            a=c.listing(rid).get(name)
            if a is None:
                count=DIR/(name+'.attempts')
                attempts=read(count) if count.exists() else []
                check(len(attempts)<6,'write_attempt_limit')
                attempts.append(now());save(count,attempts)
                mark(name,'uploading',upload_bytes=0)
                class Report:
                    def __init__(self):self.last=time.monotonic()
                    def __len__(self):return n
                    def tell(self):return f.tell()
                    def read(self,*args):
                        got=f.read(*args)
                        if time.monotonic()-self.last>10:
                            mark(name,'uploading',upload_bytes=f.tell());self.last=time.monotonic()
                        return got
                a=c.call(f'releases/{rid}/assets?name={name}',body=Report())
                save(posted,dict(id=a['id'],name=name,digest=a.get('digest')))
        bind(a,name,n,h)
        if posted.exists():check(read(posted)['id']==a['id'],'moved_asset')
        info=c.call('releases/assets/'+str(a['id']));bind(info,name,n,h)
        check(info['id']==a['id'],'id_mismatch')
        mark(name,'readback_queue',rid=rid,id=a['id'],size=n,sha256=h,url=info['browser_download_url'],upload_bytes=n)
        print(now(),'posted',name,n,flush=True)
        return info
