"""A new attempt ledger over immutable prior leases, not an edit of the prior queue."""
from .common import *
from . import j2
import hashlib,collections
from pathlib import Path

def root(rev):
    p=BASE/('MCP-RL-p04-'+rev[:12])
    check(len(rev)==40 and p.resolve()==p,'runtime path')
    return p/'work/p04'

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def verified(rev,label,k):
    w=root(rev);a=read(w/label/'accepted'/(k+'.json'))
    check(a['source']==rev and a['lease']==sha(POOL/(k+'.json'))and
          a['result']==sha(w/k/'result.json')and not a['blocked'],'predecessor '+k)
    return j2.signed(w,rev,k)

def inventory(lane):
    from .motion_export import SOURCES
    sources=dict(SOURCES,j8='4dc2c78b937cbd4b5f4929160928b0670ef33a24')
    names=['j8'] if lane=='r8' else ['z5','u5','c6']
    prior={};finished={};pieces={};notes={}
    import importlib
    for l in names:
        m=importlib.import_module('p14.'+l)
        rev=sources[l];w=root(rev);d=w/m.LABEL
        state=read(d/'status.json');rows,h=m.load()
        check(state['source']==rev and state['registry']==h and set(rows)==set(state['tasks']),'original manifest')
        prior[l]=dict(rev=rev,owner=m.LABEL,registry=h,at=state['at'])
        notes[l]=dict(collections.Counter(v['stage']for v in state['tasks'].values()))
        for k,v in state['tasks'].items():
            short=k.removeprefix('P04-dev-PX14')
            if v['stage']=='done':
                verified(rev,m.LABEL,k)
                finished[k]=[rev,m.LABEL,k,sha(d/'accepted'/(k+'.json'))]
            elif v['stage'] in ('waiting','running','submitted','error'):
                if v['stage']=='error':
                    check(short=='J8-control-tree-16547' and 'forced program missed' in v['reason'],'unhandled fault')
                if (w/k).exists():pieces[k]=[str((w/k).relative_to(BASE))]
            else:check(v['stage'] in ('new','blocked'),'unsupported state')
    return dict(sources=prior,counts=notes,done=finished,fragments=pieces)

class Ledger:
    def __init__(self,lane):
        self.lane=lane
        self.path=ROOT/'experiments/terrain_memory/p14'
        self.dir=ROOT/'work'/('resume-'+lane)
        self.epoch=int(os.environ.get('P14_EPOCH','0'))
        self.prefix='P04-dev-PX14'+lane.upper()+f'-e{self.epoch:03d}-'
        self.label='P14'+lane.upper()+('' if not self.epoch else f'-e{self.epoch:03d}')
        self.D=W/self.label
        self.H=self.path/(lane+'-inputs.json') if self.epoch==0 else self.dir/(str(self.epoch)+'-inputs.json')
        self.reg=self.path/(lane+'.json') if self.epoch==0 else self.dir/(str(self.epoch)+'.json')
        self.refs=read(self.H)
        self.done=self.refs['done']
    def key(self,k):
        check(k.startswith('P04-dev-PX14'),'unexpected logical id')
        return self.prefix+k[len('P04-dev-PX14'):]
    def previous(self,k):
        ans=[BASE/v for v in self.refs['fragments'].get(k,[])]
        for d in ans:check(d.resolve()==d and d.is_relative_to(BASE) and d.is_dir(),'fragment path')
        return ans
    def path_for(self,k):
        if k in self.done:
            rev,label,job,sig=self.done[k]
            return root(rev)/job
        return W/self.key(k)
    def get(self,k):
        if k in self.done:
            rev,label,job,sig=self.done[k]
            check(sig==sha(root(rev)/label/'accepted'/(job+'.json')),'signature drift')
            return verified(rev,label,job)
        return verified(os.environ['P04_SHA'],self.label,self.key(k))
    def __truediv__(self,k):return self.path_for(k)
    def filtered(self,full):
        result={}
        for k,r in full.items():
            if k in self.done:continue
            ident=self.key(k)
            t=dict(r,needs=[self.key(n)for n in r['needs'] if n not in self.done],
                   cmd=['p14.queue','worker',ident],logical=k)
            result[ident]=t
        return result
    def register(self,full,plan,write=False):
        rows=self.filtered(full)
        doc=dict(label=self.label,scope='P14 06.2 continuation only',rows=rows,
                 plan=sha(plan),inputs=sha(self.H),deadline=None,wall_deadline_enabled=False,
                 kill_on_conversation_end=False)
        if write:
            check((self.epoch==0 and ROOT.name.startswith('P14-dev-'))or
                  (self.epoch>0 and not self.reg.exists()),'one manifest per epoch')
            put(self.reg,doc)
        check(read(self.reg)==doc,'registry drift')
        return rows,sha(self.reg)
    def shadow(self,tasks,rows):
        z={k:dict(stage='done')for k in self.done}
        z.update({r['logical']:tasks[k]for k,r in rows.items()})
        return z
    def check(self):
        for l,s in self.refs['sources'].items():
            v=read(root(s['rev'])/s['owner']/'boundary.json')
            check(v['registry']==s['registry'] and v['source']==s['rev'],'origin seal')
        for k in self.done:
            check(not (POOL/(self.key(k)+'.json')).exists(),'already settled '+k)
