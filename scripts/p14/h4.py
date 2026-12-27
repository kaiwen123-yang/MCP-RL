"""H4: one causal sensor packet per 2 ms and a translational impulse closure."""
from .common import *
from . import g4,l4,w2,w4,j2,s,d4
import numpy as np,ctypes as ct,itertools
from collections import defaultdict,Counter

LABEL='P14H4'
PREFIX='P04-dev-PX14H4-'
PLAN=ROOT/'experiments/terrain_memory/p14/h4-protocol.json'
REG=PLAN.with_name('h4.json')
D=W/LABEL
CFG=read(PLAN)
SCOPE=CFG['scope']
UP=BASE/('MCP-RL-p04-'+CFG['G4'][:12])/'work/p04'
GPU=False
IDS=range(*CFG['range'])
LIB=ROOT/'work/sampleH4/w2_trot.so'
END=PREFIX+'summary'


def job(i,g):return PREFIX+f'control-{i}-{g}'
def parts(i):return (0,1)


def build():
    rows={}
    for i in IDS:
        for g in parts(i):add(rows,job(i,g),'control',['compare',i,g],30,ram=3,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(plan_hash=sha(PLAN),lib=sha(LIB),M=sha(w4.m_speed.library),G4=sha(g4.REG),
        veto=j2.binding()['veto'],lead=sha(ROOT/'scripts/p14/l4_compensation.hpp'))
def verify(t):check(t==dict(t,**binding()),'H4 binding')
def await_inputs(t):
    base=read(UP/g4.LABEL/'boundary.json')
    check(base['source']==CFG['G4']and base['registry']==t['G4'],'G4 source')
    check(all(base[k]==t[k]for k in ('M','veto','lead')),'controller identity')
    check(IDS==g4.MAIN and CFG['ticks']==g4.CFG['steps']and CFG['materials']==g4.CFG['surfaces'],'no selection')
    check(len(CFG['modes'])==5 and len(CFG['clocks'])==2 and len(IDS)==64,'plan')
def priority(r):return r['args']
def admit(r,active,tasks,rows):
    if r['kind']=='summary':return True
    return len(active)<int(os.getenv('P14_CPU_WORKERS','3'))and (UP/g4.LABEL/'accepted'/(g4.job(*r['args'][1:])+'.json')).exists()


def original(k):return j2.signed(UP,CFG['G4'],k)


def options(tag):
    return {'reference':(0,1),'band1k':(0,5),'left':(0,10),'right':(1,10),
            'balance':(2,10),'robust':(3,10)}[tag]


def measures(a,z,e,tr,mode,decimate):
    r=tr[1:len(z)]
    check(len(r)>0 and np.isfinite(r).all()and np.all(r[:,29]==mode),'clock')
    check(np.all(r[:,28]==(1 if mode else 10//decimate)),'sample count')
    check(np.max(np.abs(e[1:,124:127]-r[:,9:12]))<1.e-8,'acceleration receipt')
    truth=np.diff(z[:,19:22],axis=0)/.002
    rms=lambda v:float(np.mean(v*v)**.5)
    a.update(base_accel_rmse=rms(r[:,9:12]-truth),endpoint_accel_rmse=rms(r[:,3:6]-truth),
             packets=int(r[:,28].sum()),no_substep_access=bool(mode),endpoint_mode=mode)
    if mode<2:
        check(np.array_equal(r[:,9:12],r[:,3:6]),'unchanged')
        return
    A=r[:,12:21].reshape(-1,3,3);b=r[:,21:24]
    x=r[:,6:9]-r[:,3:6];r0=r[:,24:27]
    err=np.einsum('tij,tj->ti',A,x)-b
    check(np.max(abs(err-r0))<1.e-7 and np.max(abs(np.einsum('tji,tj->ti',A,err)+1.e-8*x))<2.e-6,'normal system')
    check(np.allclose(r[:,3:6]+x*r[:,30:31],r[:,9:12],rtol=1e-12,atol=1e-10),'robust estimator')
    check(np.max(np.linalg.norm(r[:,9:12]-r[:,6:9],axis=1))<=(1.e-8 if mode==2 else 1.45000001),'shift')
    a.update(before_momentum_rms=rms(b),after_momentum_rms=rms(err),
             applied_momentum_rms=rms(np.einsum('tij,tj->ti',A,r[:,9:12]-r[:,3:6])-b),
             momentum_accel_rmse=rms(r[:,6:9]-truth),min_mass=float(np.min(np.linalg.svd(A,compute_uv=False))),
             adjustment_p99=float(np.quantile(r[:,31],.99)),adjusted_ticks=int(np.sum(r[:,30]>0.)))


def trial(env,d,start,r,surface,clock,tag):
    mode,n=options(tag)
    lib=ct.CDLL(str(LIB));h,l=lib.h4_set,lib.l4_set
    for fn in (h,l):
        fn.restype=None;fn.argtypes=[ct.c_int,ct.c_void_p]
    y=np.zeros((len(r),32));u=np.zeros((len(r),60))
    h(mode,y.ctypes.data);l(3 if clock=='planned'else 0,u.ctypes.data)
    try:
        args=w4.options(d,env,'period','clean' if clock=='clean' else 'fifo',len(r))
        check(args['obs'][7]==0 and args['obs'][10]==1.45,'observer setting')
        args['obs'][5]=n
        a,z,e,ref,wet=w2.invoke(args,d,start,w4.SURFACES[surface],r)
        diag=d4.read_diagnostic(LIB)
    finally:h(0,None);l(0,None)
    lifts=w2.measure(a,z,e,ref,wet);w4.observe(a,z,e);l4.assess(a,z,u,env[0])
    check(not diag[4] and np.isfinite(y).all(),'grid')
    measures(a,z,e,y,mode,n)
    a.update(variant=tag,clock=clock,profile=surface,cohort='main',terminal_geometry=int(diag[11]),
             mission=d['mission'],layout=d['layout'],pose_threshold=bool(diag[9]),key=surface+'_'+clock+'_'+tag)
    return a,z,e,ref,wet,lifts,y[:len(z)]


def panel(out,i,g):
    entry=original(g4.entry(i))
    if not entry['entered']:return dict(parent=i,entered=False,physical=0,rows=[])
    f=UP/g4.entry(i)/'integration.npz'
    check(sha(f)==entry['state'],'start')
    with np.load(f)as z:start=z['q0'],z['state']
    env=w2.sim.environment(LIB)
    d=g4.design(i);r=w2.commands(d,CFG['ticks'])
    ref=original(g4.job(i,g))
    base={(q['profile'],q['clock']):q for q in ref['rows']if q['variant']==CFG['reference']}
    check(d==ref['mission']and len(base)==9,'G4 conditions')
    rows=[]
    for surface,clock in itertools.product(CFG['materials'][3*g:3*g+3],CFG['clocks']):
        q=base[surface,clock]
        b=UP/g4.job(i,g)/(q['key']+'.npz')
        check(sha(b)==q['trajectory_sha256'],'G4 baseline')
        with np.load(b) as state:prior=state['command']
        for tag in CFG['modes']:
            put(out/'live.json',dict(at=now(),phase=[surface,clock,tag],completed=len(rows),planned=30))
            a,z,e,ref,wet,lifts,v=trial(env,d,start,r,surface,clock,tag)
            check(q['input_sha']==a['input_sha']and q['parent']==i,'same task')
            n=min(len(prior),len(z))
            diff=np.flatnonzero(np.any(prior[:n]!=z[:n,37:49],axis=1))
            check(not len(diff) or diff[0]>=1+a['hold'],'cannot anticipate a sampled measurement')
            a.update(reference_source=g4.job(i,g),reference_key=q['key'],reference_trajectory=q['trajectory_sha256'],
                     first_change=int(diff[0])if len(diff)else None)
            file=out/(a['key']+'-estimate.npz')
            np.savez_compressed(file,packet=v[:,:12].astype('f4'),adjustment=v[:,30:].astype('f4'),
                                delta=np.diff(z[:,19:22],axis=0).astype('f4'))
            a.update(estimate_sha256=sha(file),trajectory_sha256=w2.store_trace(out/(a['key']+'.npz'),z,e,ref,wet,lifts))
            rows.append(a)
    check(len(rows)==30,'panel')
    return dict(parent=i,mission=d,state=entry['state'],entered=True,rows=rows,physical=len(rows))


def report():
    starts=set();missing=[];counts=defaultdict(Counter)
    for i in IDS:
        v=original(g4.entry(i))
        if not v['entered']:missing.append(i);continue
        check(v['state']not in starts,'entry uniqueness')
        starts.add(v['state'])
        for g in parts(i):
            t=s.get(job(i,g))
            check(t['mission']==g4.design(i) and t['state']==v['state']and t['physical']==30,'assignment')
            for a in t['rows']:
                counts[a['clock']+'/'+a['variant']].update(n=1,passed=a['qualified'],complete=a['completed'],
                       invalid=not a['numerical_ok'],bad=a['unverified_lifts'])
    return dict(summary=counts,missing=missing,formal=False)


def run(out,row,rev):
    kind,*args=row['args']
    obj=panel(out,*args) if kind=='compare'else report()
    put(out/'data.json',obj)
    return dict(status='measured'if obj.get('entered',True)else'no_entry',physical=obj.get('physical',0),
                positions=row['positions'],digest=sha(out/'data.json'))
