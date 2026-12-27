"""Delay experiments on disjoint parents. Current-state controller, known one-tick actuation queue."""
from .common import *
from . import w2,w4,d4,j2,s
import numpy as np,ctypes as ct
from collections import Counter,defaultdict

LABEL='P14L4'
PREFIX='P04-dev-PX14L4-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/l4-protocol.json'
REG=PLAN.with_name('l4.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
SHORT=range(*CFG['range'])
LONG=range(*CFG['long'])
IDS=[*SHORT,*LONG]
LIB=ROOT/'work/delayL4/w2_trot.so'
END=PREFIX+'summary'


def job(i,g):return PREFIX+f'control-{i}-{g}'
def entry(i):return PREFIX+'entry-'+str(i)
def parts(i):return (0,1)if i in SHORT else (2,)


def build():
    rows={}
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,ram=2.5,disk=1)
    for i in IDS:
        for g in parts(i):
            add(rows,job(i,g),'control',['matrix',i,g],39 if i in SHORT else 6,[entry(i)],ram=3,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),lib=sha(LIB),veto=j2.binding()['veto'],M=sha(w4.m_speed.library))
def verify(t):check(t==dict(t,**binding()),'L4 materials')
def await_inputs(t):
    from . import e5,j4_core
    check(len(set(IDS))==64 and not set(IDS)&set([*e5.IDS,*j4_core.TEST,*j4_core.TRAIN,*j4_core.VAL,*w4.IDS,*w2.IDS,*w4.w3.IDS]),'disjoint')
    old=read(BASE/('MCP-RL-p04-'+CFG['W4'][:12])/'work/p04/P14W4/boundary.json')
    check(t['veto']==old['veto']and t['M']==old['M'],'same prior')
    m,_=w2.sim.environment(LIB)
    check(np.all(m.actuator_gainprm[:,0]==60)and np.all(m.actuator_biasprm[:,1:3]==[-60,-5]),'servo')
def priority(r):return (dict(matrix=0,entry=1,summary=2)[r['args'][0]],r['args'])
def admit(r,active,tasks,rows):return len(active)<int(os.getenv('P14_CPU_WORKERS','5'))


def design(i):
    if i in LONG:
        return dict(parent=i,speed=.9 if i%2==0 else 1.2,route=3,bend=1 if (i//2)%2 else -1,
                    frac=.10,layout='corridor_to_end',mission='repeat')
    a=int(np.random.default_rng(CFG['seed']).permutation(48)[i-SHORT.start])
    j,b=divmod(a,16);k,h=divmod(b,4)
    return dict(parent=i,speed=CFG['speeds'][j],route=k,bend=1 if (h+j+k)%2 else -1,
                frac=float(np.random.default_rng(CFG['seed']+i).uniform(.2,.76)),
                layout=w2.CFG['layouts'][h],mission=w2.CFG['tasks'][k])


def conditions(i,g):
    if i in LONG:
        for name in CFG['long_surfaces']:
            for tag in CFG['long_arms']:yield name,'fifo',tag
    else:
        for name in CFG['surfaces'][3*g:3*(g+1)]:
            yield name,'clean','raw'
            for clock in CFG['clocks']:
                for tag in CFG['arms']:yield name,clock,tag


def assess(a,z,records,m):
    n=len(z);lag=int(a['hold'])
    req=records[:n,:12]
    lead=records[:n,12:24]
    check(np.array_equal(req+lead,z[:,61:73])and np.abs(lead).max()<=4.,'correction bounds')
    q=z[:,7:19];v=z[:,25:37]
    lo,hi=m.actuator_forcerange.T
    min_u,max_u=m.actuator_ctrlrange.T
    lower=np.maximum(lo,60.*(min_u+1.e-6-q)-5.*v)
    upper=np.minimum(hi,60.*(max_u-1.e-6-q)-5.*v)
    target=q+(np.clip(req+lead,lower,upper)+5.*v)/60.
    clean=q+(np.clip(req,lower,upper)+5.*v)/60.
    check(np.allclose(target[:n-lag],z[lag:,37:49],atol=1.e-12,rtol=0.),'command queue')
    applied=lambda u:np.clip(60.*(u-q[lag:])-5.*v[lag:],lo,hi)
    desired=req[:n-lag]
    err=applied(z[lag:,37:49])-desired
    ref=applied(clean[:n-lag])-desired
    rms=lambda v:float(np.mean(v**2)**.5) if v.size else None
    a.update(torque_start_rmse=rms(err),counterfactual_start_rmse=rms(ref),
             early_torque_rmse=rms(err[:min(1000,n-lag)]),early_counterfactual_rmse=rms(ref[:min(1000,n-lag)]),
             comparison_count=max(0,n-lag),lead_mean=float(np.mean(abs(lead))),
             saturation_count=int(np.sum(abs(lead)>=4.-1.e-10)),demand_projection=float(.002*np.sum(np.abs(req-np.clip(req,lower,upper)))))
    # Compare prior requests against the next encoder readings only after execution.
    if n>1:
        realized=60.*np.diff(q,axis=0)+5.*np.diff(v,axis=0)
        a.update(increment_raw=rms(realized),increment_residual=rms(realized-lead[:-1]))


def trial(env,i,d,start,r,surface,clock,tag):
    mode=CFG['arms'].index(tag)
    fn=ct.CDLL(str(LIB)).l4_set;fn.restype=None;fn.argtypes=[ct.c_int,ct.c_void_p]
    record=np.zeros((len(r),60));fn(mode,record.ctypes.data)
    try:
        args=w4.options(d,env,'period',clock,len(r))
        a,z,e,ref,wet=w2.invoke(args,d,start,w4.SURFACES[surface],r)
        diag=d4.read_diagnostic(LIB)
    finally:fn(0,None)
    lifts=w2.measure(a,z,e,ref,wet)
    w4.observe(a,z,e)
    check(np.isfinite(record).all() and not diag[4],'domain')
    a.update(clock=clock,variant=tag,cohort='long'if i in LONG else 'short',mission=d['mission'],layout=d['layout'],
       profile=surface,key=surface+'_'+clock+'_'+tag,terminal_geometry=int(diag[11]),pose_threshold=bool(diag[9]))
    assess(a,z,record,env[0])
    return a,z,e,ref,wet,lifts,record


def run_panel(out,i,g):
    ok=s.get(entry(i))
    if not ok['entered']:return dict(parent=i,entered=False,physical=0,rows=[])
    f=W/entry(i)/'integration.npz'
    check(sha(f)==ok['state'],'entry signature')
    with np.load(f)as z:start=z['q0'],z['state']
    env=w2.sim.environment(LIB);d=design(i)
    r=w4.m_speed.commands(d['speed'],3,d['bend'],CFG['long_ticks'])if i in LONG else w2.commands(d,CFG['ticks'])
    rows=[];cases=list(conditions(i,g))
    for name,clock,tag in cases:
        put(out/'live.json',dict(at=now(),phase=[name,clock,tag],completed=len(rows),planned=len(cases)))
        a,z,e,ref,wet,lifts,q=trial(env,i,d,start,r,name,clock,tag)
        if tag=='raw':baseline=z[:,37:49].copy()
        n=min(len(z),len(baseline))
        diff=np.flatnonzero(np.any(z[:n,37:49]!=baseline[:n],axis=1))
        check(not len(diff)or diff[0]>=2,'no lead or unapplied queue at entry')
        f=out/(a['key']+'-pd.npz')
        np.savez_compressed(f,request=q[:len(z),:12].astype('f4'),shift=q[:len(z),12:24].astype('f4'),
                   position=z[:,7:19].astype('f4'),velocity=z[:,25:37].astype('f4'))
        a.update(first_delta=int(diff[0])if len(diff)else None,
                 pd_sha=sha(f),trajectory_sha256=w2.store_trace(out/(a['key']+'.npz'),z,e,ref,wet,lifts))
        rows.append(a)
    return dict(parent=i,assignment=d,entered=True,physical=len(rows),rows=rows)


def report():
    seen=set();missing=[];stats=defaultdict(Counter)
    for i in IDS:
        a=s.get(entry(i))
        if not a['entered']:missing.append(i);continue
        check(a['state']not in seen,'unique entry');seen.add(a['state'])
        for g in parts(i):
            t=s.get(job(i,g))
            check(len(t['rows'])==len(list(conditions(i,g)))and t['assignment']==design(i),'positions')
            for r in t['rows']:
                stats[f"{r['cohort']}/{r['speed']}/{r['clock']}/{r['variant']}"].update(
                    n=1,passed=r['qualified'],motion=r['success'],completed=r['completed'],
                    bad=r['unverified_lifts'],invalid=not r['numerical_ok'],timing=r['timing_over_2ms'])
    return dict(missing=missing,summary=stats,formal=False)


def run(out,row,rev):
    mode,*args=row['args'];n=0
    if mode=='entry':
        from .m_run import fresh
        i=args[0];a=fresh(out,i);n=1
        obj=dict(parent=i,entered=a is not None,state=sha(out/'integration.npz')if a else None)
    elif mode=='matrix':
        obj=run_panel(out,*args);n=obj['physical']
    else:obj=report()
    put(out/'data.json',obj)
    return dict(status='measured'if obj.get('entered',True)else'no_entry',
                positions=row['positions'],physical=n,digest=sha(out/'data.json'))
