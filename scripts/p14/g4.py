"""Measure how changing the unreachable wrench component affects locomotion."""
from .common import *
from . import l4,w2,w4,j2,s,d4
from scipy.spatial.transform import Rotation
import numpy as np,ctypes as ct,itertools
from collections import defaultdict,Counter

LABEL='P14G4'
PREFIX='P04-dev-PX14G4-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/g4-protocol.json'
REG=PLAN.with_name('g4.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
MAIN,STRESS,LONG=[range(*CFG[k])for k in ('main','stress','long')]
IDS=[*MAIN,*STRESS,*LONG]
LIB=ROOT/'work/feasibleG4/w2_trot.so'
END=PREFIX+'summary'


def entry(i):return PREFIX+'entry-'+str(i)
def job(i,g):return PREFIX+f'control-{i}-{g}'
def parts(i):return (0,1)if i not in LONG else (2,3)


def conditions(i,g):
    if i in LONG:
        for geom,clock,ratio in itertools.product(CFG['geometry'],['clean','planned'],[0.,1.]):
            yield CFG['long_surfaces'][g-2],geom,clock,ratio
    else:
        for material in CFG['surfaces'][3*g:3*(g+1)]:
            for clock in ('clean','planned'):
                for geom in CFG['geometry']:
                    for ratio in ([0.,.5,1.]if geom=='period'else[0.,1.]):
                        yield material,geom,clock,ratio
            for ratio in (0.,1.):yield material,'period','fifo',ratio


def build():
    rows={}
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,ram=2.5,disk=1)
    for i in IDS:
        for g in parts(i):add(rows,job(i,g),'control',['compare',i,g],8 if i in LONG else 36,
                             [entry(i)],ram=3,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(plan_hash=sha(PLAN),lib=sha(LIB),M=sha(w4.m_speed.library),
        veto=j2.binding()['veto'],lead=sha(ROOT/'scripts/p14/l4_compensation.hpp'))
def verify(t):check(t==dict(t,**binding()),'G4 binding')
def await_inputs(t):
    from . import e5,j4_core
    q=read(BASE/('MCP-RL-p04-'+CFG['L4'][:12])/'work/p04/P14L4/boundary.json')
    check(t['M']==q['M']and t['veto']==q['veto'] and CFG['L4']==q['source'],'old controller')
    check(len(set(IDS))==96 and not set(IDS)&set([*l4.IDS,*e5.IDS,*j4_core.TEST,*j4_core.TRAIN,*j4_core.VAL,*w4.IDS]),'source')
def priority(r):return (dict(compare=0,entry=1,summary=2)[r['args'][0]],r['args'])
def admit(r,active,tasks,rows):return len(active)<int(os.getenv('P14_CPU_WORKERS','5'))


def design(i):
    rng=np.random.default_rng(CFG['seed']+i)
    if i in LONG:
        return dict(parent=i,cohort='long',speed=.5 if i%2==0 else .9,route=3,mission='repeat',
                    bend=1 if (i//2)%2 else -1,layout='corridor_to_end',frac=.1)
    if i in MAIN:
        a=np.random.default_rng(CFG['seed']).permutation(64)[i-MAIN.start]
        speed=CFG['speeds'][int(a)//16]
    else:
        a=np.random.default_rng(CFG['seed']+300).permutation(16)[i-STRESS.start]
        speed=1.2
    k,h=divmod(int(a)%16,4)
    return dict(parent=i,cohort='main' if i in MAIN else 'stress',speed=speed,route=k,bend=1 if (k+h)%2 else -1,
                mission=w2.CFG['tasks'][k],layout=w2.CFG['layouts'][h],frac=float(rng.uniform(.2,.76)))


def indicators(values):
    a=values[values[:,1]==1]
    if len(a)==0:return dict(eligible_ticks=0)
    axial=np.sum(a[:,11:17]*a[:,24:30],axis=1)
    check(np.max(abs(a[:,2]))<1.e-8,'support line')
    check(np.max(abs(a[:,10]-a[:,9]))<1.e-7,'predicted moment')
    check(np.max(abs(axial-a[:,9]))<1.e-6,'applied wrench residual')
    check(np.max(abs(a[:,9])-abs(a[:,3]))<1.e-7,'unavailable moment increased')
    rms=lambda x:float(np.mean(x**2)**.5)
    return dict(eligible_ticks=len(a),active=int((np.linalg.norm(a[:,7:9],axis=1)>1.e-8).sum()),
        limited=int((a[:,6]<.99999).sum()),rms_requested_Nm=rms(a[:,3]),rms_revised_Nm=rms(a[:,9]),
        rms_unavailable_Nm=rms(axial),max_null=float(a[:,2].max()),max_identity=float(abs(axial-a[:,9]).max()),
        peak_task_leak=float(a[:,23].max()),rms_delta=float(np.mean(np.sum(a[:,7:9]**2,axis=1))**.5))


def trial(env,d,start,r,surface,geom,clock,ratio):
    lib=ct.CDLL(str(LIB))
    g=lib.g4_set;g.argtypes=[ct.c_double,ct.c_void_p];g.restype=None
    l=lib.l4_set;l.argtypes=[ct.c_int,ct.c_void_p];l.restype=None
    n=len(r);v=np.zeros((n,32));cmd=np.zeros((n,60))
    g(ratio,v.ctypes.data);l(3 if clock=='planned' else 0,cmd.ctypes.data)
    try:
        args=w4.options(d,env,'period','clean'if clock=='clean' else'fifo',n)
        param=args['controller']
        param[0],param[1],param[3]=CFG['geometry'][geom]
        a,z,e,ref,wet=w2.invoke(args,d,start,w4.SURFACES[surface],r)
        diag=d4.read_diagnostic(LIB)
    finally:l(0,None);g(0.,None)
    lifts=w2.measure(a,z,e,ref,wet)
    w4.observe(a,z,e)
    l4.assess(a,z,cmd,env[0])
    v=v[:len(z)]
    check(np.isfinite(v).all() and not diag[4],'out of range')
    theta=Rotation.from_quat(z[:,[4,5,6,3]]).as_euler('xyz',degrees=True)
    # Whole-trajectory measurements retained, paired main contrast uses complete post-ramp measurements.
    def attitude(start):
        q=theta[start:]
        if not len(q):return None
        return [float(q[:,0].std()),float(q[:,1].std()),float(np.linalg.norm(q[:,:2].std(0)))]
    att=attitude(1600)
    roll,pitch,tilt=att or [None]*3
    err=z[:,19:21]-ref[:len(z),0,None]*np.c_[np.cos(ref[:len(z),1]),np.sin(ref[:len(z),1])]
    xerr=err[:,0]*np.cos(ref[:len(z),1])+err[:,1]*np.sin(ref[:len(z),1])
    yerr=err[:,1]*np.cos(ref[:len(z),1])-err[:,0]*np.sin(ref[:len(z),1])
    a.update(variant=geom+'_'+str(round(ratio*100)),clock=clock,profile=surface,alpha=ratio,geometry=geom,
             mission=d['mission'],layout=d['layout'],cohort=d['cohort'],terminal_geometry=int(diag[11]),
             pose_threshold=bool(diag[9]),roll_sd_deg=roll,pitch_sd_deg=pitch,tilt_sd_deg=tilt,
             full_attitude_sd_deg=attitude(0),peak_roll_deg=float(abs(theta[:,0]).max()),
             along=float(np.mean(xerr**2)**.5),lateral=float(np.mean(yerr**2)**.5),**indicators(v))
    a['key']=surface+'_'+clock+'_'+a['variant']
    return a,z,e,ref,wet,lifts,v


def panel(out,i,g):
    a=s.get(entry(i))
    if not a['entered']:return dict(parent=i,entered=False,physical=0,rows=[])
    f=W/entry(i)/'integration.npz'
    check(sha(f)==a['state'],'integration state')
    with np.load(f)as z:start=z['q0'],z['state']
    env=w2.sim.environment(LIB)
    d=design(i)
    r=w4.m_speed.commands(d['speed'],3,d['bend'],CFG['long_steps'])if i in LONG else w2.commands(d,CFG['steps'])
    cases=list(conditions(i,g));rows=[]
    for args in cases:
        put(out/'live.json',dict(at=now(),phase=args,completed=len(rows),planned=len(cases)))
        a,z,e,ref,wet,lifts,v=trial(env,d,start,r,*args)
        name=a['key']
        f=out/(name+'-axis.npz')
        np.savez_compressed(f,projection=v[:,:11].astype('f4'),foot_error=v[:,23].astype('f4'),
                    twist=v[:,11:17].astype('f4'),residual=v[:,24:30].astype('f4'))
        a.update(projection_sha=sha(f),trajectory_sha256=w2.store_trace(out/(name+'.npz'),z,e,ref,wet,lifts))
        rows.append(a)
    return dict(parent=i,entered=True,mission=d,physical=len(rows),rows=rows)


def report():
    starts=set();missing=[];counts=defaultdict(Counter)
    for i in IDS:
        v=s.get(entry(i))
        if not v['entered']:missing.append(i);continue
        check(v['state'] not in starts,'unique start')
        starts.add(v['state'])
        for g in parts(i):
            t=s.get(job(i,g))
            check(t['mission']==design(i) and t['physical']==len(list(conditions(i,g))),'registered count')
            for a in t['rows']:
                c=counts['/'.join([a['cohort'],str(a['speed']),a['clock'],a['variant']])]
                c.update(n=1,passed=a['qualified'],complete=a['completed'],bad=a['unverified_lifts'],
                         invalid=not a['numerical_ok'],eligible=a['eligible_ticks'],changed=a.get('active',0))
    return dict(summary=counts,missing=missing,formal=False)


def run(out,row,rev):
    stage,*args=row['args'];n=0
    if stage=='entry':
        from .m_run import fresh
        i=args[0];start=fresh(out,i);n=1
        obj=dict(parent=i,entered=start is not None,state=sha(out/'integration.npz')if start else None)
    elif stage=='compare':
        obj=panel(out,*args);n=obj['physical']
    else:obj=report()
    put(out/'data.json',obj)
    return dict(status='measured'if obj.get('entered',True)else'no_entry',
                positions=row['positions'],physical=n,digest=sha(out/'data.json'))
