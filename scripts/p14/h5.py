"""H5. Expose the observer alone to an assumed effort scale during real simulation."""
from .common import *
from . import h4,w2,w4,d4,s,j2,k5_replay
import numpy as np,ctypes as ct
from collections import Counter,defaultdict

LABEL='P14H5';PREFIX='P04-dev-PX14H5-'
D=W/LABEL;GPU=False
PLAN=ROOT/'experiments/terrain_memory/p14/h5-protocol.json'
REG=PLAN.with_name('h5.json')
CFG=read(PLAN);SCOPE=CFG['scope']
IDS=range(*CFG['range'])
LIB=ROOT/'work/stressH5/w2_trot.so'
END=PREFIX+'summary'


def entry(i):return PREFIX+f'entry-{i}'
def job(i,g):return PREFIX+f'control-{i}-{g}'
def parts(i):return (0,1,2)


def build():
    rows={}
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,ram=3,disk=1)
    for i in IDS:
        for g in parts(i):add(rows,job(i,g),'control',['test',i,g],36,[entry(i)],ram=3,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(plan=sha(PLAN),h5=sha(LIB),M=sha(w4.m_speed.library),veto=j2.binding()['veto'],
                split=sha(ROOT/'scripts/p14/h5_split.hpp'))
def verify(t):check(t==dict(t,**binding()),'H5 binding')


def await_inputs(t):
    from . import u5,g4,l4,e5,j4_core
    old=[*u5.TRAIN,*u5.VAL,*u5.TEST,*g4.IDS,*l4.IDS,*e5.IDS,*w4.IDS,*j4_core.TRAIN,*j4_core.VAL,*j4_core.TEST]
    check(not set(old)&set(IDS)and len(IDS)==32,'H5 independent')
    for lane in ('H4','U5','K5','G4'):
        u=read(BASE/('MCP-RL-p04-'+CFG[lane][:12])/'work/p04'/('P14'+lane)/'boundary.json')
        check(u['source']==CFG[lane]and u['M']==t['M'],'prior')
        if lane!='K5':check(u['veto']==t['veto'],'same gate')
    check(CFG['modes']==k5_replay.MODES and CFG['surfaces']==g4.CFG['surfaces'],'cross-over')


def priority(row):
    k,*args=row['args']
    return (dict(test=0,entry=1,summary=2)[k],args)
def admit(r,active,tasks,rows):return len(active)<int(os.getenv('P14_CPU_WORKERS','2'))


def design(i):
    key=int(np.random.default_rng(CFG['seed']).permutation(32)[i-IDS.start])
    base,h=divmod(key,16);route,act=divmod(h,4)
    return dict(parent=i,speed=CFG['speeds'][base],route=route,layout=w2.CFG['layouts'][act],
                mission=w2.CFG['tasks'][route],bend=1 if (route+base+act)%2 else -1,
                frac=float(np.random.default_rng(CFG['seed']+i).uniform(.2,.76)))


def summarize(a,z,e,log,raw,pi,scale):
    count=len(z);u=log[1:count];q=raw[1:count]
    check(count>1 and np.isfinite(u).all()and np.isfinite(q).all() and np.all(u[:,28]==1),'one sample')
    check(np.max(abs(q[:,:12]*scale-q[:,12:]))<1.e-8,'effort intervention')
    ctrl=z[:-1,37:49]
    qpos=.55*z[:-1,7:19]+.45*z[1:,7:19]
    qvel=.55*z[:-1,25:37]+.45*z[1:,25:37]
    check(np.max(abs(q[:,:12]-(60.*(ctrl-qpos)-5.*qvel)))<1.e-8,'previously applied servo')
    observation=u[:,9:12]
    force=e[1:,124:127]
    if pi in (1,2,3):check(np.array_equal(force,observation),'same force and velocity')
    if pi in (4,6):check(np.array_equal(force,u[:,6:9]),'dynamic force route')
    if pi==4:check(np.array_equal(observation,u[:,3:6]),'pure endpoint for velocity')
    if pi==5:check(np.array_equal(force,u[:,3:6])and np.array_equal(observation,u[:,6:9]),'pure endpoint for force')
    perturb=.002*np.cumsum(observation-u[:,3:6],axis=0)
    peak=float(np.linalg.norm(perturb,axis=1).max())
    if pi==6:check(peak<k5_replay.HIGH+1.e-8,'DC perturbation')
    if pi in (1,4):check(peak<1.e-9,'no additional impulse')
    truth=np.diff(z[:,19:22],axis=0)/.002
    err=observation-truth
    vz=e[:,2]-z[:,21]
    lost=np.flatnonzero(abs(vz)>1.)
    j=np.arange(500,count-100,100)
    ewin=None
    if len(j):
        path=np.r_[np.zeros((1,2)),.002*np.cumsum(e[:,:2],axis=0)]
        obs=np.linalg.norm(path[j+100]-path[j],axis=1)
        measured=np.linalg.norm(z[j+100,:2]-z[j,:2],axis=1)
        ewin=float(np.mean(((obs-measured)/.2)**2)**.5)
    a.update(peak_dv_direct=peak,accel_z_bias=float(err[:,2].mean()),applied_effort_bias=float(np.mean(q[:,12:]-q[:,:12])),
        base_accel_rmse=float(np.sqrt(np.mean(err**2))),vz_error_rms=float(np.sqrt(np.mean(vz**2))),
        above1=bool(len(lost)),first_vz_error_s=float(.002*lost[0])if len(lost)else None,
        kinematic_active=float(np.mean(e[:,11]>.05)),chord_rmse=ewin,windows=len(j))


def trial(env,d,start,r,surface,scale,variant):
    code=CFG['modes'].index(variant)+1
    dll=ct.CDLL(str(LIB));y=np.zeros((len(r),32));raw=np.zeros((len(r),24));u=np.zeros((len(r),60))
    for f,args in [(dll.l4_set,[ct.c_int,ct.c_void_p]),(dll.h4_set,[ct.c_int,ct.c_void_p]),
                   (dll.h5_set,[ct.c_int]),(dll.h5_stress,[ct.c_double,ct.c_void_p])]:
        f.argtypes=args;f.restype=None
    dll.h4_set(code if code<4 else 2,y.ctypes.data);dll.l4_set(0,u.ctypes.data)
    dll.h5_set(code-3 if code>=4 else 0);dll.h5_stress(scale,raw.ctypes.data)
    try:
        args=w4.options(d,env,'period','clean',len(r))
        args['obs'][5]=10
        a,z,e,ref,wet=w2.invoke(args,d,start,w4.SURFACES[surface],r)
        diag=d4.read_diagnostic(LIB)
    finally:
        dll.l4_set(0,None);dll.h4_set(0,None);dll.h5_set(0);dll.h5_stress(1.,None)
    check(not diag[4],'in grid')
    lifts=w2.measure(a,z,e,ref,wet);w4.observe(a,z,e);h4.l4.assess(a,z,u,env[0])
    summarize(a,z,e,y,raw,code,scale)
    condition=f'effort_{round(100*scale)}'
    a.update(variant=variant,clock=condition,scale=scale,cohort='stress',key=surface+'_'+condition+'_'+variant,
        profile=surface,mission=d['mission'],layout=d['layout'],terminal_geometry=int(diag[11]),pose_threshold=bool(diag[9]))
    return a,z,e,ref,wet,lifts,y[:len(z)]


def panel(out,i,g):
    source=s.get(entry(i))
    if not source['entered']:return dict(entered=False,parent=i,physical=0,rows=[])
    f=W/entry(i)/'integration.npz';check(sha(f)==source['state'],'entry')
    with np.load(f)as x:start=x['q0'],x['state']
    d=design(i);r=w2.commands(d,CFG['ticks']);env=w2.sim.environment(LIB)
    rows=[]
    for surface in CFG['surfaces'][2*g:2*g+2]:
        for scale in CFG['scale']:
            for variant in CFG['modes']:
                put(out/'live.json',dict(at=now(),phase=[surface,scale,variant],completed=len(rows),planned=36))
                a,z,e,ref,wet,lifts,y=trial(env,d,start,r,surface,scale,variant)
                if scale==1. and variant=='right':initial=z[0,:49].copy()
                check(np.array_equal(z[0,:49],initial),'no first-tick intervention')
                key=a['key'];file=out/(key+'-estimate.npz')
                np.savez_compressed(file,endpoint=y[:,3:6].astype('f4'),integrated=y[:,9:12].astype('f4'),
                    force_accel=e[:,124:127].astype('f4'),true_velocity=z[:,19:22].astype('f4'))
                a.update(estimate_sha256=sha(file),trajectory_sha256=w2.store_trace(out/(key+'.npz'),z,e,ref,wet,lifts))
                rows.append(a)
    check(len(rows)==36,'grid')
    return dict(entered=True,parent=i,mission=d,physical=len(rows),rows=rows)


def report():
    unique=set();missing=[];groups=defaultdict(Counter)
    for i in IDS:
        info=s.get(entry(i))
        if not info['entered']:missing.append(i);continue
        check(info['state']not in unique,'unique')
        unique.add(info['state'])
        for g in parts(i):
            q=s.get(job(i,g))
            check(q['mission']==design(i)and len(q['rows'])==36,'plan')
            for a in q['rows']:
                groups[a['clock']+'/'+a['variant']].update(n=1,passed=a['qualified'],complete=a['completed'],
                        bad=a['unverified_lifts'],drift=a['above1'],invalid=not a['numerical_ok'])
    return dict(groups=groups,missing=missing,formal=False)


def run(out,row,rev):
    action,*args=row['args']
    if action=='entry':
        from .m_run import fresh
        i=args[0];start=fresh(out,i)
        obj=dict(entered=start is not None,parent=i,state=sha(out/'integration.npz')if start else None,physical=1)
    elif action=='test':obj=panel(out,*args)
    else:obj=report()
    put(out/'data.json',obj)
    return dict(status='measured'if obj.get('entered',True)else'no_entry',physical=obj.get('physical',0),
                positions=row['positions'],digest=sha(out/'data.json'))
