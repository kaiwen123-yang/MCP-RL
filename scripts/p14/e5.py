"""E5 real simulated interventions with a fixed, raw-history residual observer."""
from .common import *
from . import e4, e4_data, w2, w4, d4, j2, s
import hashlib,itertools,ctypes as ct,numpy as np,functools
from collections import Counter,defaultdict

LABEL='P14E5'
PREFIX='P04-dev-PX14E5-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/e5-protocol.json'
REG=PLAN.with_name('e5.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
IDS=range(*CFG['range'])
UP=BASE/('MCP-RL-p04-'+CFG['E4'][:12])/'work/p04'
LIB=ROOT/'work/refineE5/w2_trot.so'
END=PREFIX+'summary'
PACK=PREFIX+'freeze'
KEYS=[e4.model('forecast',v)for v in e4.CFG['seeds']]


def job(i):return PREFIX+f'control-{i}'
def entry(i):return PREFIX+f'entry-{i}'


def build():
    rows={}
    add(rows,PACK,'report',['pack'],0,ram=2,disk=1)
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,[PACK],ram=2.5,disk=1)
    for i in IDS:add(rows,job(i),'control',['test',i],48,[entry(i),PACK],ram=2.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(plan_hash=sha(PLAN),upstream=CFG['E4'],lib=sha(LIB),M=sha(w4.m_speed.library),
                veto=j2.binding()['veto'],E4=sha(e4.REG),W4=sha(w4.REG))


def verify(t):check(t==dict(t,**binding()),'E5 version')


def await_inputs(t):
    from . import j4_core
    check(not set(IDS)&set([*j4_core.TRAIN,*j4_core.VAL,*j4_core.TEST,*w2.IDS,*w4.IDS,*e4.w3.IDS]),'source overlap')
    check(len(IDS)==48 and len(KEYS)==3,'design')
    check(t['E4']==read(UP/e4.LABEL/'boundary.json')['registry'],'E4 version')
    check(e4_data.LAGS==[0,1,2,5,10,20,40]and e4_data.NFEAT==24 and e4_data.NOUT==14,'ABI')


def priority(r):return (dict(pack=0,test=1,entry=2,summary=3)[r['args'][0]],r['args'])
def admit(r,active,tasks,rows):
    if r['args'][0]=='pack':
        q=read(UP/e4.LABEL/'status.json')
        return all(q['tasks'][k]['stage']in ('done','blocked','error')for k in KEYS)
    return len(active)<int(os.getenv('P14_CPU_WORKERS','6'))


def flatten(models):
    shapes=[(168,),(168,),(96,168),(96,),(96,96),(96,),(14,96),(14,)]
    fields=['center','scale','w0','b0','w1','b1','w2','b2']
    check(len(models)==3,'ensemble')
    values=[]
    for v in models:
        check((v['use']==1).all()and (v['scale']>0).all(),'forecast')
        for name,shape in zip(fields,shapes):
            check(v[name].shape==shape and np.isfinite(v[name]).all(),'head dimensions')
            values.append(v[name].flatten())
    return np.ascontiguousarray(np.concatenate(values),dtype='f8')


def prior():
    models=[];proof=[]
    for seed,k in zip(e4.CFG['seeds'],KEYS):
        a=j2.signed(UP,CFG['E4'],k)
        file=UP/k/'model.npz'
        check(a['digest']==sha(file)and a['mode']=='forecast'and a['seed']==seed and
             a['training_parents']==list(e4.w3.TRAIN),'input')
        proof.append(a['digest'])
        with np.load(file)as z:models.append({k:z[k] for k in z.files})
    weights=flatten(models)
    return weights,models,dict(digests=proof,weights_sha256=hashlib.sha256(weights.tobytes()).hexdigest())


def design(i):
    v=int(np.random.default_rng(CFG['seed']).permutation(48)[i-IDS.start])
    b,h=divmod(v,16);route,l=divmod(h,4)
    return dict(parent=i,speed=CFG['speeds'][b],route=route,layout=w2.CFG['layouts'][l],
                mission=w2.CFG['tasks'][route],frac=float(np.random.default_rng(CFG['seed']+i).uniform(.2,.75)),
                bend=1 if (l+route+b)%2 else -1)


def test_one(env,d,start,m,ref,clock,arm,pack,lib=LIB):
    weights,models,_=pack
    n=len(ref);v=CFG['variants'].index(arm)
    call=ct.CDLL(str(lib)).e5_config;call.restype=None;call.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
    q=np.zeros((n,24))
    call(weights.ctypes.data,v,q.ctypes.data)
    try:
        params=w4.options(d,env,'period',clock,n)
        a,z,e,r,wet=w2.invoke(params,d,start,m,ref)
        diag=d4.read_diagnostic(lib)
    finally:call(None,0,None)
    q=q[:len(z)]
    lifts=w2.measure(a,z,e,r,wet);w4.observe(a,z,e)
    check(np.isfinite(q).all() and (q[:,23]==v).all() and not diag[4],'instrumentation')
    j=np.arange(0,len(z),17)
    features=e4_data.feature(e[:,:12],e[:,224:240],ref[j,0],j)
    prediction=np.mean([e4_data.predict(features.astype('f8'),m)for m in models],0)
    gap=float(np.max(abs(prediction-q[j,:14])))
    check(gap<2.e-5,'compiled agreement')
    def force(f):return float(np.mean((f-e[:,12:16])**2)**.5)
    def speed(s):return float(np.mean(np.sum((s-z[:,19:21])**2,axis=1))**.5)
    a.update(clock=clock,variant=arm,profile=m['name'],key=f"{clock}_{m['name']}_{arm}",
             layout=d['layout'],mission=d['mission'],readout_error=gap,
             sensor_us=np.quantile(q[:,22],[.5,.95,.99,1.]).tolist(),
             raw_velocity=speed(e[:,:2]),new_velocity=speed(q[:,18:20]),
             applied_velocity=speed(q[:,18:20] if v&1 else e[:,:2]),
             raw_force=force(e[:,4:8]),new_force=force(q[:,14:18]),applied_force=force(q[:,14:18] if v&2 else e[:,4:8]),
             position_drift=float(np.linalg.norm(q[-1,20:22])),
             force_clip=int((np.abs(20.*q[:,:4])>30.).sum()),
             speed_clip=int((np.abs(.012*q[:,4:6])>.08).sum()),
             terminal_geom=int(diag[11]),pose_threshold=bool(diag[9]))
    return a,z,e,r,wet,lifts,q


def matrix(out,i):
    weights=prior();check(weights[-1]==s.get(PACK),'frozen')
    a=s.get(entry(i))
    if not a['entered']:return dict(entered=False,rows=[],physical=0,parent=i)
    f=W/entry(i)/'integration.npz'
    check(sha(f)==a['state'],'initial')
    with np.load(f)as src:start=src['q0'],src['state']
    env=w2.sim.environment(LIB)
    d=design(i);r=w2.commands(d,CFG['steps'])
    rows=[]
    for name,clock in itertools.product(CFG['conditions'],CFG['timing']):
        seen={}
        for v in CFG['variants']:
            put(out/'live.json',dict(at=now(),phase=[name,clock,v],completed=len(rows),planned=48))
            a,z,e,ref,wet,lifts,t=test_one(env,d,start,w4.SURFACES[name],r,clock,v,weights)
            if v=='shadow':baseline=z[:,37:49].copy()
            bound=min(len(baseline),len(z))
            diff=np.flatnonzero(np.any(z[:bound,37:49]!=baseline[:bound],axis=1))
            a['first_change']=int(diff[0])if len(diff)else None
            key=a['key'];alias=seen.get(a['ctrl_hash'])
            if alias is None:
                file=out/(key+'-estimate.npz')
                np.savez_compressed(file,prediction=t[:,:22].astype('f4'))
                a.update(saved_as=key,estimate_sha256=sha(file),
                         trajectory_sha256=w2.store_trace(out/(key+'.npz'),z,e,ref,wet,lifts))
                seen[a['ctrl_hash']]=a
            else:
                a.update(saved_as=alias['key'],estimate_sha256=alias['estimate_sha256'],trajectory_sha256=alias['trajectory_sha256'])
            rows.append(a)
    return dict(parent=i,entered=True,assignment=d,rows=rows,physical=len(rows))


def report():
    counts=defaultdict(Counter);missing=[];seen=set()
    for i in IDS:
        a=s.get(entry(i))
        if not a['entered']:missing.append(i);continue
        check(a['state']not in seen,'duplicate');seen.add(a['state'])
        t=s.get(job(i))
        check(t['physical']==48 and t['assignment']==design(i),'panel')
        for r in t['rows']:
            counts[r['variant']+'_'+r['clock']].update(n=1,qualified=r['qualified'],motion=r['success'],
                unverified=r['unverified_lifts'],invalid=not r['numerical_ok'],changed=r['first_change']is not None)
    return dict(groups=counts,missing=missing,formal=False)


def run(out,row,rev):
    mode,*args=row['args'];n=0
    if mode=='pack':obj=prior()[-1]
    elif mode=='entry':
        from .m_run import fresh
        i=args[0];a=fresh(out,i);n=1
        obj=dict(parent=i,entered=a is not None,state=sha(out/'integration.npz')if a else None)
    elif mode=='test':
        obj=matrix(out,args[0]);n=obj['physical']
    else:obj=report()
    put(out/'data.json',obj)
    return dict(status='measured'if obj.get('entered',True)else'no_entry',positions=row['positions'],
                physical=n,digest=sha(out/'data.json'))
