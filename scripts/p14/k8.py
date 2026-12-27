"""A retrospective sensor-only check. Start from exactly the drifted state before switching the update."""
from .common import *
from . import k5, k5_replay as k, k6, k7, observer_bound as donor,s
from p09.reward import scoped
import numpy as np, ctypes as ct, hashlib

PLAN=ROOT/'experiments/terrain_memory/p14/k8-protocol.json';REG=PLAN.with_name('k8.json')
LABEL='P14K8';PREFIX='P04-dev-PX14K8-';D=W/LABEL;GPU=False
CFG=read(PLAN);SCOPE=CFG['scope'];LIB=ROOT/'work/measuredK8/k8_readout.so'
IDS=CFG['triggered'];END=PREFIX+'summary'
replay=scoped(k.estimate,LIB=LIB)
LEVELS=(.025,.05,.10)


def job(i):return PREFIX+'record-'+str(i)
def build():
    r={}
    for i in IDS:add(r,job(i),'report',['switch',i],0,ram=4,disk=2)
    add(r,END,'summary',['summary'],0,list(r),ram=2,disk=1)
    return r
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),original=k5.binding(),K7=CFG['K7'],lib=sha(LIB),
                observer=sha(ROOT/'scripts/p14/k7_pair.hpp'),K6_registry=sha(k6.REG))
def verify(t):check(t==dict(t,**binding()),'K8 identity')


def inherited(v):
    r,=[q for q in v['sensors']if q['phase_ns']==0 and q['case']=='as_recorded'and q['method']=='force_only']
    return r


def await_inputs(t):
    from .motion_export import SOURCES
    check(all(CFG[tag]==SOURCES[tag.lower()]for tag in ['K5','K6','K7']),'donor')
    q=read(BASE/('MCP-RL-p04-'+CFG['K7'][:12])/'work/p04/P14K7/boundary.json')
    check(q['observer']==t['observer']and q['original']==t['original']and q['source']==t['K7'],'same update and record')
    check(CFG['population']==k5.IDS and [i for i in k5.IDS if
         inherited(donor.external(i))['first_abs_vz_above_1_s'] is not None]==IDS,'all and only observed passages')


def priority(r):return r['args']
def admit(row,active,tasks,rows):return not active


def switch(x,mode,delay,base=None):
    n=len(x)
    dll=ct.CDLL(str(LIB));trace=np.zeros((n,24));evidence=np.zeros(8)
    setup=dll.k8_setup;start=dll.k7_set
    setup.argtypes=[ct.c_int,ct.c_int,ct.c_void_p];setup.restype=None
    start.argtypes=[ct.c_int,ct.c_void_p];start.restype=None
    start(0,trace.ctypes.data);setup(mode,delay,evidence.ctypes.data)
    try:y=replay(x,4)
    finally:setup(0,0,None);start(0,None)
    if base is None:base=y
    event=np.flatnonzero(abs(base[:,2])>1.)
    j=int(event[0])if len(event)else -1
    enabled=j+1+delay if j>=0 and j+1+delay<n else -1
    check(evidence[0]==j and evidence[1]==enabled,'causal trigger')
    a=enabled if enabled>=0 else n
    check(np.array_equal(y[:a],base[:a])and np.all(trace[:a,22]==0.),'pre-activation identity')
    check(np.array_equal(y[:,3:7],base[:,3:7]) and np.array_equal(y[:,8:11],base[:,8:11]),'force and acceleration unchanged')
    jump=0.
    if enabled>=0:
        check(np.array_equal(evidence[2:5],base[a-1,:3]),'same pre-switch velocity')
        if mode in (0,1,3):check(np.array_equal(evidence[2:5],evidence[5:]),'no state reset')
        if mode==7:check((evidence[5:]==0.).all(),'single zero reset')
        if mode==8:
            h=k.weighted(base[a-1:a,23:35].reshape(1,4,3),np.maximum(x[a-1:a,26:36:3]-2.,0.))[0]
            check(np.allclose(h,evidence[5:],atol=1.e-12,rtol=0.),'causal knee-only reset')
        jump=float(np.linalg.norm(evidence[5:]-evidence[2:5]))
        check(np.all(trace[a:,22]==(mode if mode in [1,3]else 0)),'permanent vs single')
    peak=float(np.abs(trace[1:,9:12]).max())
    check(peak<.0063000001,'per-step cap')
    return y,dict(first=j,activation=enabled,wait_ticks=delay,reset_mps=jump,
       before=evidence[2:5].tolist(),after=evidence[5:].tolist(),kine_cap=peak,
       suffix_peak_vz=float(abs(y[a:,2]).max())if a<n else None,terminal_v=y[-1,:3].tolist(),
       prefix_sha=hashlib.sha256(y[:a].tobytes()).hexdigest())


def score(starts,errors,active,threshold):
    check(len(starts)==len(errors)and np.isfinite(errors).all()and (np.diff(starts)>=100).all(),'observations')
    ok=starts>=active
    t=starts[ok];err=errors[ok];n=len(t)
    if not n:return dict(valid_windows=0,good_windows=0,consecutive_sets=0,first_confirm_s=None,rmse=None)
    good=err<=threshold
    candidates=np.flatnonzero(t[4:]-t[:-4]==400)if n>=5 else np.array([],dtype=int)
    passed=[i for i in candidates if good[i:i+5].all()]
    end=passed[0]+4 if passed else -1
    later=good[end+1:]if end>=0 else []
    late=err[t>=active+2500]
    return dict(valid_windows=n,good_windows=int(good.sum()),consecutive_sets=len(candidates),
        first_confirm_s=float((t[end]+100-active)*.002)if end>=0 else None,
        later_valid=len(later)if end>=0 else None,later_over=int(len(later)-sum(later))if end>=0 else None,
        rmse=float(np.sqrt(np.mean(err**2))),late_windows=len(late),
        late_rmse=float(np.sqrt(np.mean(late**2)))if len(late)else None,
        max_error=float(err.max()),last_valid_s=float((t[-1]+100-active)*.002))


def analyze(bag,i,prior,out):
    clock,x,*_=k.sample(bag[1:])
    source=next(r for r in prior['timing']if not r['phase_ns'])
    check(hashlib.sha256(x.tobytes()).hexdigest()==source['sensor_digest'],'same causal input')
    original=k.estimate(x,4)
    base=inherited(prior)
    check(base['terminal_v']==original[-1,:3].tolist(),'prior posterior')
    j=round(base['first_abs_vz_above_1_s']/.002)
    check(abs(original[j,2])>1. and np.all(abs(original[:j,2])<=1.),'first passage')
    with np.load(k6.UP/k5.job(i)/'windows.npz')as h:obs=h['w100_observed'];reference=h['w100_force_only']
    check(prior['windows']==sha(k6.UP/k5.job(i)/'windows.npz'),'reference')
    records=[];details=[];payload={}
    for d in CFG['delays']:
        active=j+d+1;check(active<len(x),'switch time')
        vel={'baseline':original[:,:3]}
        for name,mode in CFG['modes'].items():
            if mode==0:continue
            put(out/'live.json',dict(at=now(),record=i,method=name,wait=d))
            q,info=switch(x,mode,d,original)
            vel[name]=q[:,:3].copy()
            details.append(dict(method=name,**info))
            del q
        rows,independent=k.outcomes(clock,x,vel,bag[0],100,'as_recorded',0)
        check(np.array_equal(independent['observed'],obs)and np.array_equal(independent['baseline'],reference),
              'original reference and output')
        for name in CFG['modes']:
            w=independent[name]
            e=np.sqrt(np.sum((w[:,1:3]-obs[:,2:4])**2,axis=1)+w[:,3]**2)
            for bound in LEVELS:
                records.append(dict(method=name,wait_ticks=d,bound=bound,
                                    **score(obs[:,0],e,active,bound)))
            if name!='baseline':payload[f'from{d}_'+name]=w[obs[:,0]>=active]
    check(len(records)==30 and len(details)==8,'coverage')
    z=out/'switch.npz';np.savez_compressed(z,**payload)
    return dict(details=details,scores=records,first=j,source_windows=prior['windows'],trace=sha(z))


def evaluate(i,out):
    q=donor.external(i)
    result=k.go.read_trial(k.g2.RAW,i,out,handler=lambda bag:analyze(bag,i,q,out))
    check(q['path']==result['path']and q['crc32']==result['crc32'],'same dataset')
    return dict(record=i,role='post hoc trigger subgroup',**result)


def combine(all_rows):
    check([r['record']for r in all_rows]==IDS,'all previously observed passages')
    rows=[]
    for lag in CFG['delays']:
        for name in CFG['modes']:
            for level in LEVELS:
                vals={u['record']:r for u in all_rows for r in u['scores']if
                        r['wait_ticks']==lag and r['method']==name and r['bound']==level}
                check(sorted(vals)==IDS,'denominator')
                qualified=[r['first_confirm_s'] for r in vals.values()if r['first_confirm_s']is not None]
                valid=[r for r in vals.values()if r['valid_windows']>0]
                late=[r['late_rmse']for r in valid if r.get('late_rmse')is not None]
                rows.append(dict(method=name,wait_ticks=lag,bound=level,attempts=len(vals),eligible=len(valid),
                  confirms=len(qualified),continuous_coverage=sum(r['consecutive_sets']>0 for r in valid),
                  confirmed_median_s=float(np.median(qualified))if qualified else None,
                  average_rmse=float(np.mean([r['rmse']for r in valid]))if valid else None,
                  valid_late=len(late),average_late_rmse=float(np.mean(late))if late else None))
    return dict(records=IDS,untriggered=[v for v in k5.IDS if v not in IDS],
           groups=rows,formal=False,hardware_run=False,credit=CFG['credit'])


def run(out,row,rev):
    obj=evaluate(row['args'][1],out)if row['kind']=='report'else combine([s.get(job(i))for i in IDS])
    put(out/'data.json',obj)
    return dict(positions=0,physical=0,status='measured',digest=sha(out/'data.json'))
