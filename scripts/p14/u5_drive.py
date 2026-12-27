"""U5 coupled packet, excitation, support return and physical action driver."""
from .common import *
from . import j4_core as core,w2,w3_data,h4,d6,z5_policy
from .j4_core import PRE,COUNT,FEATURES,config,hash_array,compare
import ctypes as ct,numpy as np,functools

PLAN=ROOT/'experiments/terrain_memory/p14/u5-protocol.json'
CFG=read(PLAN)
TRAIN,VAL,TEST=[range(*CFG[k])for k in ('train','validation','delivery')]
LIB=ROOT/'work/treeU5v2/w2_trot.so'
ONLINE=ROOT/'work/onlineU5v2/w2_trot.so'


def commands(d,n):
    t=np.arange(n)*.002
    def curve(start,length):
        u=np.clip((t-start)/length,0.,1.)
        return u*u*(3.-2.*u),6*u*(1-u)/length
    v=.18+(d['speed']-.18)*curve(0.,3.2)[0]
    if d['route']in (2,3):
        v*=1.-.55*(curve(3.55,.8)[0]-curve(5.2,.8)[0])
    a,r=curve(3.35,1.04);b,s=curve(5.3,1.04)
    angle=.48*d['bend']if d['route']in (1,3)else 0.
    return np.c_[v,angle*(a-b),angle*(r-s)]


def scene(i):
    block=next(b for b in (TRAIN,VAL,TEST)if i in b or (i==16320 and b==TRAIN))
    rng=np.random.default_rng(CFG['seed']+i)
    j=(i-block.start)%32
    h=int(np.random.default_rng(CFG['seed']+(i-j)*13).permutation(32)[j])
    speed,task=divmod(h,16)
    route,layout=divmod(task,4)
    d=dict(parent=i,route=route,layout=CFG['layouts'][layout],speed=CFG['speeds'][speed],
           mission=CFG['missions'][route],bend=1 if (route+layout+speed+(i-block.start)//32)%2 else -1)
    ref=commands(d,CFG['ticks'])
    x=np.cumsum(ref[:,0]*np.cos(ref[:,1]))*.002
    d['frac']=float((x[1774]+rng.uniform(-.35,.55))/x[-1])
    depth=float(rng.uniform(.006,.025));limit=float(rng.uniform(48.,95.))
    mobility=float(rng.uniform(.0016,.004));slope=float(rng.uniform(0.,1200.))
    friction=float(rng.uniform(.105,.260));change=float(rng.uniform(-.35,.35));scale=float(rng.uniform(.075,.19))
    worlds=[]
    for j,name in enumerate(CFG['ground']):
        vertical=bool(j&2);weak=bool(j&1)
        z=w3_data.cond(name,friction if weak else .5,depth if vertical else 0.,limit if vertical else 10000.,
            mobility if vertical else 0.,slope if vertical else 0.,change if weak else 0.,scale)
        z['profile'][0]=0
        worlds.append(z)
    return d,worlds,ref


def evidence(a,z,e,interval,obs,extra,mode):
    v=extra[:len(z)]
    check(v.shape[1]==24 and np.isfinite(v).all(),'C5 diagnostics')
    active=np.abs(v[:,7])>1.e-12
    burst=v[:,0]==1;balance=v[:,0]==2
    check(not np.any((v[:,0]==0)&active)and np.all(v[active,4]==1),'activation')
    check(np.max(v[:,13:16][:,[0,2]])<=1.e-7,'wrench or torque')
    check(np.all(v[balance&active,9]<v[balance&active,8]),'traction utilization')
    check(np.all((v[burst,7]>=0.)&(v[burst,7]<=.0288*149.17486248+1.e-6)),'pulse bound')
    if np.any(active):
        check(np.all((v[active,7]>=v[active,5]-1.e-8)&(v[active,7]<=v[active,6]+1.e-8)),'feasible segment')
    ic=np.flatnonzero(balance&active)
    ip=np.flatnonzero(burst&active)
    event=a['event'];decision=a['decision']
    if len(ic):
        check(a['selected']in (1,3,5)and decision>=0 and min(ic)>=decision,'post clock')
    if len(ip):
        check(a['pre']==7 and event>=0 and min(ip)>=event and max(ip)<event+3,'pre clock')
    check(a.get('stimulated_ticks',0)<=3 and not burst[(np.arange(len(z))>=event+3)].any(),'no stale pulse')
    loads=d6.totals(interval,z,e)
    measured=d6.event(a,z,e,interval)
    # No world quantities can enter the two decisions. These numbers are derived after the rollout.
    a.update(probe_internal_ticks=len(ip),probe_planned_Ns=float(np.sum(v[burst,7])*.002),
             probe_planned_max_N=float(np.max(v[burst,7],initial=0.)),
             balanced_ticks=len(ic),attempted_ticks=int(balance.sum()),feasible_ticks=int((balance&(v[:,4]==1)).sum()),
             first_adjustment=int(ic[0])if len(ic)else None,first_probe=int(ip[0])if len(ip)else None,
             peak_wrench_change=float(np.max(v[:,13])),peak_pair_torque_change=float(np.max(v[:,14])),
             peak_violation=float(np.max(v[:,15])),rho_saved_s=float(.002*np.sum(v[balance,8]-v[balance,9])),
             point_m=loads['point_m'],loaded15_m=loads['over15_m'],shear_energy_J=loads['negative_work_J'],
             contact_response=measured,observer=mode)
    h4.measures(a,z,e,obs,mode,1)


def rollout(env,start,d,material,r,parameters,hold=0,library=LIB,sensor=2):
    check(library in (LIB,ONLINE)and sensor in (0,1,2,3)and not hold,'U5 ABI')
    y=np.zeros((len(r),32));u=np.zeros((len(r),24));dll=ct.CDLL(str(library))
    h=dll.h4_set;h.argtypes=[ct.c_int,ct.c_void_p];h.restype=None
    g=dll.c5_set;g.argtypes=[ct.c_void_p];g.restype=None
    h(sensor,y.ctypes.data);g(u.ctypes.data)
    try:
        result,interval=d6.record(library,len(r),core.rollout,env,start,d,material,r,parameters,hold,library)
    finally:
        g(None);h(0,None)
    a,z,e=result[:3]
    evidence(a,z,e,interval,y,u,sensor)
    return result
