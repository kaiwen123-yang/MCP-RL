"""M8 factorial development comparison. This build never changes the R8 controllers."""
from .common import *
from . import j8_plant as base,j4_core as core
from p09.reward import scoped
import ctypes as ct,numpy as np

LIB=ROOT/'work/motionM8/w2_trot.so'
SINGLE=range(16800,16864)
MULTI=range(16864,16896)
raw_mission=scoped(base.mission,TRAIN=SINGLE,VALID=(),TEST=(),BASELINE=(),LONG=MULTI)
def mission(i,long=False,stress=False):
    # Three technically censored engineering entries stay in M8, with all
    # their original artifacts. Preserve their assigned cells on fresh starts.
    k={16896:16800,16897:16832,16898:16864}.get(i,i)
    d,w,r=raw_mission(k,long,stress)
    return dict(d,parent=i),w,r
original=scoped(base.run,LIB=LIB)

def combine(m):
    # Concatenating equal-sized ensembles and rescaling just the linear heads
    # yields the exact desired convex sum for each raw program score.
    result=dict(m)
    for slot,d,n in [('pre_',100,3),('post_',199,6)]:
        def mixture(a,b,alpha):
            x,y=m[slot+a].copy(),m[slot+b].copy()
            check(x.shape==y.shape and len(x)==6,'paired ensemble')
            tail=(core.HIDDEN+1)*n;x[:,-tail:]*=2*(1-alpha);y[:,-tail:]*=2*alpha
            return np.concatenate([x,y])
        result[slot+'mix']=mixture('short','late',.25)
        for tag in ['direct','short','late','ips']:
            result[slot+'match'+tag]=mixture(tag,tag,.5)
    return result

def allow(x):
    desired=x[96]*np.array([np.cos(x[97]),np.sin(x[97])])
    for offset in (0,48):
        y=x[offset:offset+48]
        if np.linalg.norm(y[:2]-desired)>.075 or np.any((y[4:8]>15)&(y[39:43]>.12)):return True
    return False

def run(env,start,d,world,r,model,rule,settings,long):
    clock,sensor,bits=settings;ctrl=bits>>4
    z=np.zeros((len(r),7));lib=ct.CDLL(str(LIB))
    base.configure(lib,'m8_set','ip',ctrl,z)
    try:
        a,arr,x,c,y=original(env,start,d,world,r,model,rule,(clock,sensor,bits&15),long)
    finally:base.configure(lib,'m8_set','ip',0,None)
    for row in x:
        if row[248]>0:
            held=bool(ctrl&1 and not allow(row))
            check(held==bool(row[263]),'same pre-history test')
            check(row[250]==(0 if held or row[270]else row[269]),'issued probe')
    force=np.linalg.norm(z[:,3:5],axis=1)
    shift=np.linalg.norm(z[:,5:7],axis=1)
    check(np.isfinite(z).all()and force.max()<=.65+1e-10 and shift.max()<=.022+1e-10,'bounded correction')
    check((ctrl&2 or not np.any(force))and(ctrl&4 or not np.any(shift)),'ablation')
    check(not np.any(shift[:a['ticks']][arr[0][:,74]==0]),'swing timing')
    a.update(intervention=ctrl,probe_vetoes=int(np.sum(x[:,263])),probe_requested=int(np.sum(x[:,269]>0)),
             peak_delta_accel=float(force.max()),peak_delta_step=float(shift.max()),
             corrected_goals=int(np.sum(shift>1e-9)),corrected_ticks=int(np.sum(force>1.e-9)),
             proposed_delta=[[int(t),*map(float,z[t])]for t in np.flatnonzero((force>1e-9)|(shift>1e-9))])
    return a,arr,x,c,y

def design(learned,long):
    arms={}
    def add(name,method,pre=-1,screen=1,adaptive=False,body=0,blind=0,single=False):
        flags=9+4*int(long and not single)+16*int(adaptive)+32*body
        arms[name]=((method,pre,-1,blind,screen),('blend','force',flags))
    if learned:
        for name,method in [('mix','mix'),('value','matchdirect')]:
            for action,pre in [('natural',0),('adaptive',-1)]:
                for suffix,body in [('screen',0),('recover',3)]:
                    add(name+'_'+action+'_'+suffix,method,pre,adaptive=pre<0,body=body)
        for name in ('short','late','ips'):
            add(name,'match'+name,adaptive=True,body=3)
        add('raw_probe','mix',body=3)
        add('body','mix',adaptive=True,body=1)
        add('landing','mix',adaptive=True,body=2)
        add('rerank','mix',screen=2,adaptive=True)
        if long:add('single','mix',adaptive=True,body=3,single=True)
        for label,j in [('passive',0),('active',2)]:
            for blind in (0,1):
                add(label+str(blind),'blind' if blind else 'visible',j,screen=0,adaptive=bool(j),blind=blind)
    else:
        for mode,pre in [('natural',0),('normal',1),('traction',2),('adaptive',2)]:
            for tag,act in [('screen',0),('recover',3)]:
                add(mode+'_'+tag,'rule',pre,adaptive=mode=='adaptive',body=act)
        add('body','rule',0,body=1);add('landing','rule',0,body=2)
        for name,j in [('passive',0),('active',2)]:
            for blind in (0,1):add(name+str(blind),'rule',j,screen=0,adaptive=bool(j),blind=blind)
    return arms

def comparisons(learned,long):
    arms=design(learned,long)
    for a in arms:
        if a.endswith('_recover'):
            yield a,a[:-7]+'screen','return'
    root='mix_adaptive_'if learned else 'natural_'
    for arm in ('body','landing'):yield arm,root+'screen','return'
    for mode in ('passive','active'):yield mode+'0',mode+'1','visible'
    for b in (0,1):yield 'active'+str(b),'passive'+str(b),'probe'
    if learned:
        for arm in ('short','late','ips','value_adaptive_recover','raw_probe','mix_natural_recover','rerank'):
            yield root+'recover',arm,'combined'
        if long:yield root+'recover','single','repeat'
    else:
        yield 'adaptive_recover','traction_recover','probe'
        yield 'adaptive_recover','natural_recover','combined'

def panel(out,i,h,start,models,learned):
    long=i in MULTI
    task=scoped(base.panel,LIB=LIB,mission=mission,run=run,
        configs=lambda stage,flag:design(flag,long),pairs=lambda stage,flag:comparisons(flag,long))
    return task(out,i,h,start,'route' if long else 'online',models,learned)
