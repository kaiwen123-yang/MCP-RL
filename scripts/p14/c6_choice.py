"""C6 precommit masks. The locomotion-level protection remains active in all arms."""
from .common import *
from . import u5,u5_drive as drive,z5,z5_policy as policy
from p09.reward import scoped
import ctypes as ct,numpy as np,types,itertools

PLAN=ROOT/'experiments/terrain_memory/p14/c6-protocol.json'
CFG=read(PLAN)
NEW=range(*CFG['parent_range'])
LIB=ROOT/'work/timeC6/w2_trot.so'
LEVELS=CFG['priorities']


def revise(old,kind):
    """Numerical check of pre-commit logic from the original feedback alone."""
    check(old.shape==(6,8)and np.isfinite(old).all()and kind in [0,1,2],'precommit')
    v=old.copy()
    if kind==0:return v
    v[0,6]=1.
    if kind==1:return v
    ready=(v[:,0]<=.22)&(v[:,1]<=.25)&(v[:,2]>=.10)
    reserve=(v[:,3]<=.22)&(v[:,4]<=.25)
    fallback=reserve&~ready
    v[fallback&(v[:,5]>=-.005),6]=1.
    # Reprice only the original two non-delayed timings, without a new learned coefficient.
    change=fallback & (np.arange(6)<4)
    row=v[change]
    v[change,7]-=.6*(row[:,0]-row[:,3]+.16*np.clip((.18-row[:,2])/.18,0.,1.))
    return v


def effective(v):
    indices=np.flatnonzero(v[:,6]>.5)
    return tuple(map(int,indices))or (0,)


def configs(learned):
    choices={'origin':('fixed',0,0,0,0,0)}
    if learned:
        bases=[('multi','multi',-1),('direct','direct',-1),('multi_p0','multi',0),('multi_p2','multi',2)]
    else:
        choices.update(normal_fixed=('fixed',1,0,0,0,0),traction_fixed=('fixed',2,0,0,0,0))
        bases=[('natural','rule',0),('traction','rule',2)]
    for label,who,prior in bases:
        if not learned or prior==-1:choices[label+'_raw']=(who,prior,-1,0,0,0)
        for j,k in enumerate(LEVELS):
            for mode,option in [(1,'screen'),(2,'return')]:
                choices[label+'_'+k+'_'+option]=(who,prior,-1,0,mode,j)
    return choices


def params(models,setting):
    base=policy.parameters(models,setting[:5])
    return np.ascontiguousarray(np.r_[base,setting[-1]],dtype='f8')


def verify_actor(row,trace,models,setting):
    check(trace.shape==(320,)and row['filter']==LEVELS[setting[-1]],'menu identity')
    policy.verify_actor(row,trace[:272],models,setting[:5])


def mission(i):
    if i in NEW:
        return scoped(drive.scene,TRAIN=NEW)(i)
    return drive.scene(i)


run_c6=scoped(drive.rollout,ONLINE=LIB)


def rollout(env,start,d,world,r,par,library=LIB):
    check(library==LIB,'C6 library')
    kind=int(par[-1])
    c=ct.CDLL(str(LIB)).c6_set;c.argtypes=[ct.c_int,ct.c_void_p];c.restype=None
    original=np.zeros((6,8))
    c(kind,original.ctypes.data)
    try:
        a,z,e,ref,wet,lifts,v,y=run_c6(env,start,d,world,r,par[:-1],library=LIB)
    finally:c(0,None)
    a.update(filter=LEVELS[kind],new_options=0,protected_restore=False,conditional_additions=0)
    if a['consumed']>=0:
        fresh=v[200:248].reshape(6,8)
        check(np.allclose(revise(original,kind),fresh,atol=1e-10,rtol=0.),'runtime parity')
        options=[set(effective(revise(original,k)))for k in range(3)]
        check(options[0]<=options[1]<=options[2],'monotone menu')
        check(set(effective(fresh))==options[kind],'runtime mask')
        a.update(old_allowed=sorted(options[0]),allowed=sorted(options[kind]),
            new_options=len(options[kind]-options[0]),protected_restore=bool(0 in options[kind]-options[0]),
            conditional_additions=len(options[kind]-options[1])if kind==2 else 0)
    return a,z,e,ref,wet,lifts,np.r_[v,original.flatten()],y


control=types.SimpleNamespace(scene=mission,rollout=rollout,compare=drive.compare,hash_array=drive.hash_array)
actor=types.SimpleNamespace(variants=configs,parameters=params,verify_actor=verify_actor,LIB=LIB)
physical=scoped(z5.matrix,c=control,policy=actor)


def comparators(learned):
    bases=['multi','direct','multi_p0','multi_p2']if learned else ['natural','traction']
    for label in bases:
        for f in LEVELS:yield label+'_'+f+'_return',label+'_'+f+'_screen'
        for k in ['screen','return']:
            for a,b in [('retain','old'),('conditional','retain'),('conditional','old')]:
                yield label+'_'+a+'_'+k,label+'_'+b+'_'+k
        if label+'_raw' in configs(learned):
            for arm in ('old_screen','old_return','conditional_screen','conditional_return'):
                yield label+'_'+arm,label+'_raw'
    if not learned:
        yield 'natural_conditional_return','origin'
        yield 'traction_conditional_return','traction_fixed'
    else:
        for kind in ('old','conditional'):
            for status in ('screen','return'):yield 'multi_'+kind+'_'+status,'direct_'+kind+'_'+status


def pair(a,b,u,v):
    same_scores=a['variant'].split('_')[0]==b['variant'].split('_')[0] # diagnostic only
    overlap=min(len(u),len(v))
    ix=np.flatnonzero((u[:overlap]!=v[:overlap]).any(1))
    first=int(ix[0])if len(ix)else None
    nominal=not any(t['probe_miss']or t['post_miss']for t in (a,b))
    check(first is not None or len(u)==len(v),'uncommanded termination')
    available=a['consumed']>=0 and b['consumed']>=0
    timed_ok=bool(a['policy_time_ok']and b['policy_time_ok'])
    marks=[t['first_unloading']for t in (a,b)if t['first_unloading']>=0]
    time=min(marks) if marks else None
    if nominal and same_scores:
        check(a['pre']==b['pre']and a['before_decision']==b['before_decision']and
              a['consumed']==b['consumed'],'matched actor prefix')
        check(first is None or (available and first>=a['consumed']),'effect before choice')
    return dict(arm=a['variant'],reference=b['variant'],same_family=same_scores,nominal=nominal,
            legal=available,matching_pre=bool(a['before_decision']==b['before_decision']),
            policy_time_ok=timed_ok,first_action=first,earliest_lift=time,
            changed=first is not None,earlier=bool(first is not None and time is not None and first<time and timed_ok),
            at_lift=bool(first is not None and first==time and timed_ok),gain=a['qualified']and not b['qualified'],
            damage=b['qualified']and not a['qualified'],utility_difference=a['utility']-b['utility'])


def matrix(dest,i,h,start,params,learned):
    one=physical(dest,i,h,start,params,learned)
    rows={t['variant']:t for t in one['rows']}
    check(list(rows)==list(configs(learned)),'comparison arms')
    with np.load(dest/'trace.npz')as f:trace=f['actor']
    saved={}
    for key,t in rows.items():
        fn=t['saved_as']
        if fn not in saved:
            with np.load(dest/(fn+'.npz'))as x:saved[fn]=x['command']
    checks=[]
    for a,b in comparators(learned):
        s,t=rows[a],rows[b]
        receipt=pair(s,t,saved[s['saved_as']],saved[t['saved_as']])
        if receipt['nominal']and receipt['same_family']and receipt['legal']:
            one_trace=trace[s['actor_trace']];two_trace=trace[t['actor_trace']]
            check(np.array_equal(one_trace[:199],two_trace[:199])and
                  np.array_equal(one_trace[272:],two_trace[272:]),'same original feedback')
            if not a.endswith('_fixed') and not b.endswith('_fixed'):
                check(np.array_equal(one_trace[256:262],two_trace[256:262]),'same actor values')
        checks.append(receipt)
    one['comparisons']=checks
    return one
