"""R9 paired motion. The model/direction labels are experimental metadata only."""
from .common import *
from . import q8_motion as q,q8,continuation as ct
from p09.reward import scoped
from pathlib import Path
import numpy as np,ctypes,copy
from functools import lru_cache

plant=q.plant
w2=q.w2
PLAN=ROOT/'experiments/terrain_memory/p14/r9-protocol.json'
LIB=ROOT/'work/motionR9/w2_trot.so'
CFG=read(PLAN)
BLOCKS={tag:range(*n) for tag,n in CFG['blocks'].items()}
TRAIN=BLOCKS['tree']
VAL=BLOCKS['validation']
ORIGIN=CFG['donor']
UP=ct.root(ORIGIN)
MAIN=('joint','retain')
SHARED=('mirror','clock','rescue')
STUDIES=('mirror','clock','rescue','probe',*MAIN)
DYN=('original','friction','mirrored','symmetric')

def oldpack():
    f=UP/q8.FREEZE/'q8-policy.npz'
    info=ct.verified(ORIGIN,'P14Q8',q8.FREEZE)
    check(info['weights']==sha(f)==CFG['policy']and info['enabled'],'Q8 policy identity')
    with np.load(f)as weights:return dict(q.oldpack(),**dict(weights))

def role(i):return next(k for k,r in BLOCKS.items()if i in r)
def cells(tag):
    if tag in ('mirror','clock'):return range(4)
    if tag=='rescue':return range(2)
    return (None,)
def worlds(tag):
    # All variants within one panel share the same plant.
    if tag=='mirror':
        return [(k,l,h)for k in DYN for l,h in [('bare',0),('tile_0.36',0),('tile_0.36',3),('lane_1.1',0),('lane_1.1',3)]]
    if tag=='joint':return [('original',None,h) for _ in range(2) for h in range(4)]
    ids=(0,3)if tag in ('clock','rescue')else (0,1)if tag=='probe'else range(4)
    return [('original',None,h)for h in ids]
def trigger(i):
    tag=role(i)
    if tag not in ('tree','validation'):return 0.
    n=i-BLOCKS[tag].start
    return CFG['risk_windows'][(n//4+3*(n%4)+n//32)%8]
def mission(i,long=True,cell=None,layout=None):
    tag=role(i);n=i-BLOCKS[tag].start
    assert long==(tag!='probe')
    d,b,_=scoped(plant.drive.scene,TRAIN=BLOCKS[tag],VAL=(),TEST=())(i)
    turn=1 if n%4>=2 else -1;phase=n%2;route=1;speed=.9
    if tag in ('mirror','clock'):
        turn=-1 if cell<2 else 1;phase=cell%2
    elif tag in ('rescue','joint'):turn=2*cell-1
    elif tag in ('tree','validation'):
        # 5 out of 8 groups target turning, crossed with both legs/directions.
        route=(1,0,1,3,1,2,1,1)[(n//4)%8]
    elif tag=='retain':
        route=n%4;turn=1 if (n//4+n%4)%2 else -1;phase=(n//8+n%4)%2
        speed=.5 if n<16 else 1.2 if n>=144 else .9
    elif tag=='probe':
        family=n//12
        b=[b[0],b[(1,2,3,3)[family]]]
        # Delayed reveal is a null control for the current packet, not for the whole route.
        d.update(family=family,delay=6 if family==3 else 0)
    if layout=='bare':
        b=[dict(w2.MATERIAL['plain'])]
        # Disable both strips. Keep the same empty reference length for the logger.
    layout=layout or ('tile_0.36' if (n//4+n//8+n//16+n%2)%2 else 'lane_1.1')
    if tag=='probe':layout='lane_1.1'
    d.update(parent=i,speed=speed,route=route,bend=turn,phase=phase,cell=cell if cell is not None else -1,
             mission=plant.drive.CFG['missions'][route],layout='lane_1.1' if layout=='bare'else layout,bare=layout=='bare')
    r=plant.drive.commands(d,6000 if long else 3600)
    span=np.cumsum(.002*r[:,0]*np.cos(r[:,1]))
    d['frac']=float((span[1774]+np.random.default_rng(931201+i).uniform(-.14,.20))/span[-1])
    return d,b,r

def dynamics(env,which):
    """Mutate only a newly constructed MuJoCo model. No training in counterfactual plants."""
    import mujoco as mj
    m=env[0]
    if which=='original':return env
    for name in ('frictionloss','armature','damping'):
        if which=='friction'and name!='frictionloss':continue
        v=getattr(m,'dof_'+name)[6:].reshape(4,3)
        rev=v[[1,0,3,2]].copy()
        v[:]=(v+rev)/2 if which=='symmetric'else rev
    if which in ('mirrored','symmetric'):
        if which=='mirrored':m.body_iquat[1,[1,3]]*=-1
        else:
            # Average the inertia tensor with its sagittal reflection. For this
            # plant the mirrored principal-axis rotation is near identity.
            u=m.body_iquat[1].copy();r=np.empty(9);mj.mju_quat2Mat(r,u)
            r=r.reshape(3,3);I=r@np.diag(m.body_inertia[1])@r.T
            S=np.diag([1.,-1.,1.]);v,R=np.linalg.eigh(.5*(I+S@I@S))
            if np.linalg.det(R)<0:R[:,0]*=-1
            m.body_inertia[1]=v
            mj.mju_mat2Quat(m.body_iquat[1],np.ascontiguousarray(R.ravel()))
    mj.mj_setConst(m,mj.MjData(m))
    return env

def design(tag,enabled=True):
    base=q.design('long',True,True)
    out={}
    def add(name,spec,mode=0,late=0):
        rule,setting=spec
        out[name]=(rule,(*setting,mode,late))
    if tag in ('tree','validation'):
        for name,(rule,s)in plant.configs('tree').items():
            add(name,(rule,(*s,0,0,0,'')),2)
    elif tag=='mirror':
        for name in ('rule','no_handover'):add(name,base[name])
    elif tag=='clock':
        for k,s in q.design('clock',True).items():
            if k.endswith(('_force','_dwell')):add(k,s)
    elif tag=='rescue':
        add('keep',base['no_handover'])
        for j,name in enumerate(CFG['actions'][1:],1):
            for late in (0,1):
                add(name+('_return' if late else '_prepare'),base['no_handover'],10+j,late)
    elif tag=='probe':
        # Freeze the older matched packet heads for the exogenous information test.
        for name,spec in q.design('probe',False).items():
            if name.startswith(('fixed_','packet_')):add(name,spec)
    else:
        for name in ('P8_later','rule','Q8','no_handover','DN_base'):add(name,base[name])
        if enabled:
            for meth,actor in [('B','r_world'),('D','r_direct')]:
                for a in (0,1):
                    for c in (0,1):
                        name='R9_'+meth+('A' if a else 'N')+('_guard' if c else '_open')
                        # The A-off actor receives passive observations. The C-off
                        # actor still has the original C6 permissions and all lift guards.
                        add(name,((actor,-1 if a else 0,-1,0,1),
                            ('blend','force',13+16*a,0,2*a,8,'rnet' if a else '')),1+c)
            for name,actor,gate in [('R9_post0','r_hold','rnet'),('R9_uncorrected','r_uncorr','rnet'),
                                    ('R9_no_price_gate','r_world',''),('R9_prior','r_base','rnet')]:
                add(name,((actor,-1,-1,0,1),('blend','force',13+16*int(bool(gate)),0,2*int(bool(gate)),8,gate)),2)
        else:
            # Training was skipped: only genuinely new, frozen diagnostic contrasts.
            for j,k in enumerate(CFG['actions'][1:],1):
                add('fallback_'+k,base['no_handover'],10+j)
    check(len(out)==len(set(out.values())),'duplicate controller')
    return out

def pairs(tag,enabled):
    if tag=='probe':
        return [(f'packet_{j}_0',f'packet_{j}_1','visible')for j in range(3)]+[
          (f'fixed_{j}','fixed_0','probe')for j in (1,2)]
    if tag=='clock':return []
    names=design(tag,enabled)
    key={'mirror':'no_handover','rescue':'keep'}.get(tag,'R9_BA_guard'if enabled else 'no_handover')
    return [(k,key,'combined')for k in names if k!=key]

base_case=scoped(q.old.run_case,LIB=LIB,skip=lambda _:0)
prior_case=scoped(q.run_case,LIB=LIB,base_case=base_case,trigger=trigger,CFG=CFG)

def audit_support(result,loads,trajectory):
    """Post-rollout identity and timing only. No event/controller reads this record."""
    n=len(loads)
    with np.load(trajectory)as f:
        raw=f['margin'];truth=f['eligible']
    starts=np.flatnonzero(raw[:,10]>0)
    close=bool(result['stop']=='joint_range'and 5.30<=n*.002<=6.34)
    result.update(return_limit=close,return_missing=False,rl_zero=False,rr_zero=False,
                  return_brief=False)
    if not len(starts):return
    start=int(starts[-1]);other=1-int(raw[start,0]);foot=[other,3-other]
    intervals=loads[start+1:,foot]
    due=np.flatnonzero(raw[start+1:,5]>=-1.e-8)
    ready=np.flatnonzero(truth[start+1:,other])
    maxima=intervals.max(0)if len(intervals)else [None,None]
    result['last_support']=dict(lift=start,feet=foot,
        first_ready=(start+1+int(ready[0]))if len(ready)else None,
        due=(start+1+int(due[0]))if len(due)else None,
        peak_N=[float(v)if v is not None else None for v in maxima],
        remaining_ticks=n-start-1,ready_samples=len(ready))
    if not close:return
    missing=bool(len(due)and not len(ready))
    result.update(return_missing=missing,return_brief=bool(len(due)and len(ready)),
        rl_zero=bool(missing and foot[1]==2 and maxima[1]==0.),
        rr_zero=bool(missing and foot[1]==3 and maxima[1]==0.))

def run_case(env,start,d,world,r,models,rule,setting,long,folder,name):
    mode,late=setting[-2:];lib=ctypes.CDLL(str(LIB))
    buf=np.zeros((len(r),30))
    plant.configure(lib,'r9_set','iip',mode,late,buf)
    plant.configure(lib,'r9_world_set','ii',d.get('delay',-1),int(d['bare']))
    try:
        a,arr,x,c,y=prior_case(env,start,d,world,r,models,rule,setting[:-2],long,folder,name)
    finally:
        plant.configure(lib,'r9_set','iip',0,0,None)
        plant.configure(lib,'r9_world_set','ii',-1,0)
    z,e,_,wet,lifts=arr
    v=buf[:len(z)]
    check(np.isfinite(v).all()and (v[:,10]<=.01400001).all()and (v[:,11]<=.01200001).all()
        and (v[:,12]<=.0090001).all()and (v[:,21]<=v[:,20]).all(),'bounded R9 actions')
    if not mode:check(not v.any(),'zero intervention')
    if name=='R9_post0':check(all(e['selected']in(-1,0) for e in a['events8']),'protected comparator')
    if d['bare']:check(not wet[:,:8].any(),'blank patch')
    effect=(np.abs(v[:,10:15]).sum(1)+np.abs(v[:,28:30]).sum(1))>1.e-10
    ix=np.flatnonzero(effect)
    if len(ix):check(a['decision']>=0 and ix[0]>=a['decision'],'pre-commit contamination')
    check(not np.any((v[:,10:12]!=0)&(z[:,74:75]==0)),'swing only at lift')
    file=folder/(name+'-r9.npz')
    np.savez_compressed(file,prep=v.astype('f4'))
    a.update(r9_trace=sha(file),r9_mode=mode,late=late,r9_first=int(ix[0])if len(ix)else -1,
             r9_ticks=int(effect.sum()),r9_adjusted=bool(len(ix)),r9_drops=int((v[:,20]-v[:,21]).sum()),
             r9_signal=[int((v[:,k]>0).sum())for k in (10,11,12,13,14,28)],
             r9_min_margin=float(v[:,6].min())if mode else None,
             r9_event_margin=[float(v[int(j['decision']),19]) if j['decision']>=0 and mode in (1,2) else None for j in a['events8']])
    if mode in (1,2):
        for j,row in zip(a['events8'],x):
            if j['consumed']>=0:
                options=row[200:248].reshape(6,8)[:,6]
                check(np.array_equal(v[j['decision'],22:28],options)and options[0]==1.,'mask parity')
    audit_support(a,e[:,12:16],folder/(name+'-q8.npz'))
    return a,arr,x,c,y

def branches(dst,i,h,start):
    return scoped(q.old.branches,LIB=LIB,mission=mission,route=role,design=design,run_case=run_case,
                  skip=lambda _:0)(dst,i,h,start)
def panel(dst,i,cell,group,start,models,enabled):
    which,layout,h=worlds(role(i))[group]
    tag=role(i);long=tag!='probe'
    if tag=='joint':cell=group//4
    specs=design(tag,enabled)
    labels={s:k for k,s in specs.items()}
    def execute(env,st,d,w,r,pack,rule,setting,repeat):
        if not getattr(env[1],'r9_ready',False):
            dynamics(env,which);env[1].r9_ready=True
        return run_case(env,st,d,w,r,pack,rule,setting,repeat,dst,labels[(rule,setting)])
    fn=scoped(plant.panel,LIB=LIB,mission=lambda i,long,stress:mission(i,long,cell,layout),run=execute,
              configs=lambda *_:specs,pairs=lambda *_:pairs(tag,enabled))
    g=fn(dst,i,h,start,'route'if long else 'online',models,True)
    g.update(dynamics=which,layout=layout or g['mission']['layout'],slot=group)
    return g
