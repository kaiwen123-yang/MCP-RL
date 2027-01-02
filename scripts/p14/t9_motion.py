"""T9: matched plant, time, traction, probing, branch and multi-event trials."""
from .common import *
from . import r9_motion as prev, r9, continuation as ct, q8_motion as q
from p09.reward import scoped
from functools import lru_cache
import ctypes,numpy as np
plant=q.plant
w2=plant.w2
PLAN=ROOT/'experiments/terrain_memory/p14/t9-protocol.json'
LIB=ROOT/'work/motionT9/w2_trot.so'
CFG=read(PLAN)
BLOCKS={tag:range(*n) for tag,n in CFG['blocks'].items()}
TRAIN=BLOCKS['tree']
VAL=BLOCKS['validation']
ORIGIN=CFG['donor']
UP=ct.root(ORIGIN)
MAIN=('joint','retain')
STUDIES=('mirror','clock','traction','probe','info','flow',*MAIN)
DYN=('OO','FO','OF','FF') # first letter plant, second observer and controller
MENU,PREDICT,STEP,SHEAR,REPEAT,SAMPLE,SPLIT=1,2,4,8,16,32,64
CORE=MENU|PREDICT|STEP|SHEAR
LIVE=CORE|REPEAT

def oldpack():
    p=prev.oldpack()
    f=UP/r9.FREEZE/'r9-policy.npz'
    signed=ct.verified(ORIGIN,r9.LABEL,r9.FREEZE)
    check(signed['weights']==sha(f)==CFG['policy'],'R9 frozen policy')
    with np.load(f) as w:
        for side in ('pre_','post_'):p[side+'r_world']=w[side+'q_world']
        p['value_rnet']=w['value_rnet']
    p['pre_r_hold']=p['pre_r_world']
    p['post_r_hold']=hold_weights(p['post_r_world'])
    return p

def hold_weights(w):
    x=np.zeros_like(w);x[:,199:398]=1.;x[:,-6]=1.
    return x

def role(i):return next(k for k,b in BLOCKS.items() if i in b)
def members(tag):return BLOCKS['probe' if tag=='info' else tag]
def worlds(tag):
    if tag=='mirror':return [(d,cell,h) for d in DYN for cell in range(4) for h in (0,3)]
    if tag=='clock':return [('OO',cell,0)for cell in range(4)]
    if tag=='traction':return [('OO',cell,h)for cell in range(4)for h in range(4)]
    if tag=='probe':return [('OO',cell,h)for cell in range(3)for h in range(2)]
    if tag=='info':return [('OO',1,h)for h in range(2)]
    if tag=='joint':return [('OO',cell,h)for cell in range(2)for h in range(4)]
    return [('OO',0,h)for h in range(4)]

def mission(i,long=True,cell=0,bare=False):
    tag=role(i);n=i-BLOCKS[tag].start
    daytag='rescue' if tag=='traction' else 'joint' if tag in ('flow','probe') else tag
    get=scoped(prev.mission,role=lambda _:daytag,BLOCKS={daytag:BLOCKS[tag]})
    code=cell//2 if tag=='traction' else (n//2)%2 if tag in ('flow','probe') else cell
    d,b,r=get(i,True,code,'bare'if bare else None)
    d.update(t9=True,cell=cell)
    if tag=='clock':
        # Keep the material identical across the four direction/phase cells.
        h=(n//4+n%4)%4
        b=[b[h]];d['material_index']=h
        d['speed']=.5 if n<8 else 1.2 if n>=56 else .9
        r=plant.drive.commands(d,6000)
    if tag=='traction':
        d.update(strip_mu=(.5,.15)[cell%2],strip_offset=float(np.random.default_rng(i+10).uniform(-.26,.25)),
                 strip_width=float(np.random.default_rng(i+11).uniform(.60,1.10)))
    if tag=='probe':
        # Same moving prefix, hidden properties revealed only by the plant.
        family=n//24
        _,original,_=scoped(plant.drive.scene,TRAIN=BLOCKS[tag],VAL=(),TEST=())(i)
        b=[original[0],original[(1,2,3,3)[family]]]
        d.update(family=family,delay=6 if family==3 else 0,layout='lane_1.1')
        r=plant.drive.commands(d,3600)
        at=(3.45,4.30,5.34)[cell]
        span=.002*np.cumsum(r[:,0]*np.cos(r[:,1]))
        d['frac']=float((span[int(at/.002)]-.04)/span[-1])
    return d,b,r

def trigger(i,cell=0):
    tag=role(i)
    if tag=='probe':return (3.35,4.20,5.23)[cell]
    if tag not in ('tree','validation'):return 0.
    n=i-BLOCKS[tag].start
    return CFG['risk_windows'][(n//4+3*(n%4)+n//32)%8]

def design(tag,enabled=True,refined=True):
    out={}
    def new(name,who='fixed',pre=0,post=0,mode=0,mask=0,flags=CORE,clock='blend',sensor='force',repeat=False,gate=''):
        rule=(who,pre,post,mask,mode)
        settings=(clock,sensor,9+4*int(repeat)+16*int(bool(gate)),0,2*int(bool(gate)),0,gate,1,0,flags)
        out[name]=(rule,settings)
    def legacy(name,key,bits=0):
        a,b=prev.design('joint')[key];out[name]=(a,(*b,bits))
    if tag in ('tree','validation','probe'):
        for j in range(3):
            for h in range(6):new(f'p{j}_k{h}',pre=j,post=h)
    elif tag=='mirror':
        legacy('rule','rule',SPLIT);legacy('R9_post0','R9_post0',SPLIT)
    elif tag=='clock':
        for clock in ('instant','fifo','blend','tail2'):
            for path in ('force','dwell','forecast'):
                new(clock+'_'+path,flags=PREDICT if path=='forecast' else 0,clock=clock,
                    sensor='dwell' if path=='dwell' else 'force',repeat=True)
    elif tag=='traction':
        for name,bits in [('keep',0),('step',STEP),('shear',SHEAR),('both',STEP|SHEAR)]:
            new(name,flags=PREDICT|bits,repeat=True)
    elif tag=='info':
        for j in range(3):
            for hidden in (0,1):
                # A single set of weights trained with missing packets.
                if enabled:new(f'packet_{j}_{hidden}','t_world',j,-1,0,hidden)
                else:new(f'rule_{j}_{hidden}','rule',j,-1,0,hidden)
    elif tag=='flow':
        if enabled:
            new('sample','t_world',-1,-1,2,flags=LIVE|SAMPLE,repeat=True,gate='tnet')
            new('frozen','t_world',-1,-1,2,flags=LIVE,repeat=True,gate='tnet')
        else:
            new('keep',flags=LIVE,repeat=True)
            new('rule','rule',0,-1,2,flags=LIVE,repeat=True)
    elif tag in MAIN:
        legacy('rule','rule');legacy('R9','R9_BA_guard')
        legacy('no_handover','no_handover')
        new('T9_keep',flags=LIVE,repeat=True)
        new('T9_react','rule',0,-1,2,flags=LIVE,repeat=True)
        if enabled:
            for m,actor in [('B','t_world'),('D','t_direct')]:
                for a in ('A','N'):
                    for side in ('guard','open'):
                        new('T9_'+m+a+'_'+side,actor,-1 if a=='A' else 0,-1,2 if side=='guard' else 1,
                            flags=LIVE,repeat=True,gate='tnet' if a=='A' else '')
            for label,who,gate in [('post0','t_hold','tnet'),('uncorrected','t_uncorr','tnet'),
                                    ('no_gate','t_world',''),('ips','t_ips','tnet')]:
                new('T9_'+label,who,-1,-1,1 if label=='post0'else 2,flags=LIVE,repeat=True,gate=gate)
            if refined:new('T9_event','t_event',-1,-1,2,flags=LIVE,repeat=True,gate='tnet')
    check(out and len(set(out.values()))==len(out),'distinct roles')
    return out

def pairs(tag,enabled):
    if tag=='info':return [(f'packet_{j}_0',f'packet_{j}_1','visible')for j in range(3)] if enabled else []
    return []
def shape(tag):
    return len(worlds(tag))*len(design(tag))

def run_case(env,start,d,world,r,models,rule,setting,long,folder,name):
    mode=setting[-1];lib=ctypes.CDLL(str(LIB));n=len(r)
    logs=np.zeros((n,64));seed=91821+100*d['parent']+d.get('drawid',0)
    rng=np.random.default_rng(seed).random(plant.SLOTS)
    ctrl=getattr(env[1],'t9_ctrl',env[0].dof_frictionloss[6:].copy())
    env[1].t9_meta=(mode,logs,rng)
    plant.configure(lib,'t9_set','ippp',mode,logs,ctrl,rng)
    early=scoped(q.old.run_case,LIB=LIB,skip=lambda _:0)
    prior=scoped(q.run_case,LIB=LIB,base_case=early,trigger=lambda i:trigger(i,d['cell']),CFG=CFG)
    run=scoped(prev.run_case,LIB=LIB,prior_case=prior)
    try:
        a,arr,x,c,y=run(env,start,d,world,r,models,rule,setting[:-1],long,folder,name)
    finally:
        plant.configure(lib,'t9_set','ippp',0,None,None,None)
        env[1].t9_meta=None
    z,e,_,wet,lifts=arr;v=logs[:len(z)]
    check(np.isfinite(v).all() and v[:,34].max()<=.008001 and v[:,35].max()<=.007501,'motion limits')
    if not mode&STEP:check(not v[:,32:36:2].any() and not v[:,35].any(),'placement separation')
    if not mode&SHEAR:check(not v[:,36:38].any(),'shear separation')
    with np.load(folder/(name+'-o8.npz'))as pack:clock=pack['clock_and_guard'][:,:4].astype(float)
    ctl=clock[:,3]-clock[:,0]
    after=[];pairs=[]
    for j,ev in enumerate(a['events8']):
        t=ev['event'];b=ev['decision'];valid=b>=0 and ev['consumed']>=0
        ev.update(sim_us=float(clock[t,0]),dispatch_us=float(ctl[t]),post_dispatch_us=float(ctl[b]) if b>=0 else None)
        legal=valid and not ev['probe_miss'] and not ev['post_miss']
        ev['dispatch_ok']=bool(legal and max(ctl[t],ctl[b],ev['decision_us'])<=2000.)
        if mode&MENU and valid:
            ev.update(prior_count=int(v[b,14:20].sum()),predicted_risk=v[b,26:32].tolist())
            if rule[-1]>0 and not ev['post_miss']:
                check(x[j,200:248].reshape(6,8)[ev['selected'],6]==1.,'unlicensed choice')
    file=folder/(name+'-t9.npz')
    np.savez_compressed(file,forecast=v[:,:40].astype('f4'),projection=v[v[:,40:].any(axis=1),40:],
                        projection_ticks=np.flatnonzero(v[:,40:].any(axis=1)),friction=ctrl,draws=rng)
    on=(wet[:,16:20].sum(1)>0)
    pos=np.flatnonzero(on&(z[:,0]>(a['x0']+a['length']+a['second_strip'][0])*.5)) if long else []
    dt=int(pos[0])if len(pos)else -1
    seg=float(z[dt:int(pos[-1])+1,117].sum())if dt>=0 else 0.
    evs=[u for u in a['events8'] if dt>=0 and u['event']>=dt]
    k=a['hold'];end=len(z)-k
    forecast=float(np.sqrt(np.mean((v[:end,:2]-z[k:,19:21])**2)))if end>0 else None
    reference=float(np.sqrt(np.mean((e[:end,:2]-z[k:,19:21])**2)))if end>0 else None
    a.update(t9_trace=sha(file),t9_mode=mode,t9_peak_shift=float(v[:,35].max()),t9_damped=int((v[:,36]>0).sum()),
             t9_steps=int((v[:,34]>0).sum()),t9_cone=int((v[:,37]>0).sum()),forecast_rmse=forecast,
             stale_rmse=reference,zone2_tick=dt,zone2_slip=seg,zone2_events=len(evs),
             zone2_active=sum(int(u['pre']!=0) for u in evs),
             zone2_choice=sum(int(u['menu']>1 and u['pre']!=0) for u in evs),
             ctrl_us=np.quantile(ctl,[.5,.95,.99,1.]).tolist(),ctrl_over=int((ctl>2000).sum()),
             dispatch_pass=bool(a['qualified'] and a['events8'] and all(u['dispatch_ok']for u in a['events8'])),
             slip_command=float(a['slip_m']/a['target_m']))
    return a,arr,x,c,y

def branches(dst,i,h,start):
    return scoped(q.old.branches,LIB=LIB,mission=mission,route=role,design=design,run_case=run_case,
                  skip=lambda _:0)(dst,i,h,start)
def panel(dst,i,group,start,models,enabled,tag,refined=True):
    dyn,cell,h=worlds(tag)[group]
    bare=tag=='mirror' and h==0
    specs=design(tag,enabled,refined)
    labels={s:k for k,s in specs.items()}
    def make(i,long,stress):
        d,b,r=mission(i,long,cell,bare)
        d['drawid']=group
        return d,b,r
    def run(env,st,d,w,r,pack,rule,setting,repeat):
        if not hasattr(env[1],'t9_ctrl'):
            f=env[0].dof_frictionloss[6:].reshape(4,3).copy()
            swap=f[[1,0,3,2]].ravel().copy()
            env[1].t9_ctrl=swap if dyn[1]=='F' else f.ravel().copy()
            if dyn[0]=='F':prev.dynamics(env,'friction')
            check(np.array_equal(env[0].dof_frictionloss[6:],swap if dyn[0]=='F' else f.ravel()),'physical model')
        return run_case(env,st,d,w,r,pack,rule,setting,repeat,dst,labels[(rule,setting)])
    fn=scoped(plant.panel,LIB=LIB,mission=make,run=run,configs=lambda *_:specs,pairs=lambda *_:pairs(tag,enabled))
    g=fn(dst,i,h,start,'online'if tag in ('probe','info')else'route',models,True)
    g.update(dynamics=dyn,layout=g['mission']['layout'],slot=group)
    return g
