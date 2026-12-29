"""P8 simulation. O8 inputs are read only; the controller never observes a material ID."""
from .common import *
from . import o8_motion as prev, j8_plant as plant, m8_driver as adapter, continuation as ct
from . import z5_policy as actor,w2
from p09.reward import scoped
from types import SimpleNamespace
import numpy as np,ctypes,functools

PLAN=ROOT/'experiments/terrain_memory/p14/p8-protocol.json'
CFG=read(PLAN)
LIB=ROOT/'work/motionP8/w2_trot.so'
ORIGIN=CFG['o8'];DONOR=ct.root(ORIGIN)
BLOCKS={k:range(*b)for k,b in CFG['ranges'].items()}
TRAIN=range(*CFG['training_source'])
ALIGN,GATE,EARLY,TURN=1,2,4,8
def prior(part):
    k='P04-dev-PX14O8-'+part
    return ct.verified(ORIGIN,'P14O8',k),DONOR/k
def imported(part,name,expected):
    a,f=prior(part);p=f/name
    check(a['enabled'] and a['digest']==expected==sha(p) and a['parents']==list(TRAIN),'O8 provenance')
    with np.load(p)as z:return dict(z)
def oldset():return imported('gate','set.npz',CFG['o8_tree'])
def oldpack():
    return dict(prev.donor(),**imported('freeze','policy.npz',CFG['o8_policy']))
def entry(i):
    check(i in TRAIN,'only signed training entries')
    v,f=prior('control-tree-'+str(i))
    check(v['parent']==i and v['entered']and sha(f/'integration.npz')==v['state'],'entry')
    with np.load(f/'integration.npz')as z:return (z['q0'],z['state']),v['state']

def schedule():
    # Per command class retain six initial roots and assign 18 new histories.
    rng=np.random.default_rng(CFG['late_schedule_seed'])
    order={}
    for route in range(4):
        ids=np.array(list(TRAIN)[route::4])
        low=ids[(ids-TRAIN.start)%16<4];high=ids[(ids-TRAIN.start)%16>=4]
        ids=np.r_[rng.permutation(low),rng.permutation(high)]
        leave=1+route%2
        for i in np.r_[ids[:leave],ids[6:6+6-leave]]:order[int(i)]=0
        remain=np.r_[ids[leave:6],ids[6+6-leave:]]
        for n,i in enumerate(remain):order[int(i)]=CFG['event_skips'][(route*2+n)%4]
    check(len(order)==96,'schedule')
    return order
ASSIGN=schedule()
LATE=tuple(i for i in TRAIN if ASSIGN[i])
def skip(i):
    if i in TRAIN:return ASSIGN[i]
    if i in BLOCKS['validation']:
        n=i-BLOCKS['validation'].start
        return CFG['event_skips'][(n//4+n%4)%4]
    return 0

def route(i):
    if i in TRAIN:return 'later'
    return next(k for k,b in BLOCKS.items()if i in b)
def is_long(i):
    key=route(i)
    return key in ('later','validation','long')or (key in ('preview','clock','probe')and (i-BLOCKS[key].start)//16%2==1)
def mission(i,long,stress=False):
    check(long==is_long(i),'duration')
    if i in TRAIN:
        # Extend only the assigned development train starts; no O8 joint or validation labels.
        d,w,r=prev.mission(i,True)
        return d,w,r
    role=route(i);block=BLOCKS[role]
    n=i-block.start
    make=scoped(prev.mission,TRAIN=block,VAL=(),FLOW=(),PROBE=(),CLOCK=(),SHORT=(),LONG=(),STRESS=())
    d,w,r=make(i,long)
    if role in ('preview','probe','clock','stress'):
        d['speed']=1.2 if role=='stress'else .9
        r=plant.drive.commands(d,len(r))
    # Preserve the speed/turn balance, avoid aliasing turn sign with surface layout.
    d['bend']=1 if ((n//8+n//16+n%4)%2)else -1
    r=plant.drive.commands(d,len(r))
    if long:d['layout']='tile_0.36'if (n//4+n//16+n%2)%2 else 'lane_1.1'
    span=np.cumsum(.002*r[:,0]*np.cos(r[:,1]))
    d['frac']=float((span[1774]+np.random.default_rng(72011+i).uniform(-.19,.22))/span[-1])
    return d,w,r

def align(x):
    """The observed front foot becomes foot 1. Actions are diagonal-relative."""
    z=np.asarray(x).copy()
    check(z.shape[-1]in (100,199)and np.isfinite(z).all(),'feature dimensions')
    view=z.reshape(-1,z.shape[-1]);inds=np.flatnonzero(view[:,99]==0)
    if not len(inds):return z
    v=view[inds].copy()
    for offset in ([0,48,100,148] if z.shape[-1]==199 else [0,48]):
        a=v[:,offset:offset+48]
        for j in (4,15,19,35,39):
            a[:,j:j+4]=a[:,[j+1,j,j+3,j+2]]
        for j in (23,29):a[:,j:j+6]=a[:,[j+3,j+4,j+5,j,j+1,j+2]]
        a[:,[1,8,10,12,14,24,27,30,33,44]]*=-1.
        a[:,46:48]=a[:,[47,46]]
    v[:,[97,98]]*=-1;v[:,99]=1.
    view[inds]=v
    return z
def probabilities(x,w):
    y=align(x[:100])
    z=np.clip((y-w[:100])/w[100:200],-5.,5.)
    return 1./(1.+np.exp(-np.clip(w[200:].reshape(3,101)@np.r_[z,1.],-30,30)))

def run_case(env,start,d,world,ref,models,rule,settings,long,folder,name):
    clock,sensor,bits,code,mask=settings
    lib=ctypes.CDLL(str(LIB));logs=np.zeros((plant.SLOTS,8));steps=np.zeros((len(ref),20))
    weights=models.get('opportunity',None)
    if weights is None:
        check(not mask&GATE,'availability model missing')
        weights=np.r_[np.zeros(100),np.ones(100),np.zeros(303)]
    weights=np.ascontiguousarray(weights,dtype='f8')
    check(weights.shape==(503,) and np.all(weights[100:200]>0),'gate dimensions')
    def verify(info,x,p,setting):
        row=x.copy()
        if mask&ALIGN:row[:199]=align(x[:199])
        actor.verify_actor(info,row,p,setting)
    def allow(row):
        if not mask&GATE:return adapter.allow(row)
        choice=int(row[269])
        return not choice or probabilities(row,weights)[plant.core.PRE.index(choice)]>=CFG['gate_threshold']
    backend=scoped(plant.run,LIB=LIB,policy=SimpleNamespace(parameters=actor.parameters,verify_actor=verify))
    native=scoped(adapter.run,LIB=LIB,allow=allow,original=backend)
    call=scoped(prev.run_one,LIB=LIB,driver=native)
    delay=skip(d['parent'])
    plant.configure(lib,'p8_set','iippp',mask,delay,weights,logs,steps)
    try:a,arr,x,c,y=call(env,start,d,world,ref,models,rule,settings[:4],long,folder,name)
    finally:plant.configure(lib,'p8_set','iippp',0,0,None,None,None)
    z,e,_,_,lifts=arr
    denied=proposed=active_lock=lock=clipped=0
    for r,b,ev in zip(x,logs,a['events8']):
        prob=probabilities(r,weights)
        check(np.allclose(prob,b[2:5],atol=1e-8,rtol=0)and b[0]==r[269]and b[1]==r[99],'pre observer parity')
        rejected=bool(mask&GATE and r[269]!=0 and not allow(r))
        check(bool(b[6])==rejected and (not rejected or r[250]==0),'no veto leak')
        valid=bool(r[252]);available=int((r[200:248].reshape(6,8)[:,6]>.5).sum())if valid else 0
        locked=available<=1
        ev.update(menu=available,estimated_open=float(b[5]),veto=rejected,chosen_probe=int(b[0]))
        lock+=int(locked);denied+=int(rejected);proposed+=int(r[269]!=0)
        active_lock+=int(locked and r[250]!=0)
        if valid and 'post_'+rule[0] in models:
            xx=align(r[:199])if mask&ALIGN else r[:199].copy()
            if rule[3]:xx[100:196]=0.
            w=models['post_'+rule[0]][0]
            ev['clipped']=int((np.abs((xx-w[:199])/w[199:398])>5.).sum())
            clipped+=int(ev['clipped']>=10)
    steps=steps[:len(z)];u=steps.reshape(-1,4,5)
    shifts=np.linalg.norm(u[:,:,2:4],axis=2)
    check(np.isfinite(steps).all()and np.max(shifts)<=.018000001 and
          np.all(u[:,:,1]<=u[:,:,0]+1.e-9)and (mask&EARLY or not np.any(shifts)),'projection bounds')
    jj=np.flatnonzero(shifts.max(1)>0)
    if len(jj):check(a['decision']>=0 and jj.min()>=a['decision']and np.all(z[jj,74]!=0),'swing-only')
    idx=np.where(u[:,:,4]>0)
    f=folder/(name+'-p8.npz')
    np.savez_compressed(f,events=logs[:len(a['events8'])],ticks=idx[0],legs=idx[1],project=u[idx])
    a.update(p8_trace=sha(f),p8_mode=mask,skip_lifts=delay,menu_one=lock,probe_offers=proposed,
             gate_declines=denied,active_no_choice=active_lock,clip_events=clipped,placements=int(len(idx[0])),
             projected_feet=int(np.count_nonzero(shifts)),preview_first=int(jj[0])if len(jj)else -1,
             max_preview_m=float(shifts.max()),predicted_reach_relief=float((u[:,:,0]-u[:,:,1]).sum()))
    return a,arr,x,c,y
def design(tag,long,enabled=True):
    """Codes for the action menu and the downstream controllers are independent."""
    a={}
    def add(name,kind='physical',pre=-1,aligned=False,gate=False,early=False,turn=True,traction=False,
            once=False,n8=False,o8=False,blind=False,free=False,clock='blend',sensor='force',matched=9):
        flags=matched+4*int(long and not once)+16*int(n8 or gate)+96*int(n8 or o8)
        mask=int(aligned)+2*int(gate)+4*int(early)+8*int(early and turn)
        code=7 if o8 else 2*int(traction)
        check(name not in a and not(gate and n8),'variant')
        a[name]=((kind,pre,-1,int(blind),0 if free else 1),(clock,sensor,flags,code,mask))
    if tag in ('later','validation'):
        return {k:(rule,(*setting,0,0))for k,(rule,setting)in plant.configs('tree').items()}
    if tag=='clock':
        for clock in ('instant','fifo','blend','planned'):
            for sensor in ('force','pair','dwell'):
                add(clock+'_'+sensor,gate=True,early=True,traction=True,clock=clock,sensor=sensor)
        return a
    add('N8','mix',n8=True)
    add('O8',o8=True)
    add('rule','rule',0)
    add('rule_early','rule',0,early=True,traction=True)
    add('plain')
    if tag in ('preview','stress'):
        add('early',early=True)
        add('no_yaw',early=True,turn=False)
        add('traction',traction=True)
        add('preview',early=True,traction=True)
        add('preview_natural',pre=0,early=True,traction=True)
        add('O8_menu',o8=True,gate=True)
        add('preview_menu',early=True,gate=True,traction=True)
        return a
    if tag=='probe':
        add('opportunity',gate=True)
        add('passive',pre=0)
        for j in range(3):
            for b in [0,1]:
                add(f'packet_{j}_{b}','hidden' if b else 'seen',j,blind=bool(b),free=True)
                if j:add(f'permit_{j}_{b}','hidden' if b else 'seen',j,gate=True,blind=bool(b),free=True)
        return a
    add('natural_old',pre=0)
    add('old_gate',gate=True)
    add('old_preview',early=True,traction=True)
    add('old_all',gate=True,early=True,traction=True)
    if not enabled:return a
    # Four-way training contrast: same number of parents, seeds and selected labels.
    for k in ['mirror','later','unified']:
        add(k,k,aligned=k!='later')
    for label,method in [('B','unified'),('D','direct8')]:
        for active,pre in [('A',-1),('N',0)]:
            for repair in (False,True):
                add(label+active+('_early' if repair else '_base'),method,pre,aligned=True,
                    gate=pre==-1,early=repair,traction=True)
    add('ungated','unified',aligned=True,early=True,traction=True)
    add('no_traction','unified',aligned=True,gate=True,early=True)
    add('no_turn','unified',aligned=True,gate=True,early=True,turn=False,traction=True)
    add('no_residual','uncorr8',aligned=True,gate=True,early=True,traction=True)
    if long:add('once','unified',aligned=True,gate=True,early=True,traction=True,once=True)
    for j in range(3):
        for blind in (0,1):
            add(f'packet_{j}_{blind}','masked8'if blind else 'visible8',j,aligned=True,blind=bool(blind),free=True)
    return a

def pairs(tag,long,enabled):
    if tag in ('later','validation'):return
    main={'clock':'blend_force','preview':'preview','stress':'preview','probe':'opportunity'}.get(tag,'BA_early' if enabled else 'old_all')
    a=design(tag,long,enabled)
    for arm in a:
        if arm!=main:yield main,arm,'combined'
    if 'packet_0_0'in a:
        for j in range(3):yield f'packet_{j}_0',f'packet_{j}_1','visible'
    if tag=='probe':
        for j in [1,2]:
            for b in [0,1]:yield f'permit_{j}_{b}',f'packet_{j}_{b}','probe'
    if tag in ('short','long')and enabled:
        for k in ['later','mirror','unified']:yield k,'plain','combined'
        yield 'unified','later','combined'
        yield 'unified','mirror','combined'

def control_panel(dst,i,h,start,models,enabled):
    tag=route(i);long=is_long(i);cases=design(tag,long,enabled)
    names={v:k for k,v in cases.items()}
    check(len(names)==len(cases),'no duplicated arm')
    def driver(env,st,d,w,r,pack,rule,setting,repeat):
        return run_case(env,st,d,w,r,pack,rule,setting,repeat,dst,names[rule,setting])
    fn=scoped(plant.panel,LIB=LIB,mission=mission,run=driver,configs=lambda *_:cases,pairs=lambda *_:pairs(tag,long,enabled))
    g=fn(dst,i,h,start,'route'if long else 'online',models,True)
    for row in g['rows']:
        check(sha(dst/(row['variant']+'-p8.npz'))==row['p8_trace'],'trace parity')
    return g

def branches(dst,i,h,start):
    """One assigned support transition. Stop at a missed state, never label synthetic actions."""
    d,worlds,r=mission(i,True)
    env=w2.sim.environment(LIB)
    rows=[];features=[];targets=[];count=0
    tags=design(route(i),True);prefix=None;post={};rows_by_p={};missed=0
    for name,(rule,setting)in tags.items():
        j=rule[1];k=rule[2]
        if k and not rows_by_p[j][0]['legal']:continue
        put(dst.parent/'live.json',dict(stage=route(i),field=h,arm=name,done=count,skip=skip(i),at=now()))
        for attempt in range(4):
            a,arr,x,c,y=run_case(env,start,d,worlds[h],r,{},rule,setting,True,dst,name)
            if (a['event']<0 or a['first_probe8']==plant.core.PRE[j])and(a['consumed']<0 or a['first_action']==k):break
            check(any(z['probe_miss']or z['post_miss']for z in a['events8']),'assignment altered')
            miss=dst/(name+'-censored-'+str(attempt));miss.mkdir()
            w2.store_trace(miss/'motion.npz',*arr)
            for suffix in ('-o8.npz','-p8.npz'):(dst/(name+suffix)).rename(miss/(name+suffix))
            np.savez_compressed(miss/'trace.npz',events=x,cost=c,y=y);put(miss/'censored.json',a)
            missed+=1
        else:raise ValueError('unissued intervention, repeated budget miss')
        count+=1
        a.update(variant=name,field=h,legal=bool(a['consumed']>=0),saved_as=name,
                 trajectory_sha256=w2.store_trace(dst/(name+'.npz'),*arr))
        rows.append(a)
        if a['event']<0:
            check(count==1,'unmatched contact trigger')
            break
        identity=(a['event'],a['before_probe'],plant.core.hash_array(x[0,:100]))
        if prefix is None:prefix=identity
        check(prefix==identity and len(x)==1,'causal prefix')
        pid=(a['before_decision'],plant.core.hash_array(x[0,:248]),a['consumed'])
        check(post.setdefault(j,pid)==pid,'same posterior and options')
        rows_by_p.setdefault(j,[]).append(a)
        y=y.copy();y[:,6:8]=np.asarray(a['reserve_targets'])
        features.append(x[0]);targets.append(y)
    reached=bool(rows_by_p)
    if reached:check(len(rows_by_p)==3 and all(len(z)==(6 if z[0]['legal']else 1)for z in rows_by_p.values()),'complete measured options')
    f=dst/'trace.npz'
    np.savez_compressed(f,events=np.asarray(features),y=np.asarray(targets))
    return dict(parent=i,field=h,mission=d,material=worlds[h],physical=count,technical_misses=missed,
                reached=reached,skip=skip(i),rows=rows,digest=sha(f))
