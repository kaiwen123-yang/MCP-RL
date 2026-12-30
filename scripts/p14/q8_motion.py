"""Q8 simulation driver. Only the estimator, reference and past observations feed the policy."""
from .common import *
from . import p8_motion as old,p8 as donor,j8_plant as plant,continuation as ct,w2
from p09.reward import scoped
import numpy as np,ctypes
from functools import lru_cache

PLAN=ROOT/'experiments/terrain_memory/p14/q8-protocol.json'
LIB=ROOT/'work/motionQ8/w2_trot.so'
CFG=read(PLAN)
BLOCKS={a:range(*b)for a,b in CFG['blocks'].items()}
TRAIN=BLOCKS['danger'];VAL=BLOCKS['validation']
ORIGIN=CFG['donor']
UP=ct.root(ORIGIN)
MAIN=('short','long','cross')
SHORTEN,PLACE,LOAD,RENEW,CONSTANT=1,2,4,8,16
HAND=SHORTEN|PLACE|LOAD
JOINT=HAND|RENEW

def oldpack():
    a=ct.verified(ORIGIN,'P14P8',donor.FREEZE)
    f=UP/donor.FREEZE/'policy.npz'
    check(a['enabled']and sha(f)==a['weights']==CFG['policy'],'P8 deployment identity')
    with np.load(f)as z:return dict(old.oldpack(),**dict(z))

def role(i):return next(g for g,b in BLOCKS.items()if i in b)
def long_route(i):
    tag=role(i)
    return tag in ('long','cross','danger','validation') or (tag in ('handover','probe','clock')and (i-BLOCKS[tag].start)//16%2==1)
def trigger(i):
    if role(i)not in ('danger','validation'):return 0.
    n=i-BLOCKS[role(i)].start
    return CFG['risk_windows'][(n//4+3*(n%4)+n//32)%8]
def settings(i,cross=None):
    tag=role(i);n=i-BLOCKS[tag].start
    if tag=='cross':
        check(cross in (0,1,2,3),'case')
        return 1,.9,(-1 if cross<2 else 1),cross%2
    block=n//16;cell=n%16
    if tag in ('short','long','stress','clock'):
        route=cell%4
    else:
        route=(1,1,1,0,1,1,3,2,1,1,1,3,1,1,0,2)[cell]
    speed=1.2 if tag=='stress' else .5 if tag in ('short','long')and cell//4==0 else .9
    code=(cell//4+block+cell%4)%4
    return route,speed,1 if code>=2 else -1,code%2

def mission(i,long,cross=None):
    tag=role(i);n=i-BLOCKS[tag].start
    check(long==long_route(i),'duration')
    # Same RNG and world draws on the four sign x starting-diagonal cells.
    d,worlds,_=scoped(plant.drive.scene,TRAIN=BLOCKS[tag],VAL=(),TEST=())(i)
    task,speed,bend,phase=settings(i,cross)
    d.update(parent=i,speed=speed,bend=bend,route=task,mission=plant.drive.CFG['missions'][task],
             phase=phase,cell=cross if cross is not None else -1)
    r=plant.drive.commands(d,6000 if long else 3600)
    # Use identical material geometry for opposite directions.
    if long:d['layout']='tile_0.36'if (n//16+n//8+n%2)%2 else 'lane_1.1'
    else:d['layout']=plant.drive.CFG['layouts'][(n//16+n%4+2*(n//8))%4]
    distance=np.cumsum(.002*r[:,0]*np.cos(r[:,1]))
    d['frac']=float((distance[1774]+np.random.default_rng(901230+i).uniform(-.14,.20))/distance[-1])
    return d,worlds,r

def design(tag,long,enabled=True):
    cases={}
    def add(name,policy='later',pre=-1,mode=0,gate='',aligned=False,blind=False,free=False,once=False,
            clock='blend',sensor='force',p8=False,post=-1):
        flags=9+4*int(long and not once)+16*int(bool(gate))
        action=int(aligned)+2*int(bool(gate))+(12 if p8 else 0)
        check(name not in cases,'unique condition')
        cases[name]=((policy,pre,post,int(blind),int(not free)),(clock,sensor,flags,2 if p8 else 0,action,mode,gate))
    if tag in ('danger','validation'):
        # No probing/return intervention prior to the assigned trigger.
        return {n:(rule,(*s,0,0,HAND,''))for n,(rule,s)in plant.configs('tree').items()}
    add('P8_later');add('rule','rule',0)
    add('P8_full','unified',gate='menu',aligned=True,p8=True)
    if tag=='clock':
        for clock in ('instant','fifo','blend','planned'):
            for sensor in ('force','pair','dwell'):
                add(clock+'_'+sensor,mode=HAND,clock=clock,sensor=sensor)
        return cases
    if tag in ('handover','stress'):
        for k,b in [('advance',SHORTEN),('placement',PLACE),('transfer',LOAD),('time_load',SHORTEN|LOAD),
                    ('handover',HAND),('constant',HAND|CONSTANT),('renew',JOINT)]:
            add(k,mode=b)
        add('rule_handover','rule',0,HAND)
        add('old_menu',mode=HAND,gate='menu')
        return cases
    if tag=='probe':
        # Fixed post-program 0 isolates the mechanical effect. The visible and hidden
        # P8 heads have no feedback menu in their second-stage choice.
        for j in range(3):
            add('fixed_'+str(j),'fixed',j,free=True,post=0)
            for hidden in (0,1):
                add(f'packet_{j}_{hidden}','masked8' if hidden else 'visible8',j,aligned=True,blind=hidden,free=True)
        add('pre_menu',gate='menu')
        add('passive',pre=0)
        return cases
    add('P8_handover',mode=HAND)
    add('rule_handover','rule',0,HAND)
    if not enabled:return cases
    add('Q8','q_world',mode=JOINT,gate='net')
    add('no_value','q_world',mode=JOINT)
    add('no_handover','q_world',mode=RENEW,gate='net')
    add('no_renew','q_world',mode=HAND,gate='net')
    if tag=='cross':return cases
    for m,pol in [('B','q_world'),('D','q_direct')]:
        for label,j in [('A',-1),('N',0)]:
            for c,rescue in [('base',RENEW),('transfer',JOINT)]:
                if m=='B'and label=='A':continue
                add(m+label+'_'+c,pol,j,rescue,'net' if label=='A' else '')
    add('menu_only','q_world',mode=JOINT,gate='qmenu')
    add('information','q_world',mode=JOINT,gate='info')
    add('mechanical','q_world',mode=JOINT,gate='mech')
    add('unshaped','q_base',mode=JOINT,gate='net')
    add('aligned','q_aligned',mode=JOINT,gate='net',aligned=True)
    add('uncorrected','q_uncorr',mode=JOINT,gate='net')
    add('no_time','q_world',mode=JOINT^SHORTEN,gate='net')
    add('no_place','q_world',mode=JOINT^PLACE,gate='net')
    add('no_load','q_world',mode=JOINT^LOAD,gate='net')
    if long:add('once','q_world',mode=HAND,gate='net',once=True)
    for j in range(3):
        for b in [0,1]:
            add(f'packet_{j}_{b}','q_blind' if b else 'q_visible',j,mode=JOINT,blind=b,free=True)
    return cases

def primary(tag,enabled=True):
    if tag in ('handover','stress'):return 'handover'
    if tag=='clock':return 'blend_force'
    if tag=='probe':return 'pre_menu'
    return 'Q8' if enabled else 'P8_handover'

def pairs(tag,long,enabled):
    lead=primary(tag,enabled)
    cases=design(tag,long,enabled)
    for name in cases:
        if name!=lead:yield lead,name,'combined'
    if 'packet_0_0'in cases:
        for j in range(3):yield f'packet_{j}_0',f'packet_{j}_1','visible'
    if 'fixed_0'in cases:
        for j in (1,2):yield f'fixed_{j}','fixed_0','probe'
    if 'P8_handover'in cases:yield 'P8_handover','P8_later','combined'

def signals(marks,z,e,lifts,trigger_tick):
    # The independent three-sample reference is used only after the rollout.
    n=len(z);ix=np.arange(n);armed=max(trigger_tick,0);bw=149.17486248
    eligible=np.zeros((n,2),bool)
    for j in (0,1):
        load=e[:,[12+j,15-j]]
        ok=(load>=.10*bw).all(1)
        eligible[2:,j]=ok[2:]&ok[1:-1]&ok[:-2]&(load[2:].sum(1)>=.65*bw)
    due=marks[:,5]>=-1e-8
    starts=np.flatnonzero(marks[:,10])
    check(np.array_equal(starts,lifts[:,0]),'handover clock')
    debt=[];trans=[]
    for pos,tick in enumerate(starts):
        if tick<armed:continue
        last=starts[pos+1] if pos+1<len(starts)else n
        new_support=1-int(marks[tick,0])
        # The signal is a diagnostic forecast. Unreached thresholds remain censored.
        since=np.flatnonzero(eligible[tick+1:last+int(last<n),new_support])
        due_ids=np.flatnonzero(due[tick+1:last+int(last<n)])
        first=int(tick+1+since[0])if len(since)else -1
        nominal=int(tick+1+due_ids[0])if len(due_ids)else -1
        delay=.002*max(0,(first if first>=0 else last)-nominal)if nominal>=0 else 0.
        debt.append(min(.12,delay))
        trans.append([int(tick),int(last)if last<n else -1,new_support,nominal,first,delay,
                      float(marks[tick,3]),int(first>=0 and nominal>=0 and first<=nominal)])
    # At the last sample there is no future release to infer.
    return np.array(trans,dtype='f8').reshape(-1,8),float(max(debt[:4],default=0.)),eligible
def reflect_entry(start,model):
    """Counterbalance the entire moving entry, not just the scheduler's diagonal."""
    import mujoco as mj
    q0,state=start
    flag=mj.mjtState.mjSTATE_INTEGRATION
    d=mj.MjData(model);mj.mj_setState(model,d,state,flag)
    check(np.array_equal(q0,np.r_[d.time,d.qpos,d.qvel]),'original dynamic state')
    check((model.nq,model.nv,model.nu,model.na,model.neq,model.npluginstate)==(19,18,12,0,0,0)
          and not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied),'mirror state schema')
    def legs(x):
        y=x.reshape(4,3)[[1,0,3,2]].copy()
        y[:,0]*=-1.
        x[:]=y.ravel()
    d.qpos[[1,4,6]]*=-1.
    legs(d.qpos[7:]);legs(d.ctrl)
    for v in (d.qvel,d.qacc_warmstart):
        v[[1,3,5]]*=-1.;legs(v[6:])
    d.mocap_pos[:,1]*=-1.;d.mocap_quat[:,[1,3]]*=-1.
    inverse=np.empty_like(state);mj.mj_getState(model,d,inverse,flag)
    return np.r_[d.time,d.qpos,d.qvel],inverse

base_case=scoped(old.run_case,LIB=LIB,skip=lambda _:0)
def run_case(env,start,d,world,r,models,rule,setting,long,folder,name):
    lib=ctypes.CDLL(str(LIB));M=np.zeros((len(r),20))
    if d["phase"]:start=reflect_entry(start,env[0])
    mode,gate=setting[-2:]
    w=dict(models)
    if gate and gate!='menu':w['opportunity']=models['value_'+gate]
    window=trigger(d['parent'])
    plant.configure(lib,'q8_set','iiddp',mode,d['phase'],window,CFG['risk_width_s'],M)
    try:a,arr,x,c,y=base_case(env,start,d,world,r,w,rule,setting[:5],long,folder,name)
    finally:plant.configure(lib,'q8_set','iiddp',0,0,0.,0.,None)
    z,e,ref,wet,lifts=arr;M=M[:len(z)]
    check(np.isfinite(M).all()and np.all(M[:,13]>=0.)and M[:,13].max()<=.0200001,'bounded timing')
    check(M[:,14:18].max()<=.0160001 and np.all(M[:,18]>=0.),'bounded handover')
    check((mode&SHORTEN or not M[:,13].any())and(mode&PLACE or not M[:,14:18].any())and
          (mode&LOAD or not M[:,18].any()),'mechanism ablation')
    check(np.array_equal(M[:,10],z[:,74])and np.all(M[M[:,10]>0,6:10]==1.),'unmodified lift permission')
    nonzero=np.flatnonzero(M[:,13:19].sum(1)>1.e-10)
    if len(nonzero):check(a['decision']>=0 and nonzero[0]>=a['decision'],'unissued feedback')
    changes,delay,truth=signals(M,z,e,lifts,a['decision'])
    turns=changes[:,0].astype(int)
    for h,ev in enumerate(a['events8']):
        t=ev['event'];ev['recovery_s']=float(M[t,3]);ev['probe_score']=ev['estimated_open']
        if 'value_net'in models:
            ev['scores_before']={k:old.probabilities(x[h],models['value_'+k]).tolist() for k in ('net','mech','info','qmenu')}
    file=folder/(name+'-q8.npz')
    np.savez_compressed(file,margin=M.astype('f4'),transfers=changes,eligible=truth)
    waiting=(M[:,5]>=-1.e-8)&(M[:,10]==0)&(np.arange(len(M))>=max(0,a['event']))
    ready=truth[np.arange(len(M)),1-M[:,0].astype(int)]
    first_lift=int(turns[0])if len(turns)else -1
    xfer=changes[changes[:,3]>=0]
    a.update(q8_trace=sha(file),q8_mode=mode,value_mode=gate,phase=d['phase'],bend=d['bend'],
             trigger_window=window,armed_tick=int(e[-1,25])if not (setting[2]&4)else -1,
             first_adjust=int(nonzero[0])if len(nonzero)else -1,first_lift=first_lift,
             min_margin_s=float(M[turns,3].min())if len(turns)else None,
             scarce=int((M[turns,3]<.045).sum()),swing_changes=int((M[:,13]>1.e-8).sum()),
             moved_feet=int((M[:,14:18]>1.e-8).sum()),max_move_m=float(M[:,14:18].max()),
             ramp_ticks=int((M[:,18]>1.e-8).sum()),due_checks=len(xfer),ready_by_due=int(xfer[:,7].sum()),
             waiting_ticks=int(waiting.sum()),physical_not_ready=int((waiting&~ready).sum()),
             held_despite_load=int((waiting&ready).sum()),early_debt_s=delay,
             censored=bool(a['event']<0),terminal_leg=int(M[-1,0]))
    return a,arr,x,c,y

def branches(dst,i,h,start):
    return scoped(old.branches,LIB=LIB,mission=mission,route=role,design=design,run_case=run_case,skip=lambda _:0)(dst,i,h,start)
def panel(dst,i,h,start,models,enabled,cross=None):
    tag=role(i);long=long_route(i);settings=design(tag,long,enabled)
    labels={v:k for k,v in settings.items()}
    check(len(labels)==len(settings),'distinct control roles')
    def run(env,st,d,w,r,pack,rule,setting,repeat):
        return run_case(env,st,d,w,r,pack,rule,setting,repeat,dst,labels[rule,setting])
    fn=scoped(plant.panel,LIB=LIB,mission=lambda i,long,stress:mission(i,long,cross),run=run,
              configs=lambda *_:settings,pairs=lambda *_:pairs(tag,long,enabled))
    return fn(dst,i,h,start,'route'if long else 'online',models,True)
