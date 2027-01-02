"""J8 causal deployment clock. Simulation scores never enter either actor."""
from .common import ROOT,check,sha,now,put
from . import u5_drive as drive,w2,w4,h5,l4,d4,d6,j4_core as core,z5_policy as policy,u6_control as q
from p09.reward import scoped
import numpy as np
import ctypes as ct
from pathlib import Path

LIB=ROOT/'work/jointJ8/w2_trot.so'
TRAIN=range(16512,16608)
VALID=range(16608,16640)
TEST=range(16640,16704)
BASELINE=range(16704,16768)
LONG=range(16768,16800)
MODE=dict(force=0,dwell=1,pair=3)
DEFAULT=('blend','force',9)  # packets 4,6 ms; forecast a support midpoint
NOMINAL=('fixed',0,0,0,0)
SLOTS=16

def mission(i,long=False,stress=False):
    group=next((g for g in [TRAIN,VALID,TEST,BASELINE,LONG] if i in g),None)
    check(group is not None or i==16320,'unassigned start')
    d,w,r=scoped(drive.scene,TRAIN=group or TRAIN,VAL=(),TEST=())(i)
    if stress:d['speed']=1.2
    if long or stress:
        r=drive.commands(d,6000 if long else 3600)
        if long:
            d['layout']='tile_0.36' if i%2 else 'lane_1.1'
            span=np.cumsum(.002*r[:,0]*np.cos(r[:,1]))
            d['frac']=float((span[1774]+.06)/span[-1])
    return d,w,r

def packet(e):
    return np.r_[e[:8],e[112:119],e[66:76:3],e[78:88:3],e[168:180],
                 e[200:208],e[232:235],e[244:246]].astype('f4').astype('f8')

def exposure(d,r,start,world,long):
    # This is only read by the plant. Blank second strips are negative controls.
    if not long:return (0.,0.,.5)
    x0,L=w2.geometry(d,start[0],r)
    x=max(x0+L+.48,float(start[0][1]+.002*np.sum(r[:3900,0]*np.cos(r[:3900,1]))))
    return x,x+.85,(.5 if world['name']=='nominal' else .15)

def configure(lib,name,kinds,*args):
    f=getattr(lib,name)
    f.argtypes=[{'p':ct.c_void_p,'i':ct.c_int,'d':ct.c_double}[a]for a in kinds]
    f.restype=None;f(*[a.ctypes.data if isinstance(a,np.ndarray) else a for a in args])

def horizons(start,z,e,r,lifts,stop):
    y=np.zeros((6,10),'f4')
    if start<0:y[:,1]=float(stop is not None);return y
    turns=lifts[lifts[:,0]>=start]
    for k,count in enumerate((1,2,4)):
        reached=len(turns)>=count if count else stop is None
        end=int(turns[count-1,0])+1 if count and reached else len(z)
        span=slice(start,end);raw=z[span];cmd=r[span]
        ref=cmd[:,0,None]*np.c_[np.cos(cmd[:,1]),np.sin(cmd[:,1])]
        y[k]=[reached,stop is not None and not reached,len(raw)*.002,
              np.mean(((raw[:,19:21]-ref)**2).sum(1))**.5,raw[:,117].sum(),raw[:,118].sum(),
              raw[-1,120],.002*abs(raw[:,49:61]-raw[:,61:73]).sum(),
              np.count_nonzero((turns[:,0]<end)&(turns[:,7]==0)),e[span,57].max()]
    return y

def run(env,start,d,world,r,model,rule,settings=DEFAULT,long=False):
    clock,sensor,flags=settings
    hold,lead=(2,0) if clock=='tail2' else q.CFG['comparators'][clock]
    check(0<=flags<16 and sensor in MODE and not (flags&4 and not long),'clock')
    par=policy.parameters(model,rule)
    n=len(r);lib=ct.CDLL(str(LIB))
    x=np.zeros((SLOTS,272));cost=np.zeros((SLOTS,6,6));old=np.zeros((SLOTS,6,8))
    records=[np.zeros((n,j)) for j in (32,24,60,24,24)]
    obs,extra,servo,effort,correction=records
    patch=exposure(d,r,start,world,long)
    t9=getattr(env[1],'t9_meta',None)
    if t9 is not None and long:
        second=d.get('strip_mu',patch[2])
        patch=(patch[0]+d.get('strip_offset',0.),patch[0]+d.get('strip_offset',0.)+d.get('strip_width',.85),second)
    cfg=w2.params('period',d['speed'],env,n);cfg['hold']=hold
    init=[('l4_set','ip',(lead,servo)),('h4_set','ip',(2,obs)),('h5_set','i',(1,)),
          ('h5_stress','dp',(1.,effort)),('c5_set','p',(extra,)),('c6_set','ip',(2,old)),
          ('j8_patch','ddd',patch),('j8_set','ippp',(flags,x,cost,old)),
          ('j4_set','pp',(par,x)),('k7_set','ip',(MODE[sensor],correction))]
    try:
        for name,k,args in init:configure(lib,name,k,*args)
        (a,z,e,r,wet),ints=d6.record(LIB,n,w2.invoke,cfg,d,start,world,r)
        diag=d4.read_diagnostic(LIB)
    finally:
        for name,k,args in reversed(init):configure(lib,name,k,*[None if t=='p' else 0 for t in k])
    check(not diag[4] and np.isfinite(x).all() and np.isfinite(cost).all(),'event and grid')
    lift=w2.measure(a,z,e,r,wet);w4.observe(a,z,e)
    actual=d6.totals(ints,z,e)
    l4.assess(a,z,servo,env[0]);h5.summarize(a,z,e,obs,effort,4,1.)
    check(np.all(correction[1:len(z),22]==MODE[sensor]),'observer mode')
    history=[]
    for ix,row in enumerate(x):
        t=int(row[248])
        if t==0:continue
        check(ix==len(history)and t>=8 and (not ix or flags&4),'event sequence')
        f=int(row[249]);pre=int(row[250]);valid=bool(row[252]);dec=int(row[251]) or -1
        check(np.array_equal(row[:100],np.r_[packet(e[t-8]),packet(e[t-1]),r[t].astype('f4'),f]),'causal prefix')
        if dec>=0:
            check(dec==t+4 and np.array_equal(row[100:196],
                  np.r_[packet(e[t+(2 if flags&1 else 1)]),packet(e[t+3])]),'event packets')
            check(np.argmax(row[196:199])==core.PRE.index(pre),'probe index')
        use=dec+hold if valid else -1
        if valid:
            a0=old[ix].copy()
            expected=q.c6.revise(a0,2)[:,7]+(cost[ix,:,4]if flags&8 else 0.)
            if t9 is not None and t9[0]&1:
                check(np.allclose(expected,t9[1][dec,20:26],atol=1.e-9,rtol=0),'legacy return telemetry')
                expected=t9[1][dec,26:32]
            check(np.allclose(expected,row[200:248].reshape(6,8)[:,7],atol=1.e-9,rtol=0),'return parity')
        info=dict(event=t,watch=f,decision=dec,consumed=use,pre=pre,selected=int(row[254])if valid else -1,
                  proposed=int(row[253])if valid else -1,control_us=float(z[t,116]),decision_us=float(row[255]))
        if t9 is not None and t9[0]&32 and valid:
            chosen=info['selected']
            legal=np.flatnonzero(row[200:248].reshape(6,8)[:,6]>.5)
            target=int(legal[min(len(legal)-1,int(t9[2][ix]*len(legal)))])
            check(chosen==(0 if row[271] else target),'exploration parity')
            info['selected']=0 if row[271] else int(t9[1][dec,38])
            policy.verify_actor(info,row,model,rule)
            info.update(greedy=info['selected'],selected=chosen,propensity=float(t9[1][dec,39]))
        else:policy.verify_actor(info,row,model,rule)
        info['timely']=bool(valid and not row[270] and not row[271] and
                             max(z[t,116],z[dec,116],row[255])<=2000.)
        history.append(info)
    check(len(history)<SLOTS,'overflow')
    initrow=history[0] if history else dict(event=-1,decision=-1,consumed=-1,pre=-1,selected=-1,watch=-1)
    t,b=initrow['event'],initrow['decision']
    timeok=bool(history and all(v['timely']for v in history))
    bad=[int(np.sum((lift[:,0]>=b)&(lift[:,0]<=u[0]))) for u in lift if u[7]==0 and b>=0 and u[0]>=b]
    off=-1
    if t>=0:
        f=initrow['watch']
        off=q.reserve_tick(ints[t:t+q.TICKS,[1-f,2+f],1].sum(1)/.002,t)
    pulse=np.flatnonzero(e[:,255]>0)
    for k in pulse:check(any(0<=k-u['event']<3-hold for u in history),'stimulus clock')
    a.update(events8=history,profile=world['name'],clock=clock,sensor=sensor,flags=flags,off_tick=off,
             projection_8ms=bool(flags&8),first_action=initrow['selected'],first_probe8=initrow['pre'],
             n_decisions=len(history),n_active=sum(h['pre']!=0 for h in history),policy_time_ok=timeok,
             bad_after_four=sum(v>4 for v in bad),bad_index=bad,pulse_ticks=len(pulse),
             applied_impulse=float(np.sum(extra[:len(z),7]*(extra[:len(z),0]==1))*.002),
             loaded15_m=actual['over15_m'],shear_J=actual['negative_work_J'],
             qualified_in_time=bool(a['qualified'] and timeok),
             utility=float(a['qualified']*(1.-.5*a['timing_loss'])),
             before_decision=core.hash_array(z[:b,:49]if b>=0 else z[:,:49]),
             before_probe=core.hash_array(z[:t,:49]if t>=0 else z[:,:49]),
             second_strip=list(patch),second_exposed=bool(long and np.any((z[:,0]>patch[0]+.3)&(wet[:,16:20].sum(1)>0))))
    for tag,threshold in [('05',.05),('20',.20)]:
        a['off8_'+tag]=q.reserve_tick(ints[t:t+q.TICKS,[1-f,2+f],1].sum(1)/.002,t,threshold) if t>=0 else -1
    if t>=0:
        a['prior_impulse_Ns']=float(e[t:t+4,128:168].reshape(-1,10,4)[:,:,f].sum()*.0002)
        a['contact_on_strip']=bool(wet[t:t+4,16+f].sum()>0)
        a['force_at_event']=d6.event(dict(a,**initrow),z,e,ints)
    a['event'],a['watch'],a['decision'],a['consumed']=t,initrow['watch'],b,initrow['consumed']
    from .j8_learn import target_tail
    y=horizons(b,z,e,r,lift,a['stop'])
    y[3:]=target_tail(lift,b,z[:,112:128],z[::5,19:21],r[::5],bool(a['stop']),e[:,57])
    return a,(z,e,r,wet,lift),x[:max(1,len(history))],cost[:max(1,len(history))],y

def configs(stage,learn=True):
    table={}
    def add(name,rule=NOMINAL,clock='blend',observer='force',flags=9):
        check(name not in table,'arm')
        table[name]=(rule,(clock,observer,flags))
    if stage=='tree':
        for j in range(3):
            for k in range(6):add(f'p{j}_k{k}',('fixed',j,k,0,0))
    elif stage=='base':
        for clock in ('instant','fifo','planned','blend'):
            for sensor in MODE:add(clock+'_'+sensor,clock=clock,observer=sensor)
    elif stage=='stress':
        for clock in ('instant','fifo','planned','blend'):add(clock,clock=clock)
    elif stage=='probe':
        for j in range(3):
            for mask in (0,1):
                add(f'raw{j}_{mask}',('rule',j,-1,mask,0))
                add(f'early{j}_{mask}',('rule',j,-1,mask,0),flags=8)
                if j:add(f'short{j}_{mask}',('rule',j,-1,mask,0),flags=11)
            for tag,mode,flag in [('screen',1,9),('old',2,1),('return',2,9)]:
                add(f'c{j}_'+tag,('rule',j,-1,0,mode),flags=flag)
    elif stage in ('online','route'):
        rep=4 if stage=='route'else 0
        add('origin',flags=9+rep)
        add('fixed',('fixed',None,None,0,0),flags=9+rep)
        add('react',('rule',0,-1,0,2),flags=9+rep)
        add('react_screen',('rule',0,-1,0,1),flags=9+rep)
        if learn:
            for kind in ['late','direct','short','one','ips','model']:
                for tag,mode in (('screen',1),('return',2)):
                    add(kind+'_'+tag,(kind,-1,-1,0,mode),flags=9+rep)
            add('knn',('knn',None,-1,0,0),flags=9+rep)
            add('late_old',('late',-1,-1,0,2),flags=1+rep)
            add('late_natural',('late',0,-1,0,2),flags=9+rep)
            if stage=='route':add('late_single',('late',-1,-1,0,2))
            else:
                for j in range(3):
                    add('see'+str(j),('visible',j,-1,0,0))
                    add('hide'+str(j),('blind',j,-1,1,0))
                for tag,sensor in [('late_dwell','dwell'),('late_pair','pair')]:
                    add(tag,('late',-1,-1,0,2),observer=sensor)
                add('late_planned',('late',-1,-1,0,2),clock='planned')
    else:raise ValueError(stage)
    return table

def pairs(stage,learn):
    if stage=='base':
        for s in MODE:
            for c,v in [('blend','fifo'),('blend','planned'),('blend','instant')]:
                yield c+'_'+s,v+'_'+s,'servo'
        for c in ('instant','fifo','planned','blend'):
            for s in ('dwell','pair'):yield c+'_'+s,c+'_force','observer'
    if stage=='stress':
        for arm in ('instant','planned','blend'):yield arm,'fifo','servo'
    if stage=='probe':
        for j in range(3):
            for k in ['raw','early']+(['short']if j else []):yield f'{k}{j}_0',f'{k}{j}_1','visible'
            if j:
                yield f'raw{j}_0','raw0_0','net'
                yield f'short{j}_0',f'raw{j}_0','dose'
            yield f'raw{j}_0',f'early{j}_0','timing'
            yield f'c{j}_return',f'c{j}_screen','return'
            yield f'c{j}_return',f'c{j}_old','risk'
    if stage in ('online','route'):
        yield 'react','react_screen','return'
        if not learn:return
        for ab in ['direct_return','short_return','one_return','ips_return','model_return',
                   'knn','origin','react','fixed','late_old','late_natural']:
            yield 'late_return',ab,'joint'
        for kind in ['late','direct','short','one','ips','model']:
            yield kind+'_return',kind+'_screen','return'
        if stage=='route':yield 'late_return','late_single','repeat'
        else:
            for j in range(3):
                yield f'see{j}',f'hide{j}','visible'
                if j:yield f'see{j}','see0','net'
            for tag in ['late_dwell','late_pair','late_planned']:yield tag,'late_return','transfer'

def panel(out,i,h,start,stage,models,learn=True):
    d,worlds,r=mission(i,stage=='route',stage=='stress')
    env=w2.sim.environment(LIB)
    cases=configs(stage,learn)
    cmds={};records={};windows={};aliases={};signals={};pre={};prefix={};targets=[];traces=[];shifts=[]
    for name,(rule,setting) in cases.items():
        put(out.parent/'live.json',dict(at=now(),stage=stage,field=h,arm=name,completed=len(records),planned=len(cases)))
        a,arrays,x,c,y=run(env,start,d,worlds[h],r,models,rule,setting,stage=='route')
        z,e,ref,wet,lifts=arrays
        u=z[:,37:49].copy()
        check(core.hash_array(u)==a['ctrl_hash'],'command identity')
        cmds[name]=u
        t=a['event'];tau=np.empty((0,12))
        if t>=0:
            sl=slice(t,t+q.TICKS)
            tau=q.servo_window(u[sl],z[sl,7:19],z[sl,25:37],env[0])
        windows[name]=tau
        a.update(variant=name,key=name,field=h,pre=a['first_probe8'],old_load_count=len(tau),
                probe_miss=any(v['probe_miss']for v in a['events8']),post_miss=any(v['post_miss']for v in a['events8']))
        for tag,threshold in [('05',.05),('20',.20)]:
            a['off_tick_'+tag]=a.pop('off8_'+tag)
        key=setting[:2]
        if d.get('t9'):
            # Group comparisons only when prior controller and state contracts coincide.
            key=key+(setting[-1]&14,)
        ident=(t,a['before_probe'],core.hash_array(x[0,:100]))
        check(prefix.setdefault(key,ident)==ident,'information at trigger')
        if stage=='tree':
            check(a['event']<0 or a['pre']==core.PRE[rule[1]],'forced probe')
            old=(a['before_decision'],core.hash_array(x[0,:248]),a['consumed'])
            check(pre.setdefault(rule[1],old)==old,'causal tree')
            check(a['consumed']<0 or a['first_action']==rule[2],'forced program missed')
        # A reused trajectory must match every saved plant channel except wall-clock profiling.
        import hashlib
        sig=hashlib.sha256()
        for v in [z[:,:116],z[:,117:],e,ref,wet,lifts]:sig.update(v.tobytes())
        alias=aliases.setdefault(sig.digest(),name)
        a['saved_as']=alias
        a['trajectory_sha256']=(w2.store_trace(out/(name+'.npz'),*arrays) if alias==name else records[alias]['trajectory_sha256'])
        a['event_index']=len(traces)
        records[name]=a;signals[name]=x
        traces.append(np.pad(x,((0,SLOTS-len(x)),(0,0))))
        shifts.append(np.pad(c,((0,SLOTS-len(c)),(0,0),(0,0))))
        targets.append(y)
    effects=[]
    for arm,ref,why in pairs(stage,learn):
        a,b=records[arm],records[ref]
        if why=='return' and not any(u['probe_miss']for u in (a,b)):
            check(all(np.array_equal(signals[arm][0,k],signals[ref][0,k])
                  for k in [slice(0,199),slice(200,248),slice(256,262)]),'shared first menu')
        effect=q.compare(a,b,cmds[arm],cmds[ref],windows[arm],windows[ref],why)
        effects.append(effect)
    file=out/'trace.npz'
    np.savez_compressed(file,events=np.stack(traces),midpoint=np.stack(shifts),y=np.stack(targets),arms=list(cases))
    return dict(parent=i,field=h,mission=d,material=worlds[h],rows=list(records.values()),comparisons=effects,
                digest=sha(file),physical=len(records),saved=len(aliases))
