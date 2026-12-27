"""Actuator-aligned U6 trials. The cause packet, a scheduled lift, and the actual response use separate clocks."""
from .common import ROOT, read, check, put, now, sha
from . import c6_choice as c6, u5_drive as driver, h5, l4, d6, w2, j4_core as core, z5_policy as policy
from p09.reward import scoped
from pathlib import Path
from types import SimpleNamespace
import ctypes as ct
import numpy as np


PLAN=ROOT/'experiments/terrain_memory/p14/u6-protocol.json'
CFG=read(PLAN)
PARENTS=range(*CFG['parent_range'])
LIB=ROOT/'work/queuedU6/w2_trot.so'
scene=scoped(driver.scene,TRAIN=PARENTS)
BW=CFG['go2_weight_N']
TICKS=round(CFG['record_seconds']/.002)
PRIMARY=(CFG['base_clock'],CFG['sensor'])
ORIGIN=('fixed',0,0,0,0)


def configs(learned):
    """Each group of policies at a common clock and observer shares a reference prefix."""
    out={}
    def add(k,s,group=PRIMARY):
        check(k not in out,'duplicate')
        out[k]=(*group,s)
    if not learned:
        add('origin',ORIGIN)
        for sensor in ['right','balance','force_only']:
            for clock in ['instant','fifo','planned']:
                if (clock,sensor)!=PRIMARY:add(clock+'_'+sensor,ORIGIN,(clock,sensor))
        add('blend_force_only',ORIGIN,('blend','force_only'))
        for j in range(3):
            if j:add('stimulus'+str(j),('fixed',j,0,0,0))
            for k in range(2):add(f'rule_{j}_{k}',('rule',j,-1,k,0))
            if j!=1:
                for k,how in [(1,'screen'),(2,'return')]:add(f'rule_{j}_{how}',('rule',j,-1,0,k))
    else:
        # No independent row is selected by its test outcome. Frozen 2-of-6 models only.
        for k,s in policy.variants(True).items():
            if k not in ('origin','grip')and not k.startswith('rule'):add(k,s)
        for k,how in [(1,'screen'),(2,'return')]:
            add('direct_'+how,('direct',-1,-1,0,k))
            for clock,sensor in [('instant','balance'),('planned','balance'),('instant','force_only'),('fifo','force_only')]:
                add(f'{clock}_{sensor}_multi_{how}',('multi',-1,-1,0,k),(clock,sensor))
    return out


def contrasts(learned):
    if not learned:
        for tag in ['right','balance','force_only']:
            a='origin'if tag=='force_only'else 'planned_'+tag
            yield a,'fifo_'+tag,'servo'
            yield 'fifo_'+tag,'instant_'+tag,'delay'
        yield 'blend_force_only','origin','servo_kind'
        for ref in ['balance','right']:yield 'origin','planned_'+ref,'sensor'
        yield 'stimulus1','origin','mechanical'
        yield 'stimulus2','stimulus1','mechanical'
        for j in range(3):
            yield f'rule_{j}_0',f'rule_{j}_1','visible'
            if j:
                yield f'rule_{j}_0','rule_0_0','net'
                yield f'rule_{j}_1','rule_0_1','masked'
            if j!=1:
                yield f'rule_{j}_screen',f'rule_{j}_0','screen'
                yield f'rule_{j}_return',f'rule_{j}_screen','return'
    else:
        yield 'multi_return','fixed','joint'
        yield 'multi_return','direct_return','B_under_C'
        for k in ['one','direct','ips','constant','knn','fixed']:yield 'multi',k,'rank'
        for j in range(3):
            yield f'multi_p{j}',f'masked_p{j}','visible'
            if j:
                yield f'multi_p{j}','multi_p0','net'
                yield f'masked_p{j}','masked_p0','masked'
        for algo in ['direct','multi']:
            yield algo+'_screen',algo,'screen'
            for s in ['', '_p0','_p2']:yield algo+s+'_return',algo+s+'_screen','return'
        for prefix in ['instant_balance','planned_balance','instant_force_only','fifo_force_only']:
            yield prefix+'_multi_return',prefix+'_multi_screen','return'
        for tail in ['_multi_return','_multi_screen']:
            yield tail[1:],'fifo_force_only'+tail,'servo'
            yield 'fifo_force_only'+tail,'instant_force_only'+tail,'delay'
            yield tail[1:],'planned_balance'+tail,'sensor'
            yield tail[1:],'instant_balance'+tail,'transfer'


def reserve_tick(f,t,threshold=.10,n=2):
    """First of n fully observed 2 ms intervals below the old pair threshold. Diagnostic only."""
    check(n>=1 and threshold>0,'threshold')
    if t<0 or len(f)<n:return -1
    ok=np.asarray(f)<threshold*BW
    seq=np.convolve(ok.astype(int),np.ones(n,dtype=int),mode='valid')
    return t+int(np.argmax(seq==n)) if np.any(seq==n) else -1


def observe(a,z,e,log,mode,decimation):
    # force_only uses corrected inertia and raw acceleration in different parts of the estimator.
    # H5 checks those identities, while U5's unmodified H4 check assumes both were identical.
    r=log[1:len(z)]
    check(np.isfinite(r).all() and np.all(r[:,29]==mode)and np.all(r[:,28]==1),'strict endpoint')
    a.update(packets=len(r),no_substep_access=True,endpoint_mode=mode)


physical=scoped(driver.evidence,h4=SimpleNamespace(measures=observe))


def run(env,start,d,world,ref,models,settings):
    clock,sensor,rule=settings
    hold,lead=CFG['comparators'][clock]
    code=h5.CFG['modes'].index(sensor)+1
    mode=min(code,2)
    check(code in [1,2,4] and (hold,lead) in [(0,0),(1,0),(1,3),(1,5)],'settings')
    par=policy.parameters(models,rule)
    dll=ct.CDLL(str(LIB))
    n=len(ref)
    motion=np.zeros((n,32));internal=np.zeros((n,24));servo=np.zeros((n,60));effort=np.zeros((n,24))
    before=np.zeros((6,8))
    for f,args in [(dll.l4_set,[ct.c_int,ct.c_void_p]),(dll.h4_set,[ct.c_int,ct.c_void_p]),
                   (dll.h5_set,[ct.c_int]),(dll.h5_stress,[ct.c_double,ct.c_void_p]),
                   (dll.c5_set,[ct.c_void_p]),(dll.c6_set,[ct.c_int,ct.c_void_p])]:
        f.argtypes=args;f.restype=None
    dll.l4_set(lead,servo.ctypes.data);dll.h4_set(mode,motion.ctypes.data)
    dll.h5_set(int(code==4));dll.h5_stress(1.,effort.ctypes.data)
    dll.c5_set(internal.ctypes.data);dll.c6_set(2,before.ctypes.data)
    try:
        val,ints=d6.record(LIB,n,core.rollout,env,start,d,world,ref,par,hold,LIB)
    finally:
        dll.l4_set(0,None);dll.h4_set(0,None);dll.h5_set(0);dll.h5_stress(1.,None)
        dll.c5_set(None);dll.c6_set(0,None)
    a,z,e,r,wet,lifts,trace,_=val
    physical(a,z,e,ints,motion,internal,mode)
    h5.summarize(a,z,e,motion,effort,code,1.)
    l4.assess(a,z,servo,env[0])
    policy.verify_actor(a,trace,models,rule)
    t,f=a['event'],a['watch']
    if a['consumed']>=0:
        check(a['consumed']==a['decision']+hold and
              np.allclose(c6.revise(before,2),trace[200:248].reshape(6,8),rtol=0.,atol=1.e-10),'guard')
    pulses=np.flatnonzero(e[:,255]>0.)
    check(not len(pulses)or (t>=0 and min(pulses)>=t and max(pulses)+hold<t+3),'last effective pulse')
    check(a.get('stimulated_ticks',0)==len(pulses) and a['probe_internal_ticks']<=len(pulses),'probe clock')
    old=np.zeros(TICKS);count=0
    if t>=0:
        check(f in (0,1),'opposite diagonal')
        count=min(TICKS,len(ints)-t)
        # D6 stores the integral in N s. This diagnostic is computed after the run.
        old[:count]=ints[t:t+count,[1-f,2+f],1].sum(1)/.002
        check(old.min()>=-1.e-9,'load')
        if a['decision']>=0:check(a['decision']==t+4,'causal decision')
    off=reserve_tick(old[:count],t,CFG['low_load_bw'],CFG['low_load_ticks'])
    stale=reserve_tick(old[:count],t,.05,2)
    early=reserve_tick(old[:count],t,.20,2)
    timely=bool(a['on_time'] and not a['probe_miss']and not a['post_miss'] and a['control_tick']<=2000.)
    a.update(clock=clock,sensor=sensor,policy_time_ok=timely,parameter_sha256=core.hash_array(par),old_load_count=count,
             off_tick=off,off_tick_05=stale,off_tick_20=early,
             before_physical_loss=bool(timely and off>=0 and off>a['consumed']),
             reserve_at_choice_N=float(old[4]) if count>4 else None,
             applied_probe=[int(p+hold)for p in pulses],first_new_packet=core.hash_array(trace[100:148]),
             second_new_packet=core.hash_array(trace[148:196]))
    return a,z,e,r,wet,lifts,np.r_[trace,before.flatten()],old


def servo_window(u,q,v,m):
    """Clipped PD torque at the start of each interval, before substep integration."""
    return np.clip(60.*(u-q)-5.*v,*m.actuator_forcerange.T)


def compare(a,b,ua,ub,win_a,win_b,why):
    check(a['input_sha']==b['input_sha'] and a['profile']==b['profile'],'assignment')
    n=min(len(ua),len(ub))
    hits=np.flatnonzero(np.any(ua[:n]!=ub[:n],axis=1))
    first=int(hits[0])if len(hits)else -1
    if first<0:
        check(len(ua)==len(ub)and all(a[k]==b[k]for k in ('stop','steps','slip_m','work_J','rmse')),'dynamics')
    t=a['event']
    causal=why in ('return','screen','visible')
    aligned=bool(t>=0 and t==b['event'] and a['hold']==b['hold'] and a['clock']==b['clock'] and
                 a['sensor']==b['sensor'])
    matching=bool(aligned and a['before_decision']==b['before_decision'] and a['pre']==b['pre'])
    budget=bool(a['policy_time_ok']and b['policy_time_ok'])
    miss=any(v['probe_miss']or v['post_miss']for v in (a,b))
    legal=bool(a['consumed']>=0 and b['consumed']>=0)
    if causal and not miss:
        check(a['event']==b['event']and a['before_decision']==b['before_decision']and
              a['consumed']==b['consumed'],'same-prefix decision')
        check(first<0 or (matching and legal and first>=a['consumed']),'change before actuation')
    if aligned and first>=0:check(first>=t+a['hold'],'effect before command leaves queue')
    def mark(k):
        q=[v[k]for v in (a,b)]
        return min(q) if min(q)>=0 else -1
    grant=mark('first_unloading');off=mark('off_tick')
    ticks=min(a['old_load_count'],b['old_load_count'])
    onset=-1
    if aligned and ticks:
        idx=np.flatnonzero(np.max(abs(win_a[:ticks]-win_b[:ticks]),axis=1)>=CFG['actuator_threshold_Nm'])
        if len(idx):
            onset=t+int(idx[0])
            check(first>=0 and onset>=first,'unattributed torque divergence')
    before=bool(aligned and legal and budget and 0<=first<grant)
    strong=bool(before and 0<=onset<min(grant,off))
    gain=bool(a['qualified']and not b['qualified'])
    loss=bool(b['qualified']and not a['qualified'])
    return dict(arm=a['variant'],reference=b['variant'],question=why,prefix=matching,aligned=aligned,
        timing_ok=budget,miss=miss,legal=legal,first_command=first,first_torque_gap=onset,
        earliest_lift=grant,earliest_loss=off,both_loss_observed=off>=0,
        before_lift=before,at_lift=bool(budget and legal and aligned and first>=0 and first==grant),
        before_both=strong,high_threshold=bool(before and 0<=onset<min(grant,mark('off_tick_20'))),
        low_threshold=bool(before and 0<=onset<min(grant,mark('off_tick_05'))),
        gain=gain,damage=loss,strict_change=int(gain)-int(loss),utility_delta=a['utility']-b['utility'],
        qualified_rescue=bool(why=='return' and matching and gain and strong),
        qualified_damage=bool(why=='return' and matching and loss and strong))


def matrix(dest,i,h,start,models,learned):
    """Every action runs closed-loop, including assignments with no deadline or no exposure."""
    d,worlds,r=scene(i);env=w2.sim.environment(LIB);m=env[0]
    proofs=[];choices=configs(learned);first={};clocks=[];reserves=[];torques=[];control={};old={}
    for name,setting in choices.items():
        put(dest/'live.json',dict(at=now(),parent=i,field=h,completed=len(proofs),active=name,total=len(choices)))
        a,z,e,ref,wet,lifts,trace,f=run(env,start,d,worlds[h],r,models,setting)
        pair=setting[:2]
        t=a['event']
        if pair not in first:first[pair]=(t,a['before_packet'],trace[:100].copy(),trace[100:148].copy(),a['decision'])
        p,hash0,x,y,b=first[pair]
        check(p==t and a['before_packet']==hash0 and np.array_equal(x,trace[:100]),'old packet')
        if a['hold'] and b>=0 and a['decision']>=0:
            # At 2 ms the earliest command has yet to affect the plant.
            check(np.array_equal(trace[100:148],y),'early packet crossed the actuator queue')
        a.update(key=name,variant=name,field=h,actor_trace=len(proofs),force_signal=worlds[h])
        if a['consumed']>=0:
            mask=trace[200:248].reshape(6,8)
            a['allowed']=list(c6.effective(mask))
            a['newly_allowed']=sorted(set(a['allowed'])-set(c6.effective(trace[272:].reshape(6,8))))
        sig=(a['ctrl_hash'],core.hash_array(e[:,:12]),core.hash_array(e[:,24:35]),core.hash_array(z[:,73:88]))
        if sig in old:
            item=old[sig]
            check(all(a[k]==item[k]for k in ('ticks','steps','work_J','slip_m','stop','qualified')),'identical')
            a.update(saved_as=item['key'],trajectory_sha256=item['trajectory_sha256'])
        else:
            a.update(saved_as=name,trajectory_sha256=w2.store_trace(dest/(name+'.npz'),z,e,ref,wet,lifts))
            old[sig]=a
        u=z[:,37:49].copy();control[name]=u
        check(core.hash_array(u)==a['ctrl_hash'],'applied command hash')
        tau=np.zeros((TICKS,12))
        if t>=0:
            span=slice(t,t+a['old_load_count'])
            tau[:a['old_load_count']]=servo_window(u[span],z[span,7:19],z[span,25:37],m)
        proofs.append(a);clocks.append(trace);reserves.append(f);torques.append(tau)
    table={r['key']:r for r in proofs}
    pairs=[]
    for key,ref,why in contrasts(learned):
        a,b=table[key],table[ref];ia=a['actor_trace'];ib=b['actor_trace']
        result=compare(a,b,control[key],control[ref],torques[ia],torques[ib],why)
        if why in ['screen','return','visible'] and result['prefix']:
            check(np.array_equal(clocks[ia][:199],clocks[ib][:199]),'causal information parity')
        if why in ['screen','return']and result['prefix']and not result['miss']:
            for sl in [slice(200,248),slice(256,262),slice(272,None)]:
                check(np.array_equal(clocks[ia][sl],clocks[ib][sl]),'same raw ranking and feedback')
        pairs.append(result)
    trace=dest/'trace.npz'
    np.savez_compressed(trace,actor=np.stack(clocks),old=np.stack(reserves),torque=np.stack(torques))
    return dict(parent=i,field=h,assignment=d,physical=len(proofs),saved=len(old),
                rows=proofs,comparisons=pairs,learned=learned,source=sha(trace))
