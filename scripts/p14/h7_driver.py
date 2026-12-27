"""Re-use the K7 compiled state update in instantaneous H5 and queued U6/B5 control paths."""
from .common import ROOT,BASE,POOL,read,check,put,sha,now
from . import j2,h5,u6_control as c,u6,b5,w2
from p09.reward import scoped
from types import SimpleNamespace
import numpy as np
import ctypes as ct

PLAN=ROOT/'experiments/terrain_memory/p14/h7-protocol.json'
CFG=read(PLAN)
LIB=ROOT/'work/observerH7/w2_trot.so'
ACTOR=ROOT/'work/observerHU7/w2_trot.so'
owners={'stress':h5,'rule':u6,'learned':b5}


def root(mod):
    version=CFG[mod.LABEL[3:]]
    return BASE/('MCP-RL-p04-'+version[:12])/'work/p04'


def received(mod,k):
    base=root(mod);p=base/mod.LABEL/'accepted'/(k+'.json')
    if p.is_file():return True
    return read(base/mod.LABEL/'status.json')['tasks'][k]['stage'] in ['blocked','error','not_selected']


def signed(mod,k):
    base=root(mod);version=CFG[mod.LABEL[3:]]
    a=read(base/mod.LABEL/'accepted'/(k+'.json'))
    check(a['source']==version and a['result']==sha(base/k/'result.json')and a['lease']==sha(POOL/(k+'.json')),'source')
    return j2.signed(base,version,k)


def initial(mod,k,source):
    if not source['entered']:return None
    f=root(mod)/k/'integration.npz'
    check(sha(f)==source['state'],'identical start')
    with np.load(f)as z:return z['q0'],z['state']


def measured(lib,mode,n,fn,*args):
    obs=np.zeros((n,24))
    handle=ct.CDLL(str(lib)).k7_set
    handle.argtypes=[ct.c_int,ct.c_void_p];handle.restype=None
    handle(mode,obs.ctypes.data)
    try:vals=fn(*args)
    finally:handle(0,None)
    a,z,e=vals[:3]
    log=obs[1:len(z)]
    check(len(log)>0 and np.isfinite(log).all() and np.all(log[:,22]==mode),'observer record')
    check(np.max(abs(log[:,:3]+log[:,9:12]-e[1:,:3]))<1.e-10,'state injection')
    check(np.max(abs(log[:,9:12]))<=.045*.14+1.e-9 and
          np.min(log[:,15])>=0. and np.max(log[:,15])<=1.+1.e-10,'velocity bound')
    alt=e[1:,:3]-log[:,3:6]
    idx=np.flatnonzero((alt!=0.).any(1))
    cstep=1+int(idx[0])if len(idx)else None
    a.update(k7_rule=mode,first_update=cstep,changed_ticks=int(len(idx)),
             beta_mean=float(log[:,13].mean()),active_effective=float(np.mean(log[:,15]>.05)),
             active_original=float(np.mean(log[:,12]>.05)),availability_gap=float(np.mean(log[:,15]-log[:,12])),
             peak_observer_change=float(np.max(abs(alt))),different_kinematic=float(np.mean((abs(alt)>1.e-8).any(1))),
             bounded_step_max=float(np.max(abs(log[:,9:12]))))
    # A compact diagnostic record distinct from the saved plant state.
    return vals,np.ascontiguousarray(np.c_[alt,log[:,12:16],log[:,20:22]],dtype='f4')


def first(u,v):
    n=min(len(u),len(v))
    indices=np.flatnonzero(np.any(u[:n]!=v[:n],axis=1))
    check(len(indices)>0 or len(u)==len(v),'end mismatch without command difference')
    return int(indices[0])if len(indices)else None


def compare(a,command,old,source):
    check(a['input_sha']==old['input_sha']and a['profile']==old['profile'] and
          a['parent']==old['parent'] and a['clock']==old['clock'] and a['speed']==old['speed'],'same assignment')
    check(sha(source)==old['trajectory_sha256'],'old trace')
    with np.load(source)as z:q=z['command']
    check(c.core.hash_array(q)==old['ctrl_hash'] and c.core.hash_array(command)==a['ctrl_hash'],'command hashes')
    delta=first(command,q)
    clean=not any(v.get('probe_miss')or v.get('post_miss')for v in [old,a])
    if clean and delta is not None:
        check(a['first_update']is not None and a['first_update']+a['hold']<=delta,'change before correction')
    if delta is None:
        check(all(a[k]==old[k]for k in ['ticks','stop','steps','slip_m','work_J','progress_m','rmse']),'same motion')
    a.update(original_key=old['key'],original_sha=old['trajectory_sha256'],first_motion_change=delta,
             comparable_budget=clean,shifted=delta is not None,
             moved_event=a['event']!=old['event'],gain=a['qualified']and not old['qualified'],
             harm=old['qualified']and not a['qualified'],new_stop=bool(old['completed']and not a['completed']))


def match_existing(file,receipt,z,e,ref,wet,lifts):
    """The old trace is usable only when all recorded motion signals agree, apart from CPU timing."""
    check(sha(file)==receipt['trajectory_sha256'],'motion receipt')
    with np.load(file)as data:
        slots={'state':z[::5,:37],'command':z[:,37:49],'ref':ref[::5],
            'checks':z[:,112:128],'events':z[:,73:88],'loads':e[:,12:16],
            'estimate':e[:,:12],'clock':e[:,24:35],'history':e[:,240:256],
            'correction':e[:,224:240],'foot':z[::5,100:112],'patch':e[:,36:61],
            'boundary':e[:,180:191],'material':wet,'lifts':lifts}
        check(set(data.files)==set(slots)|{'stride'}and int(data['stride'])==5,'motion slots')
        for key,v in slots.items():
            base=data[key];new=v.astype(base.dtype)
            if key=='checks':
                base=np.delete(base,4,axis=1);new=np.delete(new,4,axis=1)
            if not np.array_equal(base,new):return False
    return True


def stress(out,i,g):
    route=signed(h5,h5.entry(i));k=h5.job(i,g);old=signed(h5,k)
    start=initial(h5,h5.entry(i),route)
    if start is None:
        check(not old['entered'],'prior entry');return dict(parent=i,entered=False,rows=[],physical=0)
    env=w2.sim.environment(LIB);d=h5.design(i)
    check(d==old['mission']and len(old['rows'])==36,'original mission')
    index={(a['profile'],a['scale'],a['variant']):a for a in old['rows']}
    rows=[];ref=w2.commands(d,h5.CFG['ticks'])
    for profile in h5.CFG['surfaces'][2*g:2*g+2]:
        for scale in h5.CFG['scale']:
            for method,(source,mode)in CFG['observer'].items():
                b=index[profile,scale,source]
                key=profile+'_'+b['clock']+'_'+method
                put(out/'live.json',dict(at=now(),phase=key,completed=len(rows),planned=24))
                result,diag=measured(LIB,mode,len(ref),scoped(h5.trial,LIB=LIB),env,d,start,ref,profile,scale,source)
                a,z,e,r,wet,lifts,_=result
                compare(a,z[:,37:49],b,root(h5)/k/(b['key']+'.npz'))
                f=out/(key+'-observer.npz');np.savez_compressed(f,correction=diag)
                reused=not a['shifted'] and match_existing(root(h5)/k/(b['key']+'.npz'),b,z,e,r,wet,lifts)
                motion=b['trajectory_sha256']if reused else w2.store_trace(out/(key+'.npz'),z,e,r,wet,lifts)
                a.update(key=key,source_job=k,variant=method,method=method,source_observer=source,
                    observer_sha256=sha(f),reused_motion=b['key']if reused else None,trajectory_sha256=motion)
                rows.append(a)
    return dict(parent=i,entered=True,state=route['state'],source=k,group=g,rows=rows,physical=len(rows))


def configs(use):
    names=CFG['learned']if use else CFG['rule']
    options=b5.c.configs()if use else c.configs(False)
    selected={k:options[k]for k in names}
    check(all(rule[:2]==('planned','force_only')for rule in selected.values()),'same sensor and delay')
    return selected


def pairs(use):
    all_pairs=b5.c.contrasts()if use else c.contrasts(False)
    keys=configs(use)
    return [(a,b,why)for a,b,why in all_pairs if a in keys and b in keys]


def actor_models():
    from . import c6,u5
    a=signed(b5,b5.PACK);b=c6.signed(u5.PACK)
    check(a['reference']==b['digest']and b['enabled'],'old models')
    result={}
    for f,k in [(root(b5)/b5.PACK/'joint.npz',a['digest']),(c6.UP/u5.PACK/'policy.npz',b['digest'])]:
        check(sha(f)==k,'models')
        with np.load(f)as z:result.update({k:z[k]for k in z.files})
    return result


def one(out,i,h,start,params,use,rule,prior=None,folder=None):
    traces=[];reused={}
    def store_trace(dst,z,e,ref,wet,lifts):
        if prior is not None:
            old=prior[dst.stem]
            if (c.core.hash_array(z[:,37:49])==old['ctrl_hash'] and
                match_existing(folder/(old['saved_as']+'.npz'),old,z,e,ref,wet,lifts)):
                reused[dst.stem]=old['saved_as']
                return old['trajectory_sha256']
        return w2.store_trace(dst,z,e,ref,wet,lifts)
    api=SimpleNamespace(sim=w2.sim,store_trace=store_trace)
    def call(env,initial,d,world,r,models,settings):
        vals,t=measured(ACTOR,rule,len(r),scoped(c.run,LIB=ACTOR),env,initial,d,world,r,models,settings)
        traces.append(t)
        return vals
    make=scoped(c.matrix,scene=b5.c.scene if use else c.scene,configs=configs,contrasts=pairs,run=call,LIB=ACTOR,w2=api)
    q=make(out,i,h,start,params,use)
    unique={}
    for a,signal in zip(q['rows'],traces,strict=True):
        ident=c.core.hash_array(signal)
        if ident not in unique:
            unique[ident]=a['key']
            np.savez_compressed(out/(a['key']+'-observer.npz'),correction=signal)
        f=out/(unique[ident]+'-observer.npz')
        a.update(correction_file=f.name,observer_sha256=sha(f),reused_motion=reused.get(a['saved_as']))
    return q


def online(out,i,use):
    mod=b5 if use else u6
    key=mod.job(i);prev=signed(mod,key);source=root(mod)/key
    start=initial(mod,key,prev)
    if start is None:return dict(parent=i,entered=False,rows=[],groups=[],physical=0)
    models=actor_models()if use else {}
    entries=[];n=0
    for h in range(4):
        before=prev['groups'][h];raw={r['variant']:r for r in before['rows']}
        for name,rule in CFG['policy_observers'].items():
            loc=f'{name}-{h}'
            d=out/loc;d.mkdir()
            put(out/'live.json',dict(at=now(),phase=loc,completed=n,planned=8*len(configs(use))))
            original=source/('field-'+str(h))
            q=one(d,i,h,start,models,use,rule,raw,original)
            check(q['assignment']==before['assignment'],'same action context')
            for r in q['rows']:
                old=raw[r['variant']]
                check(r['parameter_sha256']==old['parameter_sha256']and r['force_signal']==old['force_signal'],'actor and ground')
                path=original/(r['reused_motion']+'.npz')if r['reused_motion']else d/(r['saved_as']+'.npz')
                check(sha(path)==r['trajectory_sha256'],'compiled trace')
                with np.load(path)as v:cmd=v['command']
                compare(r,cmd,old,source/('field-'+str(h))/(old['saved_as']+'.npz'))
                r.update(source_job=key,method=name)
            entries.append(dict(q,observer=name,folder=loc))
            n+=q['physical']
    return dict(parent=i,entered=True,state=prev['state'],source=key,groups=entries,physical=n)
