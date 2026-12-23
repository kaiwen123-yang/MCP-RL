"""Frozen within-parent contrasts for local motion. Includes absent entry and null effects."""
from .motion import acquire, fork_one, put, read, now, sha, save, check, np, hashlib
from .pilot import Transfer,Scene

def conditions(stage,parent,block):
    if stage==2:
        family=('weak','slip','threshold')[(parent-14112)//16]
        for h in range(2):
            for i,a in enumerate((0.,.12)):
                yield f'h{h}a{i}',family,h,a,26,None,None,('preset','read')
    elif stage==3:
        for h in range(2):
            for cut in (20,26,30):
                yield f'h{h}c{cut}','weak',h,.12,cut,None,None,('preset','read')
    elif stage==4:
        for loss in (10,20,26,34,42):
            yield f'l{loss}','drop',1,(-.12,0.,.12)[block],26,loss,None,('nominal','recover')
    else:
        check(stage==5,'unknown pilot')
        for delay in ((0,5),(10,20),(40,-1))[block]:
            tag='measured' if delay==-1 else str(delay)
            yield 'd'+tag,'weak',parent%2,.12,26,None,delay,('fixed','screen','feedback')

def score(path,meta,p,origin):
    value=dict(followup='not_a_recovery_trial')
    if p['loss'] is not None:
        if p['trigger'] is None or p['delta'] is None:return dict(followup='no_exposure')
        start=p['delta']
        lifts=read(path/'events.json')['lifts']
        # Liftoff confirmation is stamped by time_s, not the earlier plan commit.
        ts=[float(e['time_s']) for e in lifts if e['time_s']>start]
        value=dict(followup='terminated' if meta['stop'] else 'insufficient_horizon',
                   later_swaps=len(ts),recovered=False if meta['stop'] else None,
                   complete4s=bool(not meta['stop'] and (origin+meta['ticks'])*.002>=start+4.))
        if len(ts)>=2:
            j=int(round(ts[1]*500))-origin
            if 0<j and j+1000<=meta['ticks']:
                with np.load(path/'motion.npz') as data:
                    xy=data['physical'][:,1:3]
                    u=data['ref'][j:j+1000]
                    progress=float((np.diff(xy[j-1:j+1000],axis=0)*u[:,1:3]).sum()/(.002*u[:,3].sum()))
                value.update(followup='measured',second_lift_s=ts[1],recovery_progress=progress,
                    recovered=bool(not meta['stop'] and not meta['hard']['bad_ticks'] and progress>=.5))
    return value

def paired(path1,path2,t,origin,physical_event=False):
    """Compare all past physical rows and arrived PD9, then the actual port and force."""
    with np.load(path1/'motion.npz') as a,np.load(path2/'motion.npz') as b:
        x,y=a['physical'],b['physical']
        n=min(len(x),len(y))
        # t marks the earliest possible changed control/physical interval.
        # Ground may change inside a tick. A clocked command cannot change until the next tick.
        i=None if t is None else (np.floor(500*t+1.e-7) if physical_event else np.ceil(500*t-1.e-7))
        j=n if i is None else max(0,min(n,int(i)-origin))
        equal=((i is not None or len(x)==len(y)) and np.array_equal(x[:j],y[:j]) and all(np.array_equal(a[key][:j],b[key][:j],equal_nan=True)
            for key in ('ref','force_estimate','ready')))
        def diff(v,start,stop):
            z=np.max(abs(x[:n,start:stop]-y[:n,start:stop]),axis=1)
            ix=np.flatnonzero(z>1.e-9)
            return {v+'_first':int(ix[0]+origin) if len(ix) else None,v+'_peak':float(max(z,default=0.))}
        return dict(equal=bool(equal),prefix_ticks=j,compared_ticks=n,
            **diff('command',38,50),**diff('grf',74,86))

def execute(out,stage,parent,block,n=None):
    # Four seconds from perturbation for recovery, including the lead-in.
    if n is None:n=2250 if stage==4 else 2000
    bend=(1 if (parent//2)%2 else -1) if stage==5 else (1 if parent%2 else -1)
    w,spec,stamp=acquire(out,parent,True)
    context=dict(stage=stage,parent=parent,block=block,bend=bend)
    if not w:
        res=dict(status='no_entry',reason=stamp['reason'],physical=0,**context)
        put(out/'control.json',res)
        return res
    origin=w.ticks
    paths={}
    pairs=[]
    grid=list(conditions(stage,parent,block))
    total=sum(len(r[-1])for r in grid)
    for group,family,h,front,cut,loss,delay,modes in grid:
        for mode in modes:
            arm=group+'_'+mode
            put(out/'live.json',dict(phase=arm,at=now(),completed=len(paths),planned=total))
            p=Transfer(arm,mode,front,cut,delay)
            r=fork_one(w,spec,stamp,out,arm,bend,n,p,Scene(family,h,loss))
            path=out/('run-'+arm)
            doc=read(path/'pilot.json')
            metrics={k:r[k] for k in ('ticks','steps','success','progress_m','ratio','target_m','lifts',
                   'stop','slip_m','work_J','peak_N','ctrl_hash','trace_hash','overtime2','overtime20')}
            paths[arm]=dict(**metrics,**doc,**score(path,r,doc,origin),motion=sha(path/'motion.npz'))
            print('pilot',parent,arm,r['ticks'],doc['area_Ns'],r['stop'],flush=True)
            def contrast(v,kind,bound):
                result=paired(out/('run-'+v),path,bound,origin,physical_event=kind=='hidden')
                pairs.append(dict(left=v,right=arm,kind=kind,bound_s=bound,**result))
            start=doc['start']
            if mode!=modes[0]:
                base=group+'_'+modes[0]
                legal=(start+cut*.001 if start is not None else None)
                if stage==4:
                    legal=(doc['choice']['tick']*.002 if doc['choice'] is not None else None)
                contrast(base,'decision',legal)
            if stage in (2,3) and h:
                contrast('h0'+arm[2:],'hidden',doc['delta'])
            if stage==2 and 'a1' in group:
                contrast(arm.replace('a1','a0'),'loading',start)
    good=all(d['equal'] for d in pairs)
    save(out/'contrasts.json',dict(**context,origin=origin,rows=paths,pairs=pairs))
    res=dict(status='compared',**context,physical=len(paths),steps=sum(r['steps']for r in paths.values()),
        matched=good,blocked=not good,reason=None if good else 'unmatched causal prefix',
        entry_sha=sha(out/'entry-search.npz'),contrasts=sha(out/'contrasts.json'),
        count_effects=sum(d['command_first'] is not None for d in pairs if d['kind']=='decision'),
        count_exposed=sum(r['delta'] is not None for r in paths.values()))
    put(out/'control.json',res)
    return res
