"""Salvage unsealed heads and partial fields. Restore only identified programs.
Lost timing or force telemetry is never counted as a timely recovery."""
from .common import *
from . import j8_plant as p,r8_checkpoint as cp,r8_salvage as rs
import numpy as np

def first(a,b):
    n=min(len(a),len(b))
    d=np.flatnonzero((a[:n]!=b[:n]).any(1))
    return int(d[0]) if len(d) else -1

def mixed(out,i,h,start,stage,models,learned,prior):
    long=stage=='route'
    d,ws,r=p.mission(i,long,stage=='stress')
    cases=p.configs(stage,learned)
    env=p.w2.sim.environment(p.LIB)
    aliases={};rows={};cmd={};tr=[];targets=[];costs=[];n=0
    for j,(name,(rule,setting))in enumerate(cases.items()):
        put(out.parent/'live.json',dict(stage=stage,at=now(),field=h,completed=j,arm=name,planned=len(cases)))
        src=None;arm=None;record=None
        for old in prior:
            marker=old/'trace.npz';file=old/(name+'.npz')
            if marker.exists():
                with np.load(marker)as z:
                    check(z['arms'][j]==name,'original arm')
                    x,c,y=z['events'][j],z['midpoint'][j],z['y'][j]
                    # Same actuated pre/post program, clock, observer and dosage.
                    sig=(setting[:2],int(setting[2]&2 and x[0,250]>0),tuple(x[:,[248,250,252,254]].flatten()))
                    if file.exists():aliases[sig]=file
                    file=aliases.get(sig)
                    if file is not None:
                        src=file;record=(x,c,y);break
            if file is not None and file.exists():
                src=file;break
            progress=old.parent/'live.json'
            if not progress.exists() or long:continue
            live=read(progress)
            if live.get('field',-1)!=h or j>=live.get('completed',0):continue
            # The original kernel collapsed equal executions before sealing trace.npz.
            # Compare only a prefix and reuse a uniquely matching recorded command.
            size=2150
            m=dict(d,frac=d['frac']*float(r[:,0]@np.cos(r[:,1]))/float(r[:size,0]@np.cos(r[:size,1])))
            q,v,*_=p.run(env,start,m,ws[h],r[:size],models,rule,setting)
            found=[]
            for candidate in old.glob('*.npz'):
                if candidate.stem not in cases:continue
                with np.load(candidate)as z:
                    if np.array_equal(z['command'][:len(v[0])],v[0][:,37:49]):found.append(candidate)
            if len(found)==1:src=found[0];break
        if src:
            a,u,_=cp.logged(src,r,d)
            f=out/src.name
            if not f.exists():rs.linked(src,f)
            check(sha(f)==a['recovered_from'],'fragment')
            if record is None:
                x=np.zeros((16,272));c=np.zeros((16,6,6));y=np.zeros((6,10))
            else:x,c,y=record
            valid=bool(record is not None and a['recorded_tick_ok'] and not x[:,270:272].any() and not long)
            a.update(policy_time_ok=valid,qualified_in_time=bool(valid and a['qualified']),
                     saved_as=src.stem,source_path=str(src.relative_to(BASE)),trajectory_sha256=sha(f),
                     input_sha=p.core.hash_array(start[1]),missing_signals=record is None,n_decisions=int(a['decision']>=0),
                     n_active=int(record is not None and x[0,250]>0),covered=False,second_exposed=False,
                     loaded15_m=None,vxy_rmse=None)
            with np.load(f)as z:a['covered']=bool((z['material'][:,16:20]>0).any())
        else:
            a,arr,xx,cc,y=p.run(env,start,d,ws[h],r,models,rule,setting,long)
            u=arr[0][:,37:49].copy();n+=1
            a.update(saved_as=name,trajectory_sha256=p.w2.store_trace(out/(name+'.npz'),*arr))
            x=np.pad(xx,((0,16-len(xx)),(0,0)));c=np.pad(cc,((0,16-len(cc)),(0,0),(0,0)))
        a.update(field=h,event_index=j,variant=name,key=name)
        check(a['ctrl_hash']==p.core.hash_array(u),'command')
        rows[name]=a;cmd[name]=u;tr.append(x);targets.append(y);costs.append(c)
    comparisons=[]
    for k,b,why in p.pairs(stage,learned):
        a,z=rows[k],rows[b]
        comparisons.append(dict(arm=k,reference=b,question=why,first_command=first(cmd[k],cmd[b]),
            timing_ok=bool(a['policy_time_ok']and z['policy_time_ok']),before_both=False,
            qualified_rescue=False,qualified_damage=False,timing_evidence='excluded for partial panel',
            gain=a['qualified']and not z['qualified'],damage=z['qualified']and not a['qualified'],
            utility_delta=a['utility']-z['utility']))
    f=out/'trace.npz'
    cp.save_npz(f,events=np.stack(tr),midpoint=np.stack(costs),y=np.stack(targets),arms=list(cases),
                incomplete_signals=np.array([bool(a.get('missing_signals')) for a in rows.values()]))
    return dict(parent=i,field=h,mission=d,material=ws[h],rows=list(rows.values()),comparisons=comparisons,
                digest=sha(f),physical=len(cases),new_full_rollouts=n,reused=len(cases)-n,saved=len(set(z['saved_as']for z in rows.values())))
