"""Exact-prefix counterfactuals on development alarms; never score them as new starts."""
from .common import *
from . import o8_motion as drv
import csv,numpy as np
SHEET=ROOT/'docs/research/20261229-n8/matched.csv'
def cases():
    with SHEET.open() as f:
        out=[(int(r['parent']),int(r['field']),int(float(r['alarm'])),r['reason_full'])
             for r in csv.DictReader(f)if r['speed']=='0.9' and r['reason_full']in ('joint_range','pass')and float(r['alarm'])>=0]
    check(len(out)==72 and sum(v[-1]=='joint_range'for v in out)==32,'case register')
    return out
# First warning and two retrospective lead times. No re-issue of the archived reference arm.
def variants():
    return [(k,mode,lead)for lead in (0,20,40)for k,mode in [('body',4),('traction',2),('combined',7)]]
def run(out,i,h):
    _,_,alarm,why=next(v for v in cases()if v[:2]==(i,h))
    before,src=drv.old('rule-'+str(i))
    data,path=drv.old('learned-'+str(i))
    check(before['state']==sha(src/'integration.npz')==data['state'],'same archived state')
    with np.load(src/'integration.npz')as z:start=z['q0'],z['state']
    g=data['groups'][h];a=next(a for a in g['rows']if a['variant']==drv.F)
    check((a['stop']=='joint_range'if why=='joint_range'else a['qualified']),'diagnostic selection')
    f=path/('field-'+str(h))/(a['saved_as']+'.npz')
    check(sha(f)==a['trajectory_sha256'],'reference digest')
    with np.load(f)as z:cmd=z['command'];state=z['state'];ref=z['ref']
    long=i>=16864 and i not in [16896,16897]
    d,w,r=drv.m.mission(i,long)
    check(d==g['mission']and w[h]==g['material'] and np.array_equal(ref,r[::5]),'same field')
    env=drv.w2.sim.environment(drv.LIB);models=drv.donor()
    rows=[]
    for label,code,lead in variants():
        name=label+str(lead*2);tick=alarm-lead
        put(out/'live.json',dict(stage='limit',done=len(rows),planned=len(variants()),arm=name,at=now()))
        rule,setting=drv.design('traction',long)['n8']
        x,arr,s,c,y=drv.run_one(env,start,d,w[h],r,models,rule,(*setting[:3],code|16),long,out,name,tick)
        z=arr[0];n=min(len(z),len(cmd))
        change=np.flatnonzero(np.any(cmd[:n]!=z[:n,37:49],axis=1))
        same=bool(len(z)>tick and np.array_equal(cmd[:tick],z[:tick,37:49])and
                     np.array_equal(state[:tick//5+1],z[:tick+1:5,:37]))
        delta=int(change[0])if len(change)else -1
        check(not same or delta<0 or delta>=tick,'prefix causality')
        x.update(variant=name,parent=i,field=h,lead_ms=lead*2,matched_prefix=same,first_change=delta,
                 rescued=bool(same and delta>=tick and not a['qualified']and x['qualified']),
                 damaged=bool(same and delta>=tick and a['qualified']and not x['qualified']),
                 trajectory_sha256=drv.w2.store_trace(out/(name+'.npz'),*arr))
        np.savez_compressed(out/(name+'-events.npz'),events=s,cost=c,targets=y)
        rows.append(x)
    return dict(physical=len(rows),parent=i,field=h,reason=why,alarm=alarm,reference=a,rows=rows,
                formal=False,retrospective=True,source=drv.N)
