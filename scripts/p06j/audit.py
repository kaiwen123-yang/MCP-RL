"""Read back applied commands, sensing time and order-bound events without adding physics."""
import json
from pathlib import Path
import numpy as np
from p04 import closed_audit as ca,closed_domain_audit as da
from p04.native_review import read,check,sha
from .reader import Sensor,bytes_sha
from .plan import ARMS
LEGS=('FL','FR','RL','RR')

def contacts(doc,raw,mass):
    a,b=doc['window']
    lifts=[e for e in doc['contacts'] if e['kind']=='liftoff_committed' and ca.TICK(e['time_s'])>=b]
    touched={e['target_event_id']:e for e in doc['contacts'] if e['kind']=='actual_touchdown'}
    rows=[]
    for ix,e in enumerate(lifts):
        legs=[LEGS.index(s) for s in e['legs']]
        stamps=[]
        for leg,key in zip(legs,e['target_event_ids']):
            if key in touched:
                evt=touched[key];check(evt['legs']==[LEGS[leg]],'touch identity')
                stamps.append(round(evt['time_s']*5000)-a*10)
        nxt=next((t for t in lifts[ix+1:] if set(t['legs']) & set(e['legs'])),None)
        end=ca.TICK(nxt['time_s'])*10-a*10-1 if nxt else len(raw)
        after=None;longest=0;confirmation=None
        if len(stamps)==2:
            last=max(stamps);after=(end-last)/5.
            ok=(raw[max(0,last-1):end,legs]>=.1*mass*9.81).all(1)
            changes=np.diff(np.r_[0,ok.astype(int),0])
            starts=np.flatnonzero(changes==1);dur=np.flatnonzero(changes==-1)-starts
            longest=int(dur.max(initial=0))
            ids=np.flatnonzero(dur>=201)
            if len(ids):confirmation=(last+int(starts[ids[0]])+200-10*(b-a))/5.
        rows.append(dict(ordinal=ix+1,legs=e['legs'],order=e['commit_id'],lift_ms=(ca.TICK(e['time_s'])-b)*2,
            touches=len(stamps),available_ms=after,peak_interval_ms=max(0,longest-1)/5.,
            confirmed_ms=confirmation,next_same=bool(nxt),incomplete=confirmation is None and (after is None or after<40)))
    return rows

def verify_inputs(w,doc):
    f=w.out;model=w.ctl.engine
    a,b=doc['window']
    with np.load(f/'trajectory.npz') as z:plant=z['control']
    with np.load(f/'signals.npz') as z:applied=z['applied_ctrl'];raw=z['raw_fz'];measured=z['measured']
    with np.load(f/'feedback.npz') as z:fb=dict(z)
    with np.load(f.parent/'history.npz') as z:history=z['control']
    with np.load(f/'j6-clock.npz') as z:packet=dict(z)
    n=len(plant)
    check(n<=len(packet['at']) and len(packet['at'])<=n+1,'clock termination')
    check(np.array_equal(packet['at'],a+np.arange(len(packet['at']))) and
          np.array_equal(packet['observation'],packet['at']-1-packet['extra_age']) and
          np.array_equal(packet['previous_command'],packet['observation']-1),'causal time')
    other=Sensor(model.method,model.profile,model.parent,a,history,reuse=(model.net,model.binding))
    actor_epochs={int(e['tick'])-a for e in read(f/'policy.json')['events']}
    selected=actor_epochs|set(range(0,n,100))|{0,n-1,b-a-1,b-a}
    with np.load(f/'transfer.npz') as z:
        records=z['rows']
        if len(records):selected.update((int(records[0,0])-a,int(records[-1,0])-a))
    exact=0
    for k,x in enumerate(plant):
        check(ca.TICK(x[0])==a+k and fb['ready'][k] and other.stamps[-1]==packet['source_index'][k+65],'observation tick')
        check(bytes_sha(other.window)==packet['hashes'][k].tobytes() and
            np.array_equal(np.r_[other.pd,other.analytic9],packet['proxies'][k]),'history/PD replay')
        if k in selected:
            y=other.predict()
            for ch,v in y.items():
                if v is not None:check(np.array_equal(v,fb[ch][k]),'prediction replay '+ch)
            exact+=1
        u=applied[k-1] if k else history[-1,38:50]
        other._push(x[8:20],x[26:38],x[23:26],u)
    check(np.array_equal(np.asarray(other.received),packet['received'][:n+66]),'delivered packets')
    events=contacts(doc,raw,w.ctl.mass)
    return dict(rebuilt_frames=n,forward_rechecks=exact,actual_actor_ticks=len(actor_epochs),
        observed_decision_ticks_covered=len({t for t in actor_epochs if 0<=t<n}),
        post_lifts=events,fourth=events[3] if len(events)>3 else None,
        confirmed=sum(e['confirmed_ms'] is not None for e in events),incomplete=sum(e['incomplete'] for e in events),
        failed_observed=sum(e['confirmed_ms'] is None and not e['incomplete'] for e in events))

def readback(folder):
    r=read(folder/'result.json')
    check(sha(folder/'signals.npz')==r['clock_sha256'],'recorded force stream')
    if not r['completed']:return dict(full=False,reason=r.get('stop'))
    parent=read(folder.parent/'parent.json')
    result,series=ca.verify_branch(folder,parent,r,False)
    with np.load(folder/'feedback.npz') as fb,np.load(folder/'trajectory.npz') as p:
        actor,_=ca.verify_policy(folder,r,fb,series['measured'],p['control'],True)
    physical=da.physics(folder,parent['spec']['domain'],True,r['window'][1]-r['window'][0])
    check(physical['samples']==r['steps'] and not result['default_lift_ticks'],'command lineage')
    return dict(full=True,physical_samples=physical['samples'],loaded=physical['assigned_medium_observed'],
                policy=actor,verified_offsets=result['verified_swing_offsets'],transfer=result['transfer'])

def compare(left,right):
    from p04 import closed_native as cl
    x,y=read(left/'result.json'),read(right/'result.json')
    check(x['window']==y['window'],'card clock')
    a,b=x['window']
    starts=[k for r in (x,y)for k in (r.get('first_policy_tick'),r.get('transfer',{}).get('first_nonzero')) if k is not None]
    n=min(x['steps'],y['steps'])//10
    if not n:return dict(available=False)
    cut=min(n,min(starts)-a if starts else n)
    post=y.get('late_rule')=='bounded-j6'
    if post:
        late=y.get('late_rows',[])
        cut=min(n,int(late[0][0])-a) if late else n
        check(not late or cut>=min(b-a,n),'second transfer before release')
    proof=cl.compare(left,right,cut)
    with np.load(left/'trajectory.npz') as h,np.load(right/'trajectory.npz') as g:
        check(np.array_equal(h['control'][0,:38],g['control'][0,:38]),'initial state')
    check(proof['passed'],'prior state/control prefix')
    if post:
        with np.load(left/'signals.npz') as s,np.load(right/'signals.npz') as t:
            check(np.array_equal(s['raw_fz'][:10*cut],t['raw_fz'][:10*cut]),'late treatment common force prefix')
    with np.load(left/'feedback.npz') as h,np.load(right/'feedback.npz') as g:
        err=ca.delta(h['median'][:n],g['median'][:n])
    diffs=proof['observed_differences']
    return dict(available=True,shared_ticks=cut,history_matched=True,estimate=err,differences=diffs,
                joint_command_changed=diffs['applied_ctrl']['first_ms'] is not None,
                ground_response_changed=diffs['raw_fz']['first_ms'] is not None,
                net_delta_m=y['directed_progress_m']-x['directed_progress_m'] if x['completed'] and y['completed'] else None)
