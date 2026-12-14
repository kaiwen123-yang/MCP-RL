"""P07 offline, CPU-only examples from sealed J6 trajectories. No simulator or model call."""
from p07.common import *
import csv
from collections import Counter, defaultdict
import numpy as np

INDEX = Path(__file__).with_name('native.csv')
INDEX_SHA = 'd353e7b372b3fa9d5df158976a0ff7f793346ae7b32d60722e8bddbbc7afbc75'
LEGS = ('FL','FR','RL','RR')
ANCHOR = {5,49,93,96}
VAL = {73,76,81,86,92,95}
TEST = {74,79,87,89,97,98}
OFFSETS = (0,50,100,150)
HORIZON = 450
RISK = 180.
ACTION = ('later_transfer','normal_brake','tangent_brake','from_first_unfiltered',
          'exit_only','lf_gain','cost_gain','transfer_gain','dynamic_brake')
# All entries describe the declared controller, never whether a gate fired.
# Earlier clocks, controller architecture and actual commands remain in metadata.
ADAPTIVE = {
    'transition':(1,1,1,1,1), 'continuous':(0,1,1,1,1),
    'no_transfer':(0,1,1,0,1), 'no_brake':(0,1,1,1,0),
    'no_cost':(0,1,0,1,1), 'no_network_gain':(0,0,1,1,1),
    'early':(0,1,1,1,1)}
def action(m):
    arm=m['arm']
    if m['phase']=='M':
        return [int(arm=='later')]+[0]*8
    if arm in ADAPTIVE:
        a=ADAPTIVE[arm]
        return [1,a[-1],a[-1],int(arm=='early'),*a]
    # J6I blind and J6A early_fixed are the same action.
    fixed={'normal':(1,0,0),'tangent':(0,1,0),'blind':(1,1,1),
           'combined':(1,1,0),'base':(0,0,0),'fixed':(1,1,0),'early_fixed':(1,1,1)}
    return [1,*fixed[arm]]+[0]*5

def check_clock(f,r,a):
    p=f/'j6-clock.npz'
    check(sha(p)==r['online']['sha'],'clock digest')
    with np.load(p,allow_pickle=False) as src:
        z={k:src[k] for k in ('received','source_index','at','observation','previous_command',
                               'extra_age','hashes','proxies')}
    n=len(z['at'])
    x=z['received']
    si=z['source_index']
    check(len(si)==len(x)==n+66 and z['proxies'].shape==(n,8) and x.shape[1]==39,'buffer layout')
    check(n==r['online']['ticks'] and np.array_equal(z['at'],a+np.arange(n)),'sensor clock')
    check((np.diff(si)>=0).all() and (si>=0).all() and (si<=np.arange(n+66)).all(),'packet order')
    check(np.array_equal(z['observation'],a-66+si[65:65+n]) and
          np.array_equal(z['observation'],z['at']-1-z['extra_age']) and
          np.array_equal(z['previous_command'],z['observation']-1),'sensor causality')
    check(sha(f/'feedback.npz')==r['feedback_sha256'],'feedback digest')
    with np.load(f/'feedback.npz',allow_pickle=False) as fb:
        z['ready']=fb['ready']
    return z

def obs(z,k,width):
    # At tick a+k the inference buffer ends with packet 65+k. Packet 66+k is still in the future.
    x=z['received'][k+1:k+66]
    check(k>=64 and len(x)==65 and z['ready'][k],'causal query')
    check(hashlib.sha256(x[-width:].tobytes()).digest()==z['hashes'][k].tobytes(),'window digest')
    pd=z['proxies'][k-64:k+1,4:]   # common causal PD9, including LF and student arms
    age=2*z['extra_age'][k-64:k+1]
    repeat=np.diff(z['source_index'][k:k+66])==0
    return x,pd,age,repeat

def handovers(r,raw,mass):
    # Same identity-bound touchdown and end index as p06j.audit.contacts.
    a,b=r['window']
    tick=lambda e:round(float(e['time_s'])*500)
    lifts=[e for e in r['contacts'] if e['kind']=='liftoff_committed' and tick(e)>=b]
    touches={e['target_event_id']:e for e in r['contacts'] if e['kind']=='actual_touchdown'}
    official=r['clock_audit']['post_lifts']
    check(len(lifts)==len(official),'swings count')
    for ix,(e,audit) in enumerate(zip(lifts,official)):
        legs=[LEGS.index(l) for l in e['legs']]
        check(sorted(legs) in ([0,3],[1,2]) and audit['legs']==e['legs'] and
              audit['order']==e['commit_id'] and audit['lift_ms']==(tick(e)-b)*2,'identity')
        stamps=[]
        for leg,key in zip(legs,e['target_event_ids']):
            if key in touches:
                ev=touches[key]
                check(ev['legs']==[LEGS[leg]],'touch binding')
                stamps.append(round(ev['time_s']*5000)-a*10)
        nxt=next((s for s in lifts[ix+1:] if set(s['legs'])&set(e['legs'])),None)
        end=(tick(nxt)-a)*10-1 if nxt else len(raw)
        start=tick(e)-a
        # Run counter at each 0.2ms physical endpoint, never privileged inputs.
        runs=np.zeros(end-start*10,dtype=np.int16)
        first=None
        if len(stamps)==2:
            left=max(0,max(stamps)-1)
            check(left>=start*10,'assigned touch predates lift')
            ok=(raw[left:end,legs]>=.1*mass*9.81).all(1)
            j=np.arange(len(ok));run=j-np.maximum.accumulate(np.where(ok,-1,j))
            runs[left-start*10:]=np.minimum(run,201)
            hits=np.flatnonzero(run>=201)
            if len(hits):first=left+int(hits[0])
        confirm_ms=None if first is None else (first+1-10*(b-a))/5
        check(confirm_ms==audit['confirmed_ms'] and len(stamps)==audit['touches'],'confirmation timing')
        yield ix+1,start,end,legs,runs,first,audit['incomplete']

def imp(y,span):
    if len(y)<span:return np.full(y.shape[1],-1.)
    cs=np.cumsum(np.vstack((np.zeros((1,y.shape[1])),y)),axis=0)
    return (cs[span:]-cs[:-span]).max(0)/5000.

def labels(raw,begin,stop,legs,runs,first,incomplete,limit):
    # begin is the first *future* substep; stop is exclusive.
    y=raw[begin:stop]
    valid=len(y)//10
    check(valid>0 and len(y)<=2250,'valid label ticks')
    curve=np.full((225,4),-1.,np.float32)
    curve[:valid]=y[:valid*10].reshape(valid,10,4).mean(1)
    load=np.full(225,-1,np.int16)
    load[:valid]=runs[9:valid*10:10]
    success=first is not None and begin<=first<stop
    status=1 if success else (-1 if incomplete and stop<limit else 0)
    pre=y[:first-begin] if success else y
    old=pre[:,[i for i in range(4) if i not in legs]]
    hits=np.flatnonzero((old>RISK).any(1))
    # A missing future horizon is masked, not filled with zero force.
    peaks=[y[:n].max(0) if len(y)>=n else np.full(4,-1.) for n in (50,100,200,400)]
    peaks.append(y.max(0))
    return dict(time_ms=(first+1-begin)/5 if success else -1.,status=status,follow_ms=len(y)/5,
                pre_valid_ms=len(pre)/5,pre_peak=old.max() if len(old) else -1.,
                pre_impulse=imp(old,20).max(),first_risk_ms=(int(hits[0])+1)/5 if len(hits) else -1.,
                pre_force_curve=curve,load_run=load,valid_ticks=valid,
                future_force=np.stack(peaks,axis=1),impulse=np.stack([imp(y,n) for n in (20,100)],axis=1))

def branch(m,f,r,trial,groups):
    par=int(m['parent'])
    check(sha(f.parent/'parent.json')==r['parent_sha256'],'parent binding')
    mass=read(f.parent/'parent.json')['mass']
    check(sha(f/'signals.npz')==r['clock_sha256'],'force digest')
    a,b=r['window']
    z=check_clock(f,r,a)
    with np.load(f/'signals.npz',allow_pickle=False) as p:
        raw=p['raw_fz'].astype(float)
        ctrl=p['applied_ctrl']
    check(len(raw)==r['steps'] and raw.shape[1]==4,'force sample count')
    check(tuple(r['model']['legs'])==LEGS and m['arm']==r['arm'],'arm and leg identity')
    width=r['model']['binding']['history']
    plan=action(m)
    # Each matched group requires the same release source, ordered swing, commands,
    # four-leg force history AND received packets up to but not including query.
    # These digests are only pairing keys. They are NOT model features.
    hraw=hashlib.sha256();hctrl=hashlib.sha256();hobs=hashlib.sha256()
    prev=0
    for num,start,end,legs,runs,first,incomplete in handovers(r,raw,mass):
        bound=start*10+HORIZON*5
        stop=min(bound,end)
        for offset in OFFSETS:
            k=start+offset//2
            begin=10*k
            if stop-begin<10 or (first is not None and first<begin):continue
            x,pd,age,repeat=obs(z,k,width)
            check(k>=prev and k<=len(ctrl),'nonmonotone or missing prefix')
            hraw.update(raw[10*prev:begin].tobytes())
            hctrl.update(ctrl[prev:k].tobytes())
            hobs.update(z['received'][prev+66 if prev else 0:k+66].tobytes())
            prev=k
            key=(par,m['card'],num,k,start,tuple(legs),hraw.digest(),hctrl.digest(),hobs.digest(),
                 z['source_index'][:k+66].tobytes()[-520:],pd.tobytes())
            group=groups.setdefault(key,len(groups))
            target=labels(raw,begin,stop,legs,runs[begin-start*10:],first,incomplete,bound)
            yield dict(x=x,pd=pd,age=age,repeat=repeat,role=[int(i in legs) for i in range(4)],
                       action=plan,trial=trial,group=group,parent=par,dev_anchor=int(par in ANCHOR),
                       split=1 if par in VAL else 2 if par in TEST else 0,
                       swing=num,offset_ms=offset,horizon_ms=HORIZON-offset,
                       tick=a+k,**target)

def collect(rows):
    seen={};audit=[];groups={};arr=defaultdict(list)
    for m in rows:
        if m['phase'] not in ('A','M','I'):continue
        f=BASE/m['source']
        check(f.is_relative_to(BASE) and '..' not in f.parts,'unexpected source')
        check(sha(f/'result.json')==m['sha256'],'frozen result digest')
        r=read(f/'result.json')
        trial=len(audit)
        summary={k:m[k] for k in ('source','phase','parent','card','arm','sha256','success','failure')}
        summary.update(trial=trial,n=0)
        audit.append(summary)
        if m['sha256'] in seen:
            summary.update(skip='reused_result',original=seen[m['sha256']]);continue
        seen[m['sha256']]=trial
        if 'online' not in r:
            check('XDR-' in m['source'],'unexpected missing packet provenance')
            summary.update(skip='legacy_XDR_without_packet_log');continue
        if not r['clock_audit']['post_lifts']:
            summary.update(skip='no_post_release_lift');continue
        summary.update(clock=r['online']['sha'],feedback=r['feedback_sha256'],
                       signals=r['clock_sha256'],profile=r['online']['profile'],
                       method=r['online']['method'],parent_sha256=r['parent_sha256'],
                       plan=action(m),swings=len(r['clock_audit']['post_lifts']))
        try:
            for row in branch(m,f,r,trial,groups):
                for k,v in row.items():arr[k].append(v)
                summary['n']+=1
        except Exception as ex:raise ValueError(m['source']+': '+str(ex)) from ex
        if not summary['n']:summary['skip']='no_observable_post_lift_target'
    typ={'trial','group','parent','dev_anchor','split','swing','tick','status','valid_ticks'}
    out={k:np.array(v,dtype=(np.int32 if k in typ else np.int16 if k=='load_run' else np.float32)) for k,v in arr.items()}
    for k,y in out.items():
        check(len(y)==len(out['x']) and np.isfinite(y).all(),'invalid '+k)
    return out,audit

def make(path,rev):
    check(sha(INDEX)==INDEX_SHA,'unexpected native.csv snapshot')
    with INDEX.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    data,audit=collect(rows)
    skipped=Counter(a['skip'] for a in audit if 'skip'in a)
    check(len(audit)==422 and skipped['reused_result']==16 and
          skipped['legacy_XDR_without_packet_log']==8 and skipped['no_post_release_lift']==26,'denominators')
    n=len(data['x'])
    split=data['split'];parent=data['parent'];status=data['status']
    check(n>0 and data['x'].shape==(n,65,39) and data['pd'].shape==(n,65,4),'sample shape')
    check(np.all((status==1)==(data['time_ms']>0)) and
          np.all(data['time_ms']<=data['follow_ms']) and np.all(data['follow_ms']<=data['horizon_ms']),'timing consistency')
    check(all(len(set(split[parent==k]))==1 for k in set(parent)) and
          ANCHOR<=set(parent[split==0]) and VAL==set(parent[split==1]) and TEST==set(parent[split==2]),'split integrity')
    splits={}
    for i,name in enumerate(('train','val','test')):
        hit=split==i
        ids=sorted(set(int(p) for p in parent[hit]))
        subgroups=defaultdict(set)
        for group,act in zip(data['group'][hit],data['action'][hit]):
            subgroups[int(group)].add(tuple(act))
        splits[name]=dict(parents=ids,n=int(hit.sum()),trials=len(set(data['trial'][hit])),
            confirmed=int((status[hit]==1).sum()),nonconfirmation=int((status[hit]==0).sum()),
            censored=int((status[hit]<0).sum()),risk180=int((data['first_risk_ms'][hit]>=0).sum()),
            multi_action_groups=sum(len(t)>1 for t in subgroups.values()))
    dst=path/'corpus.npz'
    np.savez_compressed(dst,**data)
    check(dst.stat().st_size<500_000_000,'archive cap')
    with np.load(dst,allow_pickle=False) as z:
        for k,v in data.items():check(np.array_equal(z[k],v),'reload '+k)
    meta=dict(version='J6-events-v1',index_sha256=INDEX_SHA,source=rev,n=n,
        splits=splits,skipped=dict(skipped),trials=audit,legs=list(LEGS),action=list(ACTION),
        x='65 packets in arrival order, ending at tick-1 or older. q12,dq12,previous command12,gyro3.',
        pd='same 65 endpoints, common causal PD9 in N',age='extra packet age in ms at arrival, excluding nominal 2ms',repeat='same packet as preceding arrival',
        role='1 denotes new committed swing foot',action_scope='public controller configuration only. No realized edit, actor ID, terrain or future commands.',
        inputs=['x','pd','age','repeat','role','action','offset_ms'],
        splits_rule='0 train,1 validation,2 test, parent-disjoint. 05/49/93/96 development anchors in train only. All data from prior simulation campaigns, not fresh prospective tests.',
        time='ms after query to both assigned feet over >=0.1 BW for continuous 40 ms (201 samples), bound to assigned touchdown IDs; -1 if not confirmed in window.',
        status='1 confirmed, 0 observed nonconfirmation in planned horizon or qualified failed event, -1 insufficient follow-up per J6 before horizon. Recording cutoff or failure can be informative.',
        window='offset 0,50,100,150ms after actual committed lift. End at lift+450ms, earlier same-leg relift boundary or trace end. Exclude already confirmed or <2ms remaining.',
        force='N, 5kHz, [FL FR RL RR], future_force horizons 10/20/40/80 ms and full available window. impulse Ns max single-foot rolling 4/20ms. Missing=-1.',
        pre='Old foot peak N, max single-foot 4ms impulse Ns, first crossing strictly >180N ms. Ends BEFORE confirmation substep or observation endpoint inclusive if not confirmed. Missing=-1. 180N is a diagnostic.',
        curve='pre_force_curve is the full available future in 2ms block means in N. load_run is assigned-pair run count capped at 201 at block endpoints only. valid_ticks masks padding -1. Use time_ms for exact 5kHz confirmation.',
        group='paired prefix within parent, card, lift ordinal and time, previous applied commands, raw forces, delivered history and recent packet ages/PD. Not a causal effect guarantee. trial indexes trials metadata. Never expose these indices as input.',
        fields={k:[str(y.dtype),list(y.shape)] for k,y in data.items()})
    put(path/'meta.json',meta)
    return dict(ok=True,n=n,splits=splits,skipped=dict(skipped),index_sha256=INDEX_SHA,
                dataset_sha=sha(dst),dataset_bytes=dst.stat().st_size,simulation_steps=0)
if __name__=='__main__':run('corpus',make)
