"""Finish Z5, U5, C6 without resubmitting any signed result."""
from .common import *
from . import z5,u5,c6,continuation as cont,r8_checkpoint as cp,r8_salvage as rs
from . import w2,j4_core as core,z5_policy as policy
from types import SimpleNamespace
from collections import Counter,defaultdict
import numpy as np

ledger=cont.Ledger('v8')
PREFIX=ledger.prefix
LABEL=ledger.label
REG=ledger.reg
D=ledger.D
GPU=False
END=PREFIX+'summary'
PLAN=ROOT/'experiments/terrain_memory/p14/v8-protocol.json'
def load(write=False):
    alljobs={**z5.build(),**u5.build(),**c6.build()}
    for i in c6.EXTRA:alljobs[c6.job(i)]['needs'].append(u5.panel(i))
    alljobs[c6.END]['needs'] += [c6.job(i)for i in c6.EXTRA]
    alljobs['P04-dev-PX14V8-summary']=dict(kind='summary',args=['final'],positions=0,
                                cost=[1,2,0,1],needs=[m.END for m in [z5,u5,c6]])
    return ledger.register(alljobs,PLAN,write)
END=ledger.key('P04-dev-PX14V8-summary')
def binding():
    return dict(ancestors=sha(ledger.H),epoch=ledger.epoch,methods=sha(PLAN),
                kernels={m.LABEL:m.binding()for m in (z5,u5,c6)})
def verify(t):check(t==dict(t,**binding()),'V8 seal')
def await_inputs(t):
    ledger.check()
    for key in [u5.PACK,c6.PACK,z5.PACK]:ledger.get(key)
    for m in (z5,u5,c6):
        source=ledger.refs['sources'][m.LABEL[3:].lower()]
        b=read(cont.root(source['rev'])/m.LABEL/'boundary.json')
        for k,v in t['kernels'][m.LABEL].items():check(b[k]==v,'same frozen '+m.LABEL+' '+k)
def priority(r):
    k=r['logical']
    return (0 if ledger.previous(k) else 1 if 'C6-'in k or r['kind']=='summary' else 2,k)
def group(row):return row['logical'].split('-')[2]
def admit(row,active,tasks,rows):return len(active)<int(os.getenv('P14_CPU_WORKERS','5'))

def field8(dest,prior,lane,i,h,start,models):
    # Consume original per-arm logs or exact trace-to-alias identities. A
    # missing final outcome is never represented as a successful delivery.
    is_u=lane=='u5'
    arms=u5.variants(True)if is_u else c6.c.configs(True)
    if is_u:arms.update({nm:('fixed',0,0,0,0) for nm in u5.ANCHORS})
    d,worlds,r=u5.motion.scene(i)
    lib=u5.motion.ONLINE if is_u else c6.c.LIB
    env=w2.sim.environment(lib)
    def execute(name,steps):
        v=arms[name];desc=dict(d)
        if steps<len(r):
            desc['frac']*=float(r[:,0]@np.cos(r[:,1]))/float(r[:steps,0]@np.cos(r[:steps,1]))
        if is_u:
            par=policy.parameters(models,v)
            o=u5.motion.rollout(env,start,desc,worlds[h],r[:steps],par,library=lib,sensor=u5.ANCHORS.get(name,2))
            policy.verify_actor(o[0],o[6],models,v)
        else:
            par=c6.c.params(models,v)
            o=c6.c.rollout(env,start,desc,worlds[h],r[:steps],par)
            c6.c.verify_actor(o[0],o[6],models,v)
        return o
    oldlog={}
    for old in prior:
        f=old/'trace.npz'
        if f.is_file():
            with np.load(f)as z:oldlog[old]=z['actor']
    records=[];traces=[];alias={};fresh=0
    for j,(nm,spec) in enumerate(arms.items()):
        put(dest/'live.json',dict(at=now(),completed=j,planned=len(arms),phase=nm))
        source=None;trace=None;lost=False
        for old in prior:
            file=old/(nm+'.npz')
            if old in oldlog and j<len(oldlog[old]) and nm not in u5.ANCHORS:
                trace=oldlog[old][j]
                tag=(old,int(trace[250]),int(trace[254]),int(trace[252]))
                if file.exists():alias[tag]=file
                if tag in alias:source=alias[tag];break
            if file.exists():source=file;break
            progress=old/'live.json'
            if not progress.exists() or read(progress).get('completed',0)<=j:continue
            # Unsealed deduplication index was held in RAM. Recreate just the
            # beginning and identify the original trace by exact issued controls.
            prefix=execute(nm,2170)
            candidates=[]
            for f in old.glob('*.npz'):
                if f.stem not in arms:continue
                with np.load(f)as z:
                    if np.array_equal(prefix[1][:,37:49],z['command'][:len(prefix[1])]):candidates.append(f)
            if len(candidates)==1:
                source=candidates[0];trace=prefix[6];lost=True;break
        if source is not None:
            a,ctrl,_=cp.logged(source,r,d)
            f=dest/source.name
            if not f.exists():rs.linked(source,f)
            check(sha(f)==a['recovered_from'],'saved action')
            lost=lost or trace is None
            if trace is None:trace=np.zeros(272 if is_u else 320)
            a.update(probe_miss=bool(trace[270]),post_miss=bool(trace[271]),missing_timing=lost,
                     policy_time_ok=bool(not lost and a['recorded_tick_ok'] and not trace[270] and not trace[271]),
                     trajectory_sha256=sha(f),saved_as=f.stem,source_path=str(source.relative_to(BASE)),
                     input_sha=core.hash_array(start[1]))
        else:
            a,z,e,ref,wet,lifts,trace,y=execute(nm,len(r));fresh+=1
            a.update(trajectory_sha256=w2.store_trace(dest/(nm+'.npz'),z,e,ref,wet,lifts),saved_as=nm,
                     policy_time_ok=bool(a['on_time']and not a['probe_miss']and not a['post_miss']and a['control_tick']<=2000.))
        a.update(variant=nm,key=nm,field=h,actor_trace=j)
        records.append(a);traces.append(trace)
    f=dest/'trace.npz';cp.save_npz(f,actor=np.stack(traces))
    return dict(field=h,parent=i,assignment=d,entered=True,physical=len(arms),fresh=fresh,rows=records,
                source=sha(f),learned=True,partial_recovery=True)

def partial(out,source,lane,i,previous):
    if lane=='u5':
        start,entry=rs.entry(out,previous,i,False)
        state=sha(out/'integration.npz') if start is not None else None
    else:
        key=u5.panel(i);q=ledger.get(key);entry=0
        if not q['entered']:return dict(entered=False,physical=0,groups=[],parent=i)
        f=ledger/key/'integration.npz'
        state=sha(f);check(state==q['state'],'same start')
        with np.load(f) as z:start=z['q0'],z['state']
    if start is None:return dict(entered=False,physical=entry,groups=[],parent=i)
    models,info=u5.packed()
    check(state not in info['excluded_states'],'holdout')
    groups=[];new=entry
    for h in range(4):
        dest=out/('field-'+str(h));dest.mkdir()
        prior=[s/dest.name for s in previous if (s/dest.name).exists()]
        if not prior:
            if lane=='u5':part=u5.online(dest,i,h,start,models,True)
            else:part=c6.c.matrix(dest,i,h,start,models,True)
        else:part=field8(dest,prior,lane,i,h,start,models)
        new+=part.get('fresh',part['physical']);groups.append(part)
    return dict(parent=i,physical=sum(z['physical']for z in groups)+int(lane=='u5'),entered=True,
           state=state,phase='online',learned=True,groups=groups,new_full_rollouts=new)

def aggregate(lane):
    keys=u5.TEST if lane=='u5'else c6.EXTRA
    counts=defaultdict(Counter);pairs=defaultdict(Counter);missing=[];seen=set()
    for i in keys:
        k=u5.panel(i)if lane=='u5'else c6.job(i)
        v=ledger.get(k)
        if not v['entered']:missing.append(i);continue
        check(v['state']not in seen and len(v['groups'])==4,'unique input')
        seen.add(v['state'])
        for h,q in enumerate(v['groups']):
            folder=ledger/k/('field-'+str(h))
            check(sha(folder/'trace.npz')==q['source'],'trace')
            table={r['variant']:r for r in q['rows']}
            check(len(table)==(40 if lane=='u5'else 27),'arms')
            for nm,r in table.items():
                counts[nm].update(n=1,strict=r['qualified'],timed=r['policy_time_ok'],complete=r['completed'],
                     unverified=r['unverified_lifts'],timing_unknown=r.get('missing_timing',False))
                if not nm.endswith('_return'):continue
                b=table[nm[:-7]+'_screen']
                pairs[nm].update(n=1,gain=r['qualified']and not b['qualified'],
                               loss=b['qualified']and not r['qualified'],changed=r['ctrl_hash']!=b['ctrl_hash'])
    return dict(assigned=len(keys),missing=missing,entered=len(seen),counts=counts,return_pairs=pairs,formal=False)

def run(out,row,rev):
    k=row['logical'];stage,*args=row['args']
    data=SimpleNamespace(get=ledger.get)
    for m in (z5,u5,c6):m.s=data;m.W=ledger
    c6.signed=ledger.get;c6.UP=ledger
    if k.startswith(z5.PREFIX):return z5.run(out,row,rev)
    if k.endswith('V8-summary'):
        v=dict(z5=ledger.get(z5.END),u5=ledger.get(u5.END),c6=ledger.get(c6.END),formal=False)
    else:
        lane='u5'if k.startswith(u5.PREFIX)else 'c6'
        if stage=='summary':v=aggregate(lane)
        elif ledger.previous(k):v=partial(out,k,lane,args[0],ledger.previous(k))
        else:
            check(lane=='c6' and stage=='learned','unexpected work')
            v=c6.panel(out,args[0],True)
    f=out/'data.json';put(f,v)
    return dict(status='measured',physical=v.get('physical',0),positions=row['positions'],digest=sha(f))
