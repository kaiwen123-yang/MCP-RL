"""J4: one source-verified entry per parent, exhaustive physical continuations and masks."""
from .common import *
from . import j4_core as sim, w4, w2, j2, s
import numpy as np
from collections import Counter

LABEL='P14J4'
PREFIX='P04-dev-PX14J4-'
D=W/LABEL
PLAN=sim.PLAN
CFG=sim.CFG
SCOPE=CFG['scope']
REG=PLAN.with_name('j4.json')
END=PREFIX+'summary'
TRAIN,VAL=sim.TRAIN,sim.VAL
IDS=list(TRAIN)+list(VAL)
GPU=False


def entry(i):return PREFIX+f'entry-{i}'
def job(i,h):return PREFIX+f'control-{i}-{h}'


def build():
    rows={}
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,ram=2.5,disk=1)
    for i in IDS:
        for h in range(4):add(rows,job(i,h),'control',['tree',i,h],18,[entry(i)],ram=2.2,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=3,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),lib=sha(sim.LIB),veto=j2.binding()['veto'],M=sha(w4.m_speed.library))
def verify(t):check(t==dict(t,**binding()),'J4 version')
def await_inputs(t):
    check(set(IDS).isdisjoint(set([*w4.IDS,*w2.IDS,*w4.w3.IDS,*j2.IDS,*w2.j3.IDS,*sim.TEST])),'disjoint')
    check(len(set(IDS))==128,'count')
    check(t['veto']==read(BASE/('MCP-RL-p04-'+CFG['W4'][:12])/'work/p04/P14W4/boundary.json')['veto'],'same veto')
    j2.params()
def priority(r):
    k,*args=r['args']
    # Close a complete 4-world intervention parent before advancing; protect transfer parents.
    return (dict(tree=0,entry=1,summary=2)[k],args)
def admit(r,active,tasks,rows):
    peers=0
    for other in ('W4','D4'):
        a=BASE/('MCP-RL-p04-'+CFG[other][:12])/'work/p04'/('P14'+other)/'latest.json'
        peers+=len(read(a)['active'])
    return len(active)<min(int(os.getenv('P14_CPU_WORKERS','15')),max(2,21-peers))


def source(i):
    a=s.get(entry(i))
    if not a['entered']:return None
    f=W/entry(i)/'integration.npz'
    check(a['state']==sha(f),'start identity')
    with np.load(f)as z:return z['q0'],z['state']


def tree(out,start,i,h,mini=False):
    if start is None:return dict(parent=i,field=h,entered=False,physical=0,rows=[])
    d,materials,r=sim.scene(i)
    env=w2.sim.environment(sim.LIB)
    rows=[];seen={}
    x=np.zeros((3,sim.FEATURES));v=np.zeros((3,6,8));y=np.zeros((3,6,3,10))
    levels=sim.PRE if not mini else [0,7]
    actions=range(sim.COUNT) if not mini else [0,1,4]
    for j,pre in enumerate(levels):
        for post in actions:
            key=f'p{pre}_k{post}'
            put(out/'live.json',dict(at=now(),phase=key,completed=len(rows),planned=len(levels)*len(actions)))
            a,z,e,ref,wet,lifts,trace,target=sim.rollout(env,start,d,materials[h],r,sim.config(pre,post))
            if j==post==0:
                basis=z[:,:49].copy();first=trace[:100].copy();gate=a['event']
            check(np.array_equal(first,trace[:100]) and gate==a['event'],'pre-probe feature')
            if post==0:
                same=z[:,:49].copy();x[j]=trace[:sim.FEATURES]
                v[j]=trace[200:248].reshape(6,8)
                pivot=a['consumed']
                diff=sim.compare(a,z,gate,basis)
            else:
                check(np.array_equal(x[j],trace[:sim.FEATURES])and np.array_equal(v[j],trace[200:248].reshape(6,8))
                      and pivot==a['consumed'],'legal packet and return')
                diff=sim.compare(a,z,pivot,same)
            check(a['selected']==(post if pivot>=0 else -1),'policy')
            y[j,post]=target
            a.update(key=key,field=h,pre_index=j,distinct_before_release=bool(post>0 and diff>=0 and
                (a['first_unloading']<0 or diff<a['first_unloading'])),actor_hash=sim.hash_array(trace[:sim.FEATURES]),
                field_data=materials[h],timed_action=bool(post>0 and a['on_time'] and diff>=0 and
                (a['first_unloading']<0 or diff<=a['first_unloading'])))
            # Never publish a second exact trajectory from a void option in the same job.
            alias=seen.get((pre,a['ctrl_hash']))
            if alias is None:
                a.update(saved_as=key,trajectory_sha256=w2.store_trace(out/(key+'.npz'),z,e,ref,wet,lifts))
                seen[pre,a['ctrl_hash']]=a
            else:
                check(all(a[name]==alias[name] for name in ('stop','ticks','slip_m','success','utility')),'alias')
                a.update(saved_as=alias['key'],trajectory_sha256=alias['trajectory_sha256'])
            rows.append(a)
    tab=out/'event.npz'
    np.savez_compressed(tab,features=x,feedback=v,consequences=y,
        legal=np.array([rows[j*len(actions)]['consumed']>=0 for j in range(len(levels))]),
        utility=np.array([a['utility'] for a in rows]).reshape(len(levels),len(actions)))
    return dict(parent=i,field=h,assignment=d,entered=True,rows=rows,physical=len(rows),saved=len(seen),digest=sha(tab))


def bounds(a):
    # a: parent x material x probe x continuation
    even=a.mean(axis=1).max(axis=-1)
    perfect=a.max(axis=-1).mean(axis=1)
    check(np.all(perfect>=even-1.e-10),'information monotonicity')
    return dict(global_action=a.mean(axis=(0,1)).max(axis=-1).tolist(),parent=even.mean(0).tolist(),
                perfect=perfect.mean(0).tolist(),per_parent=(perfect-even).tolist(),
                conditional_gap=(perfect-even).mean(0).tolist())


def review(table):
    n=len(table)
    if not n:return dict(eligible=False,parents=0)
    legal=np.array([r['consumed']>=0 for r in table])
    d=dict(legal=float(legal.mean()),parents=n//72,
        within_control_time=int(sum(bool(r['on_time']) for r in table)),
        triggered=int(sum(r['event']>=0 for r in table)),on_strip=sum(r.get('contact_on_strip',False)for r in table),
        timely_differences=sum(r['timed_action']for r in table),before_release=sum(r['distinct_before_release']for r in table),
        invalid=sum(not r['numerical_ok']for r in table))
    for key in ['qualified','utility']:
        values=np.array([r[key] for r in table]).reshape(-1,4,3,6)
        d[key]=bounds(values)
        d[key]['means']=values.mean(axis=(0,1)).tolist()
    d['eligible']=bool(d['legal']>=.85 and (max(d['utility']['conditional_gap'])>=.004 or
                max(d['qualified']['conditional_gap'])>=.010))
    return d


def report():
    tables=[[],[]];missing=[];seen=set()
    for i in IDS:
        a=s.get(entry(i))
        if not a['entered']:missing.append(i);continue
        check(a['state']not in seen,'start uniqueness');seen.add(a['state'])
        for h in range(4):
            t=s.get(job(i,h))
            check(t['physical']==18 and t['field']==h and t['parent']==i,'denominator')
            check(sha(W/job(i,h)/'event.npz')==t['digest'],'features')
            tables[int(i in VAL)].extend(t['rows'])
    train=review(tables[0])
    return dict(train=train,validation=review(tables[1]),missing=missing,train_allowed=train['eligible'],formal=False)


def run(out,row,rev):
    stage,*args=row['args'];n=0
    if stage=='entry':
        from .m_run import fresh
        i=args[0];state=fresh(out,i);n=1
        obj=dict(parent=i,entered=state is not None,state=sha(out/'integration.npz')if state else None)
    elif stage=='tree':
        i,h=args;obj=tree(out,source(i),i,h);n=obj['physical']
    else:obj=report()
    put(out/'data.json',obj)
    return dict(status='measured'if obj.get('entered',True)else'no_entry',
                positions=row['positions'],physical=n,digest=sha(out/'data.json'))
