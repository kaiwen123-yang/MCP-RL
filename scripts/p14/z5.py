"""Carry the registered J4 policies into new physical control loops. No validation selection."""
from .common import *
from . import b4, j4_core as c, z5_policy as policy, s, j2, w2
import numpy as np
from collections import Counter,defaultdict
import hashlib,itertools

LABEL='P14Z5'
PREFIX='P04-dev-PX14Z5-'
D=W/LABEL
PLAN=policy.PLAN
REG=PLAN.with_name('z5.json')
CFG=policy.CFG
SCOPE=CFG['scope']
GPU=False
PACK=PREFIX+'pack'
END=PREFIX+'summary'
IDS=c.TEST


def entry(i):return PREFIX+f'entry-{i}'
def job(i,h):return PREFIX+f'control-{i}-{h}'


def build():
    rows={}
    add(rows,PACK,'report',['pack'],0,ram=3,disk=1)
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,[PACK],ram=2.5,disk=1)
    for i,h in itertools.product(IDS,range(4)):
        add(rows,job(i,h),'control',['online',i,h],len(policy.variants(True)),[PACK,entry(i)],ram=2.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=3,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),M=sha(w2.m_speed.library),lib=sha(policy.LIB),veto=j2.binding()['veto'],
                J4=sha(c.PLAN),B4=sha(b4.REG))
def verify(t):check(t==dict(t,**binding()),'Z5 boundary')
def await_inputs(t):
    q=read(policy.UP/b4.LABEL/'boundary.json')
    check(q['registry']==t['B4'] and q['source']==CFG['B4'] and q['upstream']==CFG['J4'],'B4 version')
    check(t['veto']==read(BASE/('MCP-RL-p04-'+CFG['J4'][:12])/'work/p04/P14J4/boundary.json')['veto'],'same veto')
    check(CFG['temperature']==b4.CFG['temperature'] and CFG['feedback_penalty']==b4.CFG['penalty'],'return')
    check(not set(IDS)&set([*c.TRAIN,*c.VAL,*w2.IDS,*c.w3.IDS,*c.w4.IDS]),'holdout')
def priority(r):return (dict(pack=0,online=1,entry=2,summary=3)[r['args'][0]],r['args'])
def admit(r,active,tasks,rows):
    if r['args'][0]=='pack':
        state=read(policy.UP/b4.LABEL/'status.json')
        check(state['source']==CFG['B4'],'dependency')
        needs=[b4.GATE]+[b4.model(CFG['budget'],seed)for seed in b4.CFG['seeds']]
        return all(state['tasks'][k]['stage']in ('done','not_selected','error','blocked')for k in needs)
    return len(active)<int(os.getenv('P14_CPU_WORKERS','15'))


def get_policy():
    q=s.get(PACK);f=W/PACK/'policy.npz'
    check(sha(f)==q['digest'],'policy file')
    with np.load(f)as z:return {k:z[k]for k in z.files},q['enabled']


def start(i):
    a=s.get(entry(i))
    if not a['entered']:return None
    f=W/entry(i)/'integration.npz'
    check(sha(f)==a['state'] and all(a['state']!=r[1]for r in s.get(PACK)['training_sources']),'entry')
    with np.load(f)as z:return z['q0'],z['state']


def matrix(out,i,h,initial,p,enabled,subset=None):
    if initial is None:
        return dict(parent=i,entered=False,rows=[],physical=0)
    d,worlds,r=c.scene(i)
    env=w2.sim.environment(policy.LIB);arms=policy.variants(enabled)
    if subset is not None:arms={k:arms[k]for k in subset}
    check(list(arms)[0]=='origin','reference first')
    # Separate physics for every policy, share only an identical saved physical trace.
    results=[];identical={};records=[]
    for name,config in arms.items():
        u=policy.parameters(p,config)
        put(out/'live.json',dict(at=now(),phase=name,completed=len(results),planned=len(arms)))
        a,z,e,ref,wet,lifts,trace,y=c.rollout(env,initial,d,worlds[h],r,u,library=policy.LIB)
        policy.verify_actor(a,trace,p,config)
        if name=='origin':
            same=z[:,:49].copy(); pre=trace[:100].copy();event=a['event']
        check(np.array_equal(pre,trace[:100])and a['event']==event,'clock and prior features')
        change=c.compare(a,z,event,same)
        a.update(key=name,variant=name,field=h,parameter_sha256=c.hash_array(u),
            policy_time_ok=bool(not a['probe_miss'] and not a['post_miss'] and a['on_time'] and
                          a['control_tick']<=2000.),
            action_by_launch=bool(change>=0 and (a['first_unloading']<0 or change<=a['first_unloading'])),
            declined=a['proposed']!=a['selected'] and not a['post_miss'],
            force_signal=worlds[h],actor_trace=len(records))
        records.append(trace)
        if a['ctrl_hash'] in identical:
            alias=identical[a['ctrl_hash']]
            check(all(a[k]==alias[k]for k in ('steps','stop','slip_m','work_J','utility')),'physical identity')
            a.update(saved_as=alias['key'],trajectory_sha256=alias['trajectory_sha256'])
        else:
            a.update(saved_as=name,trajectory_sha256=w2.store_trace(out/(name+'.npz'),z,e,ref,wet,lifts))
            identical[a['ctrl_hash']]=a
        results.append(a)
    table={x['key']:x for x in results}
    for v in results:
        if not v['key'].endswith('_return'):continue
        match=table[v['key'][:-7]+'_screen']
        check(v['pre']==match['pre']or v['probe_miss']or match['probe_miss'],'C pre')
        def command(q):
            with np.load(out/(q['saved_as']+'.npz')) as z:return z['command']
        u,vv=command(v),command(match);t=min(len(u),len(vv))
        ix=np.flatnonzero(np.any(u[:t]!=vv[:t],axis=1))
        change=int(ix[0]) if len(ix) else -1
        ordered=not (v['probe_miss']or match['probe_miss']or v['post_miss']or match['post_miss'])
        if ordered:
            check(v['before_decision']==match['before_decision'] and v['consumed']==match['consumed'],'C prefix')
            check(change<0 or (v['consumed']>=0 and change>=v['consumed']),'C before action')
        marks=[q['first_unloading'] for q in (v,match) if q['first_unloading']>=0]
        v.update(screen_difference=change,screen_matched=ordered,
                 screen_timely=bool(ordered and v['policy_time_ok']and match['policy_time_ok']and change>=0 and
                    (not marks or change<=min(marks))),
                 strictly_earlier=bool(ordered and change>=0 and marks and change<min(marks)))
    log=out/'trace.npz'
    np.savez_compressed(log,actor=np.stack(records))
    return dict(parent=i,field=h,entered=True,assignment=d,physical=len(results),unique_saved=len(identical),
                rows=results,source=sha(log),learned=enabled)


def report():
    q=s.get(PACK);counts=defaultdict(Counter);missing=[];seen=set();n=0;distinct=0
    variants=policy.variants(q['enabled'])
    for i in IDS:
        a=s.get(entry(i))
        if not a['entered']:missing.append(i);continue
        check(a['state']not in seen,'different starts');seen.add(a['state'])
        for h in range(4):
            t=s.get(job(i,h))
            check([r['variant']for r in t['rows']]==list(variants),'population')
            check(t['source']==sha(W/job(i,h)/'trace.npz'),'actor trace')
            n+=t['physical'];distinct+=t['unique_saved']
            for r in t['rows']:
                v=counts[r['variant']]
                v.update(n=1,qualified=r['qualified'],complete=r['completed'],bad=r['unverified_lifts'],
                         action=r['first_difference']>=0,eligible=r['consumed']>=0,late=r['probe_miss'] or r['post_miss'],
                         time_ok=r['policy_time_ok'],numerical_errors=not r['numerical_ok'],fallback=r['refused'])
    return dict(learned=q['enabled'],assignments=len(IDS)*4*len(policy.variants(True)),delivered=n,unique_saved=distinct,
                missing=missing,counts=counts,formal=False)


def run(out,row,rev):
    k,*args=row['args'];n=0
    if k=='pack':obj=policy.pack(out)
    elif k=='entry':
        from .m_run import fresh
        i=args[0];a=fresh(out,i);n=1
        obj=dict(parent=i,entered=a is not None,state=sha(out/'integration.npz') if a else None)
    elif k=='online':
        i,h=args;p,enabled=get_policy()
        obj=matrix(out,i,h,start(i),p,enabled)
        n=obj['physical']
    else:obj=report()
    put(out/'data.json',obj)
    return dict(status='measured' if obj.get('entered',True)else'no_entry',
                positions=row['positions'],physical=n,digest=sha(out/'data.json'))
