"""U5, a single fixed graph for paired rollouts, gated event learning and fresh execution.

The old routines are reused as pure kernels. Every state, training array and model
in this graph has a U5 owner. No old study is re-issued and no J4 labels enter.
"""
from .common import *
from . import u5_drive as motion,j4,j2,b4_table as table,b4_eval as evaluate,z5,z5_policy as policy,s
from p09.reward import scoped
import numpy as np,itertools,types
from collections import Counter,defaultdict

LABEL='P14U5';PREFIX='P04-dev-PX14U5-'
D=W/LABEL;GPU=True
PLAN=motion.PLAN;REG=PLAN.with_name('u5.json')
CFG=motion.CFG;SCOPE=CFG['scope']
TRAIN,VAL,TEST=motion.TRAIN,motion.VAL,motion.TEST
GATE=PREFIX+'train'
OUTER=PREFIX+'validation'
PACK=PREFIX+'pack'
END=PREFIX+'summary'
PAIRS=list(itertools.product(CFG['budgets'],CFG['paired_seeds']))
ANCHORS={'natural_highrate':0,'natural_right':1}


def panel(i):return PREFIX+f'control-{i}'
def model(b,k):return PREFIX+f'fit-{b}-{k}'
def validation(b,k):return PREFIX+f'forecast-{b}-{k}'


def variants(use):
    choices=policy.variants(use)
    result={('internal'if k=='grip'else k):a for k,a in choices.items()}
    # Under either gate outcome, compare screening vs reranking after forced probes too.
    for j in (1,2):
        for mode,kind in [(1,'screen'),(2,'return')]:
            result[f'rule_{j}_{kind}']=('rule',j,-1,0,mode)
    return result


def build():
    rows={}
    for i in TRAIN:add(rows,panel(i),'control',['tree',i],73,ram=4,disk=2)
    add(rows,GATE,'report',['train'],0,[panel(i)for i in TRAIN],ram=3,disk=1)
    for i in VAL:add(rows,panel(i),'control',['tree',i],73,[GATE],ram=4,disk=2)
    add(rows,OUTER,'report',['validation'],0,[GATE,*[panel(i)for i in VAL]],ram=3,disk=1)
    for b,k in PAIRS:
        add(rows,model(b,k),'fit',['fit',b,k],0,[GATE],ram=5,gpu=6144,disk=1)
        add(rows,validation(b,k),'report',['evaluate',b,k],0,[GATE,OUTER,model(b,k)],ram=4,disk=1)
    add(rows,PACK,'report',['pack'],0,[GATE,OUTER],ram=3,disk=1)
    for i in TEST:add(rows,panel(i),'control',['online',i],1+4*(len(variants(True))+2),[PACK],ram=4,disk=2)
    add(rows,END,'summary',['summary'],0,[GATE,OUTER,PACK,*[panel(i)for i in TEST]],ram=3,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),tree=sha(motion.LIB),online=sha(motion.ONLINE),
        veto=j2.binding()['veto'],M=sha(motion.w2.m_speed.library),B_protocol=sha(table.PLAN),Z_protocol=sha(policy.PLAN))
def verify(t):check(t==dict(t,**binding()),'U5 source drift')


def await_inputs(t):
    from . import g4,l4,w4,e5,w3
    old=[*g4.IDS,*l4.IDS,*w4.IDS,*e5.IDS,*w3.IDS,*motion.w2.IDS,*j4.IDS,*motion.core.TEST]
    check(set([*TRAIN,*VAL,*TEST]).isdisjoint(old)and len(set([*TRAIN,*VAL,*TEST]))==192,'split overlap')
    check((len(TRAIN),len(VAL),len(TEST))==(96,32,64) and CFG['arm']==motion.core.CFG['arm'],'split and event')
    check(CFG['delivery_budget']==policy.CFG['budget']==2 and len(PAIRS)==10 and len(variants(True))==38
        and len(variants(False))==15,'menu')
    check(table.CFG['temperature']==policy.CFG['temperature']and
          table.CFG['penalty']==policy.CFG['feedback_penalty']and table.CFG['hidden']==motion.core.HIDDEN,'ABI')
    for lane in ['J4','B4','Z5','H4','D6']:
        q=read(BASE/('MCP-RL-p04-'+CFG[lane][:12])/'work/p04'/('P14'+lane)/'boundary.json')
        check(q['source']==CFG[lane],'predecessor identity')
        if lane=='H4':check(q['veto']==t['veto']and q['M']==t['M'],'same controller')


def priority(row):
    action,*v=row['args']
    return (['train','validation','fit','evaluate','pack','tree','online','summary'].index(action),v)


def before_admission(rows,tasks):
    if tasks[GATE]['stage']=='done'and not s.get(GATE)['summary']['eligible']:
        for b,k in PAIRS:
            for job in [model(b,k),validation(b,k)]:
                if tasks[job]['stage']=='new':tasks[job].update(stage='not_selected',reason='U5 training opportunity below frozen B4 threshold')


def admit(row,active,tasks,rows):
    action=row['args'][0]
    if action=='pack':
        return all(tasks[validation(b,k)]['stage']in ('done','not_selected','error','blocked')for b,k in PAIRS)
    if action=='fit'and sum(a['cost'][2]>0 for a in active)>=2:return False
    return len(active)<int(os.getenv('P14_CPU_WORKERS','4'))


# J4 acquisition and Z5 physical evaluation share their tested prefix and deadline checks.
tree=scoped(j4.tree,sim=motion)
actor=types.SimpleNamespace(LIB=motion.ONLINE,variants=variants,parameters=policy.parameters,verify_actor=policy.verify_actor)
physical=scoped(z5.matrix,c=motion,policy=actor)


def online(out,i,h,start,models,enabled,subset=None,anchors=True):
    q=physical(out,i,h,start,models,enabled,subset)
    if not anchors or not q['entered']:return q
    d,worlds,r=motion.scene(i)
    env=motion.w2.sim.environment(motion.ONLINE)
    natural=policy.parameters(models,variants(False)['origin'])
    origin=q['rows'][0]
    with np.load(out/(origin['saved_as']+'.npz'))as v:reference=v['command']
    for name,sensor in ANCHORS.items():
        a,z,e,ref,wet,lifts,trace,y=motion.rollout(env,start,d,worlds[h],r,natural,library=motion.ONLINE,sensor=sensor)
        policy.verify_actor(a,trace,models,variants(False)['origin'])
        check(origin['input_sha']==a['input_sha']and np.array_equal(z[0,37:49],reference[0]),'anchor initial')
        n=min(len(z),len(reference));diff=np.flatnonzero(np.any(z[:n,37:49]!=reference[:n],axis=1))
        a.update(variant=name,key=name,field=h,first_difference=int(diff[0])if len(diff)else -1,
          saved_as=name,policy_time_ok=bool(a['on_time']and not a['probe_miss']and not a['post_miss']and a['control_tick']<=2000.),
          parameter_sha256=motion.hash_array(natural),trajectory_sha256=motion.w2.store_trace(out/(name+'.npz'),z,e,ref,wet,lifts))
        q['rows'].append(a);q['physical']+=1;q['unique_saved']+=1
    return q


def packed():
    a=s.get(PACK);file=W/PACK/'policy.npz'
    check(sha(file)==a['digest'],'policy')
    with np.load(file)as z:params={k:z[k]for k in z.files}
    return params,a


def run_panel(out,kind,i):
    from .m_run import fresh
    train=kind=='tree'
    check((train and (i in TRAIN or i in VAL))or(not train and i in TEST),'task scope')
    start=fresh(out,i)
    if start is None:return dict(parent=i,entered=False,physical=1,groups=[])
    state=sha(out/'integration.npz')
    if not train:
        params,info=packed()
        check(state not in set(info['excluded_states']),'new integration state')
    n=1;groups=[]
    for h in range(4):
        put(out/'live.json',dict(at=now(),phase=kind,field=h,completed=n,planned=73 if train else 1+4*(len(variants(info['enabled']))+2)))
        dest=out/('field-'+str(h));dest.mkdir()
        result=tree(dest,start,i,h)if train else online(dest,i,h,start,params,info['enabled'])
        check(result['entered']and result['parent']==i and result['field']==h,'field')
        n+=result['physical'];groups.append(result)
    check(n==(73 if train else 1+4*(len(variants(info['enabled']))+2)),'U5 physical total')
    return dict(parent=i,entered=True,phase=kind,state=state,groups=groups,physical=n)

def block_reader(root,i,h,group):
    # b4_table.read_tree is a numerical verifier. Its input here is a U5 child path only.
    identity=types.SimpleNamespace(job=lambda p,g:panel(p)+'/field-'+str(g))
    read=scoped(table.read_tree,j4=identity,j4_core=motion,signed=lambda _:group,UP=root)
    return read(i,h)


def assemble(out,ids,rev):
    items=[];parts=[];states=[];missed=[]
    for i in ids:
        v=s.get(panel(i))
        if not v['entered']:missed.append(i);continue
        check(v['parent']==i and v['state']==sha(W/panel(i)/'integration.npz')and v['phase']=='tree','tree state')
        states.append([i,v['state']])
        for h,group in enumerate(v['groups']):
            rows,values=block_reader(W,i,h,group)
            items.extend(rows);parts.append(values)
    check(len(states)==len(set(h for i,h in states))and len(parts)==4*len(states),'distinct starts')
    check(len(parts)>0,'no entries')
    if ids==VAL:
        train={t[1]for t in s.get(GATE)['identities']}
        check(all(t[1]not in train for t in states),'training and validation overlap')
    rows={k:np.stack(a).reshape(len(states),4,*a[0].shape)for k,a in zip('XYVULR',zip(*parts))}
    file=out/'matrix.npz'
    np.savez_compressed(file,parents=np.array([i for i,_ in states]),**rows)
    return dict(summary=j4.review(items),identities=states,missing=missed,source_commit=rev,
                rows=len(items),sha256=sha(file))


def dataset(key,rev):
    check(key in (GATE,OUTER),'split')
    return scoped(table.unpack,REV=rev)(W/key,s.get(key),TRAIN if key==GATE else VAL)


def plan_delivery(out,rev):
    a=s.get(GATE);use=a['summary']['eligible']
    t=dataset(GATE,rev);weights=[];proof=[]
    if use:
        k=CFG['delivery_budget']
        for seed in CFG['paired_seeds']:
            work=model(k,seed);fit=s.get(work);p=W/work/'actor.npz'
            check(sha(p)==fit['files']['actor.npz']and fit['training_parents']==t['parents'].tolist(),'new U5 actor')
            with np.load(p)as z:one={j:z[j]for j in z.files}
            check(np.array_equal(one['selection'],table.inclusion(t['U'],seed,k)),'capacity match')
            weights.append(one);proof.append(sha(p))
    candidates=policy.make_table(t,weights)
    file=out/'policy.npz';np.savez_compressed(file,**candidates)
    states=[r[1]for r in a['identities']+s.get(OUTER)['identities']]
    check(len(set(states))==len(states),'separate entries')
    return dict(enabled=use,digest=sha(file),models=proof,fixed=candidates['fixed'].tolist(),
        source=rev,excluded_states=states,training_parents=t['parents'].tolist())


def report():
    a=s.get(PACK)
    keys=list(variants(a['enabled']))+list(ANCHORS)
    results=defaultdict(Counter);seen=set();missing=[];checked=0
    for i in TEST:
        v=s.get(panel(i))
        if not v['entered']:missing.append(i);continue
        check(v['state']not in seen and v['state']not in a['excluded_states'],'delivery split')
        seen.add(v['state'])
        check(sha(W/panel(i)/'integration.npz')==v['state']and v['physical']==1+4*len(keys),'entry count')
        for h,part in enumerate(v['groups']):
            check(part['field']==h and part['parent']==i and part['assignment']==motion.scene(i)[0],'online scenario')
            check(part['source']==sha(W/panel(i)/('field-'+str(h))/'trace.npz'),'actor evidence')
            check([r['variant']for r in part['rows']]==keys,'same population')
            checked+=len(keys)
            for r in part['rows']:
                results[r['variant']].update(n=1,qualified=r['qualified'],complete=r['completed'],
                    bad=r['unverified_lifts'],feasible=r['feasible_ticks'],balanced=r['balanced_ticks'],
                    pulse=r['probe_internal_ticks'],probe_miss=bool(r['probe_miss']),post_miss=bool(r['post_miss']),
                    physically_changed=r['first_difference']>=0,numerical_errors=not r['numerical_ok'],
                    timely=r.get('screen_timely',False),early=r.get('strictly_earlier',False))
    report=dict(learned=a['enabled'],counts=results,missing=missing,delivered=checked,
         train=s.get(GATE)['summary'],validation=s.get(OUTER)['summary'],fixed=a['fixed'],formal=False,fits=0)
    if a['enabled']:
        for budget in CFG['budgets']:
            rows=[s.get(validation(budget,seed))for seed in CFG['paired_seeds']]
            check(all(r['parents']==rows[0]['parents']for r in rows),'paired studies')
            report['budget_'+str(budget)]=evaluate.paired(rows);report['fits']+=len(rows)
    return report


def run(out,row,rev):
    action,*args=row['args']
    if action in ('tree','online'):v=run_panel(out,action,args[0])
    elif action in ('train','validation'):v=assemble(out,TRAIN if action=='train'else VAL,rev)
    elif action=='fit':
        from . import b4_learn as learn
        v=learn.train(out,dataset(GATE,rev),*args)
    elif action=='evaluate':
        k=model(*args)
        v=evaluate.assess(dataset(GATE,rev),dataset(OUTER,rev),out,W/k,s.get(k))
    elif action=='pack':v=plan_delivery(out,rev)
    elif action=='summary':v=report()
    else:raise ValueError(action)
    put(out/'data.json',v)
    return dict(status='measured' if v.get('entered',True)else'no_entry',physical=v.get('physical',0),
                positions=row['positions'],digest=sha(out/'data.json'))
