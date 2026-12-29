"""O8 developer simulation only. One frozen graph, distinct W61 tickets, existing P04 uploader."""
from .common import *
from . import o8_motion as sim,o8_limit as limit,o8_learn as learn,j8,j2,w2,continuation as ct
from p09.reward import scoped
from collections import Counter,defaultdict
from types import SimpleNamespace
import numpy as np
LABEL='P14O8'
PREFIX='P04-dev-PX14O8-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/o8-protocol.json'
REG=PLAN.with_name('o8.json')
CFG=sim.CFG
SCOPE=CFG['scope']
GATE=PREFIX+'gate';FREEZE=PREFIX+'freeze';CHECK=PREFIX+'validation';END=PREFIX+'summary'
PENDING_GIB=40
IDS={'tree':list(sim.TRAIN)+list(sim.VAL),'traction':sim.FLOW,'probe':sim.PROBE,
     'clock':sim.CLOCK,'joint7':sim.SHORT,'joint12':sim.LONG,'stress':sim.STRESS}
def job(tag,i):return PREFIX+'control-'+tag+'-'+str(i)
def case(i,h):return job('limit',i)+'-'+str(h)
def fit(method,seed):return PREFIX+'fit-'+method+'-'+str(seed)
def fit_keys():return [fit(k,s)for s in CFG['seeds']for k in CFG['models']]
def report(tag):return PREFIX+'report-'+tag
def get(k):return ct.verified(os.environ['P04_SHA'],LABEL,k)
def load(write=False):return registry(sys.modules[__name__],write)
def build():
    rows={};groups=defaultdict(list)
    for i,h,_,_ in limit.cases():
        groups['limit'].append(add(rows,case(i,h),'control',['limit',i,h],len(limit.variants()),ram=3,disk=1))
    for tag,ids in IDS.items():
        for i in ids:
            if tag.startswith('joint'):continue
            count=1+4*len(sim.design(tag,sim.long_route(tag,i)))
            groups[tag].append(add(rows,job(tag,i),'control',[tag,i],count,ram=4,disk=2))
    add(rows,GATE,'report',['gate'],0,[job('tree',i)for i in sim.TRAIN],ram=4,disk=1)
    for seed in CFG['seeds']:
        for kind in CFG['models']:
            add(rows,fit(kind,seed),'fit',['fit',kind,seed],0,[GATE],gpu=4096,ram=5,disk=1)
    add(rows,FREEZE,'report',['freeze'],0,[GATE],ram=4,disk=1)
    add(rows,CHECK,'report',['validation'],0,[FREEZE,*[job('tree',i)for i in sim.VAL]],ram=4,disk=1)
    for tag in ('joint7','joint12'):
        for i in IDS[tag]:
            n=1+4*len(sim.design(tag,sim.long_route(tag,i)))
            groups[tag].append(add(rows,job(tag,i),'control',[tag,i],n,[FREEZE],ram=4,disk=2))
    for tag,ks in groups.items():
        add(rows,report(tag),'report',['report',tag],0,ks,ram=6,disk=1)
    add(rows,END,'summary',['summary'],0,[CHECK,*[report(tag)for tag in groups]],ram=4,disk=1)
    return rows

def binding():
    return dict(protocol=sha(PLAN),archive=sha(limit.SHEET),kernel=sha(sim.LIB),
                veto=j2.binding()['veto'],M=sha(w2.m_speed.library),N8=sim.N,formal=False)
def verify(t):check(all(t[k]==v for k,v in binding().items()),'O8 binding')
def await_inputs(t):
    b=read(ct.root(sim.N)/'P14N8'/'complete.json')
    check(b['phase']=='complete'and b['published']==195 and b['source']==sim.N,'donor')
    sim.donor();j2.params()
    ids=[i for x in IDS.values()for i in x]
    check(ids==list(range(16928,17440))and len(set(ids))==512,'new starts')
    for tag in IDS:
        for long in (False,True):
            for on in (False,True):
                v=sim.design(tag,long,on)
                check(len(set(v.values()))==len(v),'duplicate variant '+tag)
                check(all(k in v and l in v for k,l,_ in sim.pairs(tag,long,on)),'invalid comparison')

def group(row):return tuple(row['args'][:2])if row['args'][0]in ('fit','report')else row['args'][0]
def priority(row):
    tag,*args=row['args']
    if tag in ('gate','fit','freeze','validation','report','summary'):
        return (-1,0,tag,args[::-1])
    if tag=='tree'and args[0] in sim.VAL:return (2,args[0],tag,args)
    if tag=='limit':n=(args[0]*7+args[1]*11)%64
    else:n=args[0]-IDS[tag][0]
    return (0,n//dict(tree=6,traction=2,probe=2,clock=1,stress=1,limit=2,joint7=4,joint12=8)[tag],tag,args)

def before_admission(rows,tasks):
    if tasks[GATE]['stage']=='done'and tasks[FREEZE]['stage']=='new':
        if not get(GATE)['enabled']:
            for k in fit_keys():
                if tasks[k]['stage']=='new':tasks[k].update(stage='not_selected',reason='O8 learning opportunity closed')
        if any(tasks[k]['stage']in ('error','blocked')for k in fit_keys()):
            tasks[FREEZE].update(stage='blocked',reason='incomplete seed or model')

def admit(row,active,tasks,rows):
    tag=row['args'][0]
    if tag=='freeze'and not all(tasks[k]['stage']in ('done','not_selected')for k in fit_keys()):return False
    if row['cost'][2]:return sum(bool(r['cost'][2])for r in active)<3
    n=int(os.getenv('P14_CPU_WORKERS','14'))
    return sum(not r['cost'][2]for r in active)<n

def data(k,name='set.npz'):
    a=get(k);f=W/k/name
    check(a['digest']==sha(f),'file '+name)
    with np.load(f)as z:return dict(z)
def package():
    p=sim.donor()
    if get(FREEZE)['enabled']:p.update(data(FREEZE,'policy.npz'))
    return p

def motion(out,tag,i):
    start=sim.m_run.fresh(out,i,o8=True)
    if start is None:return dict(parent=i,entered=False,physical=1,groups=[],formal=False)
    use=tag.startswith('joint')
    enabled=get(FREEZE)['enabled']if use else True
    models=package()if use else {}if tag=='tree'else sim.donor()
    groups=[]
    for h in range(4):
        dst=out/('field-'+str(h));dst.mkdir()
        g=sim.panel(dst,tag,i,h,start,models,enabled)
        check(sha(dst/'trace.npz')==g['digest'],'panel trace')
        for a in g['rows']:
            check(sha(dst/(a['saved_as']+'.npz'))==a['trajectory_sha256'] and
                  sha(dst/(a['variant']+'-o8.npz'))==a['o8_trace'],'arm signature')
        put(dst/'sealed-field.json',g);groups.append(g)
    return dict(parent=i,entered=True,state=sha(out/'integration.npz'),formal=False,
                physical=1+sum(g['physical']for g in groups),groups=groups,new_policy=bool(use and enabled))

def dataset(ids):
    cached={job('tree',i):get(job('tree',i))for i in ids}
    table=scoped(j8.table,job=job,s=SimpleNamespace(get=cached.get))
    t,states,invalid=table(ids)
    targets=[];continuation=[]
    for i in t['parents']:
        for g in cached[job('tree',i)]['groups']:
            for a in g['rows']:
                targets.append(a['reserve_targets']);continuation.append([a['slip_per_m'],a['joint_margin']])
    aux=np.asarray(targets).reshape(*t['U'].shape,6,2)
    phys=np.asarray(continuation).reshape(*t['U'].shape,2)
    t['Y'][...,6:8]=aux
    # Discount excessive sliding and exhausted range, without changing binary qualification.
    penalty=.16*np.clip((phys[...,0]-.03)/.07,0,1)+.10*np.clip((.07-phys[...,1])/.07,0,1)
    t['original']=t['U'].copy();t['U']=t['U']*(1-penalty)
    check(np.isfinite(t['Y']).all()and np.isfinite(t['U']).all()and
          np.array_equal(t['original']>0,t['U']>0),'finite labels')
    return t,states,invalid

def seal(out,validation=False):
    ids=sim.VAL if validation else sim.TRAIN
    t,states,invalid=dataset(ids)
    u=t['original'];g=CFG['gate']
    opportunity=j8.j4.bounds(u);passed=j8.j4.bounds(u>0);legal=float(t['L'].mean())
    ok=bool(len(states)==len(ids)and not invalid and legal>=g['legal']and
            (max(opportunity['conditional_gap'])>=g['utility']or max(passed['conditional_gap'])>=g['strict']))
    f=out/'set.npz';np.savez_compressed(f,**t)
    v=dict(digest=sha(f),states=states,parents=t['parents'].tolist(),measured=int(u.size),invalid=invalid,legal=legal,
           opportunity=opportunity,passed=passed,enabled=ok,formal=False)
    if validation:
        check(set(states).isdisjoint(get(GATE)['states']),'validation overlap')
        v['enabled']=get(FREEZE)['enabled']
        v['scores']=learn.validate(t,package())if v['enabled']else []
    return v
def trained(kind,seed):
    k=fit(kind,seed);info=get(k)
    check(info['parents']==list(sim.TRAIN)and info['actor']==sha(W/k/'actor.npz')and
          info['world']==sha(W/k/'world.pt'),'weight provenance')
    with np.load(W/k/'actor.npz')as z:return dict(z)

def summarize(tag):
    if tag=='limit':
        panels=[]
        for i,h,_,why in limit.cases():
            v=get(case(i,h))
            for r in v['rows']:
                panels.append(dict(parent=i,field=h,reason=why,**{n:r[n]for n in
                             ['variant','first_change','matched_prefix','qualified','rescued','damaged','slip_per_m','stop']}))
        return dict(tag=tag,rows=panels,formal=False)
    missing=[];states=[];items=[];physical=0
    for i in IDS[tag]:
        k=job(tag,i);a=get(k)
        physical+=a['physical']
        if not a['entered']:
            missing.append(i);continue
        check(a['state']==sha(W/k/'integration.npz')and len(a['groups'])==4,'entry')
        states.append(a['state'])
        for h,g in enumerate(a['groups']):
            v={r['variant']:r for r in g['rows']}
            check(sha(W/k/('field-'+str(h))/'trace.npz')==g['digest']and
                 len({r['input_sha']for r in v.values()})==1,'same start')
            items.append((i,h,v,g))
    check(len(states)==len(set(states)),'duplicate state')
    result=dict(tag=tag,states=states,missing=missing,positions_measured=physical,formal=False,tables={})
    if not items:return result
    names=list(items[0][2]);allowed=items[0][3]['comparisons']
    for speed in [None,.5,.9,1.2]:
        selected=[row for row in items if not speed or row[3]['mission']['speed']==speed]
        if not selected:continue
        def paired(terms,key):
            data=defaultdict(list)
            for i,h,v,g in selected:
                if key in ('work_J','slip_per_m','rmse')and not all(v[a]['completed']for a in terms):continue
                data[i].append(sum(w*v[k][key]for k,w in terms.items()))
            return j8.interval([np.mean(a)for a in data.values()])
        scores={};pairs={}
        for nm in names:
            r=[v[nm]for _,_,v,_ in selected]
            scores[nm]=dict(n=len(r),stops=dict(Counter(a['stop']or 'end'for a in r)),
               load_mae=float(np.mean([a['load_mae']for a in r])),velocity_rmse=float(np.mean([a['velocity_rmse']for a in r])),
               mean_of_run_p95_us=np.mean([a['timing_us'][1]for a in r],axis=0).tolist(),
               **{m:int(sum(a[m]for a in r))for m in ['completed','qualified','qualified_in_time','all_pass','low_slip',
                      'n_decisions','n_active','unverified_lifts','limited_ticks','over2ms','pulse_ticks','second_exposed']})
        for t in allowed:
            a,b=t['arm'],t['reference']
            dif=[int(v[a]['qualified'])-int(v[b]['qualified'])for _,_,v,_ in selected]
            pairs[a+'-'+b]=dict(rescued=dif.count(1),damaged=dif.count(-1),
                     changed=sum(v[a]['ctrl_hash']!=v[b]['ctrl_hash']for _,_,v,_ in selected),
                     effects={k:paired({a:1,b:-1},k)for k in ['qualified','qualified_in_time','low_slip','all_pass','work_J','slip_per_m','rmse']})
        interactions={}
        for freq in ('full','early','packet'):
            if freq+'_0_0' in names:
                for j in [1,2]:
                    terms={f'{freq}_{j}_0':1,f'{freq}_{j}_1':-1,freq+'_0_0':-1,freq+'_0_1':1}
                    interactions[f'{freq}_{j}']={k:paired(terms,k)for k in ['qualified','all_pass','qualified_in_time']}
        if tag.startswith('joint'):
            terms={m+'_'+a+'_'+c:x*y*z for m,x in [('B',1),('D',-1)]for a,y in [('active',1),('natural',-1)]
                   for c,z in [('guard',1),('screen',-1)]}
            interactions['conditional_ABC']={k:paired(terms,k)for k in ['qualified','all_pass','qualified_in_time']}
        result['tables'][str(speed or 'all')]=dict(assigned=len(selected),scores=scores,pairs=pairs,interactions=interactions)
    return result

def finalize():
    all_states=set();groups={}
    for tag in ['limit',*IDS]:
        v=get(report(tag))
        if tag=='limit':
            groups[tag]={}
            for r in v['rows']:
                b=groups[tag].setdefault(r['variant'],dict(matched=0,effective=0,rescued=0,damaged=0))
                b['matched']+=int(r['matched_prefix'])
                b['effective']+=int(r['matched_prefix'] and r['first_change']>=0)
                for k in ['rescued','damaged']:b[k]+=int(r[k])
            continue
        check(not all_states.intersection(v['states']),'duplicate initial state')
        all_states.update(v['states'])
        groups[tag]=dict(missing=v['missing'],tables=v['tables'])
    return dict(groups=groups,independent_entries=len(all_states),training=get(GATE)['enabled'],
                validation=get(CHECK)['scores'],formal=False)

def run(out,row,rev):
    tag,*args=row['args']
    if tag=='limit':v=limit.run(out,*args)
    elif tag in IDS:v=motion(out,tag,*args)
    elif tag=='gate':v=seal(out)
    elif tag=='validation':v=seal(out,True)
    elif tag=='fit':v=learn.train(out,data(GATE),*args)
    elif tag=='freeze':
        v=learn.assemble(out,data(GATE),trained)if get(GATE)['enabled']else dict(enabled=False,formal=False,baseline='N8')
    elif tag=='report':v=summarize(args[0])
    elif tag=='summary':v=finalize()
    else:raise ValueError(tag)
    f=out/'data.json';put(f,v)
    return dict(positions=row['positions'],physical=v.get('physical',0),status='measured',digest=sha(f))
