"""P8 simulation-only DAG. P04 is the sole publisher; O8 tasks are read only."""
from .common import *
from . import p8_motion as sim,p8_learn as alg,continuation as ct,j8,j2,w2
from collections import Counter,defaultdict
import numpy as np
PLAN=sim.PLAN;CFG=sim.CFG
SCOPE=CFG['scope']
LABEL='P14P8';PREFIX='P04-dev-PX14P8-';REG=PLAN.with_name('p8.json');D=W/LABEL
PENDING_GIB=30
SOURCE=PREFIX+'import';GATE=PREFIX+'gate';FREEZE=PREFIX+'freeze';VALID=PREFIX+'validation';END=PREFIX+'summary'
def key(i):return PREFIX+'control-'+sim.route(i)+'-'+str(i)
def fit(model,seed):return PREFIX+f'fit-{model}-{seed}'
def fits():return [fit(a,s)for s in CFG['seeds']for a in CFG['variants']]
def report(tag):return PREFIX+'report-'+tag
IDS={'later':sim.LATE,**sim.BLOCKS}
MAIN=('short','long')
def get(k):return ct.verified(os.environ['P04_SHA'],LABEL,k)
def load(write=False):return registry(sys.modules[__name__],write)
def build():
    rows={}
    add(rows,SOURCE,'report',['import'],0,ram=3,disk=1)
    for tag,ids in IDS.items():
        if tag in MAIN:continue
        for i in ids:
            planned=4*len(sim.design(tag,sim.is_long(i)))+int(tag!='later')
            add(rows,key(i),'control',[tag,i],planned,[SOURCE],ram=3 if tag=='later'else 4,disk=2)
    add(rows,GATE,'report',['gate'],0,[key(i)for i in IDS['later']],ram=5,disk=1)
    for seed in CFG['seeds']:
        for k in CFG['variants']:
            add(rows,fit(k,seed),'fit',['fit',k,seed],0,[GATE],gpu=4096,ram=5,disk=1)
    add(rows,FREEZE,'report',['freeze'],0,[GATE],ram=4,disk=1)
    add(rows,VALID,'report',['validate'],0,[FREEZE,*[key(i)for i in IDS['validation']]],ram=5,disk=1)
    for tag in MAIN:
        for i in IDS[tag]:
            planned=4*len(sim.design(tag,sim.is_long(i)))+1
            add(rows,key(i),'control',[tag,i],planned,[FREEZE],ram=4,disk=2)
    for tag in sim.BLOCKS:
        if tag!='validation':
            add(rows,report(tag),'report',['report',tag],0,[key(i)for i in IDS[tag]],ram=6,disk=1)
    add(rows,END,'summary',['summary'],0,[VALID,*[report(tag)for tag in sim.BLOCKS if tag!='validation']],ram=4,disk=1)
    return rows
def binding():
    return dict(protocol=sha(PLAN),kernel=sha(sim.LIB),M=sha(w2.m_speed.library),veto=j2.binding()['veto'],
                O8=sim.ORIGIN,tree=CFG['o8_tree'],policy=CFG['o8_policy'],formal=False)
def verify(t):check(all(t[k]==v for k,v in binding().items()),'immutable P8')
def await_inputs(t):
    for n in ['gate','freeze']:
        a,f=sim.prior(n);check(a['enabled']and read(f/'result.json')['registry']==CFG['o8_registry'],'sealed donor')
    check(list(range(17440,17952))==[i for block in sim.BLOCKS.values()for i in block],'reserved range')
    check(len(sim.LATE)==72 and Counter(sim.ASSIGN.values())=={0:24,5:18,10:18,15:18,20:18},'stratified time')
    check(not set(sim.TRAIN)&set(range(17440,17952)),'disjoint')
    for tag,ids in IDS.items():
        for duration in set(map(sim.is_long,ids)):
            for enabled in (False,True):
                arms=sim.design(tag,duration,enabled)
                check(len(arms)==len(set(arms.values())),'duplicate '+tag)
                check(all(a in arms and b in arms for a,b,_ in sim.pairs(tag,duration,enabled)),'unmatched arm')
    j2.params()
def group(r):return tuple(r['args'][:2])if r['args'][0]in ('fit','report')else r['args'][0]
def priority(row):
    tag,*args=row['args']
    if tag not in IDS:return (-1,tag,args[::-1])
    # Validation motions do not use trained weights. Score them only after freeze.
    share=dict(later=6,validation=2,clock=1,stress=1,preview=2,probe=2,short=5,long=8)
    return (IDS[tag].index(args[0])//share[tag],dict(later=0,preview=1,probe=2,validation=3,clock=4,
              stress=5,short=6,long=7)[tag],args[0])
def before_admission(rows,tasks):
    if tasks[GATE]['stage']=='done'and tasks[FREEZE]['stage']=='new':
        if not get(GATE)['enabled']:
            for k in fits():
                if tasks[k]['stage']=='new':tasks[k].update(stage='not_selected',reason='coverage or legal action spread insufficient')
        if any(tasks[k]['stage']in ('error','blocked')for k in fits()):
            tasks[FREEZE].update(stage='blocked',reason='incomplete paired models')
def admit(row,active,tasks,rows):
    tag=row['args'][0]
    if tag=='freeze'and not all(tasks[k]['stage']in ('done','not_selected')for k in fits()):return False
    if row['cost'][2]:return sum(bool(r['cost'][2])for r in active)<3
    # Read the existing owner's status. No signal, modification or competing publisher.
    current=read(sim.DONOR/'P14O8'/'latest.json')
    bound=int(os.environ.get('P14_CPU_WORKERS','15'))
    cap=bound if current['finished']else max(2,bound-len(current['active']))
    return sum(not r['cost'][2]for r in active)<cap
def fetch(k,name,field):
    rec=get(k);f=W/k/name;check(rec[field]==sha(f),'payload '+k)
    with np.load(f)as z:return dict(z)
def pack(learn):
    p=sim.oldpack()
    if learn and get(FREEZE)['enabled']:p.update(fetch(FREEZE,'policy.npz','weights'))
    else:p.update(fetch(SOURCE,'screen.npz','screen'))
    return p
def audit(out):
    data=sim.oldset();pack0=sim.oldpack();a,_=sim.prior('gate')
    check(len(data['parents'])==96 and len(set(a['states']))==96 and 'pre_mix'in pack0,'O8 + N8 inputs')
    for n,i in enumerate(sim.TRAIN):
        v,f=sim.prior('control-tree-'+str(i))
        check(v['entered']and a['states'][n]==v['state']==sha(f/'integration.npz'),'source entry')
    w,details=alg.predictor(data)
    f=out/'screen.npz';np.savez_compressed(f,opportunity=w)
    return dict(screen=sha(f),paired_inputs=a['states'],gate=details,source=sim.ORIGIN,
                copied_labels=False,formal=False,late_assignments=sorted(sim.ASSIGN.items()))
def simulate(out,tag,i):
    from .m_run import fresh
    if tag=='later':
        start,state=sim.entry(i)
        check(state==get(SOURCE)['paired_inputs'][i-sim.TRAIN.start],'origin')
    else:
        start=fresh(out,i,p8=True)
        if start is None:return dict(parent=i,entered=False,physical=1,groups=[],formal=False)
        state=sha(out/'integration.npz')
        check(state not in get(SOURCE)['paired_inputs'],'unseen new state')
    tree=tag in ('later','validation')
    learned=tag in MAIN and get(FREEZE)['enabled']
    models={}if tree else pack(learned)
    groups=[]
    for h in range(4):
        d=out/('field-'+str(h));d.mkdir()
        v=sim.branches(d,i,h,start)if tree else sim.control_panel(d,i,h,start,models,learned)
        check(v['digest']==sha(d/'trace.npz'),'field trace')
        for row in v['rows']:
            check(sha(d/(row['saved_as']+'.npz'))==row['trajectory_sha256']and
                  sha(d/(row['variant']+'-o8.npz'))==row['o8_trace']and
                  sha(d/(row['variant']+'-p8.npz'))==row['p8_trace'],'saved arm')
        put(d/'sealed-field.json',v);groups.append(v)
    return dict(entered=True,parent=i,groups=groups,state=state,learned=learned,formal=False,
                physical=int(tag!='later')+sum(a['physical']for a in groups))
def getfield(i):return get(key(i)),W/key(i)
def trainer(out,method,seed):
    t=fetch(GATE,'set.npz','digest')
    check(get(GATE)['enabled'],'gate')
    return alg.train(out,t,method,seed)
def weights(k,s):
    a=fit(k,s);v=get(a)
    check(v['parents']==list(sim.TRAIN)and v['training_view']==k and v['seed']==s and
          v['world']==sha(W/a/'world.pt'),'model origin')
    return fetch(a,'actor.npz','actor')
def freeze(out):
    if not get(GATE)['enabled']:return dict(enabled=False,formal=False,reason='no model; O8 and N8 controls only')
    return alg.assemble(out,fetch(GATE,'set.npz','digest'),weights)
def validation(out):
    t,v=alg.dataset(out,IDS['validation'],getfield,validation=True)
    enabled=get(FREEZE)['enabled']
    v.update(scored_after_freeze=True,learned=enabled,scores=alg.score(t,pack(enabled),enabled))
    return v
def summary(tag):
    ids=IDS[tag];items=[];states=[];missing=[]
    for i in ids:
        k=key(i);r=get(k)
        if not r['entered']:missing.append(i);continue
        check(sha(W/k/'integration.npz')==r['state'] and len(r['groups'])==4,'entry')
        states.append(r['state'])
        for h,g in enumerate(r['groups']):
            check(g['digest']==sha(W/k/('field-'+str(h))/'trace.npz'),'control file')
            arms={a['variant']:a for a in g['rows']}
            check(len({a['input_sha']for a in arms.values()})==1,'pair')
            items.append((i,h,g,arms))
    check(len(states)==len(set(states)),'independent evaluation')
    results=dict(tag=tag,states=states,no_entry=missing,formal=False,tables={})
    if not items:return results
    names=list(items[0][3])
    for speed in [None,.5,.9,1.2]:
        chosen=[r for r in items if speed is None or r[2]['mission']['speed']==speed]
        if not chosen:continue
        def paired(terms,k):
            dif=defaultdict(list)
            for i,h,g,z in chosen:
                if k in ('slip_per_m','work_J','rmse','load_mae','velocity_rmse')and not all(z[n]['completed']for n in terms):continue
                dif[i].append(sum(w*z[n][k]for n,w in terms.items()))
            return j8.interval([np.mean(b)for b in dif.values()])
        def summarize(r):
            events=[e for v in r for e in v['events8']]
            return dict(n=len(r),stops=dict(Counter(v['stop']or'end'for v in r)),
                  by_watch={str(k):dict(n=len(gg),clipped=sum(e.get('clipped',0)>=10 for e in gg),
                    only_one=sum(e['menu']<=1 for e in gg),veto=sum(e['veto']for e in gg))
                     for k in (0,1)for gg in [[e for e in events if e['watch']==k]]},
                  **{k:int(sum(a[k]for a in r))for k in ['qualified','completed','qualified_in_time','low_slip','all_pass',
                         'menu_one','probe_offers','gate_declines','active_no_choice','projected_feet','placements',
                         'n_decisions','n_active','pulse_ticks','clip_events','unverified_lifts','bad_after_four',
                         'over2ms','second_exposed','corrected_goals']})
        scores={name:summarize([z[name]for _,_,_,z in chosen])for name in names}
        pairs={};interactions={}
        for row in items[0][2]['comparisons']:
            a,b=row['arm'],row['reference']
            d=[int(z[a]['qualified'])-int(z[b]['qualified'])for _,_,_,z in chosen]
            pairs[a+'-'+b]=dict(rescued=d.count(1),damaged=d.count(-1),
                changed=sum(z[a]['ctrl_hash']!=z[b]['ctrl_hash']for _,_,_,z in chosen),
                effects={k:paired({a:1,b:-1},k)for k in ['qualified','qualified_in_time','all_pass','low_slip','rmse',
                              'work_J','slip_per_m','load_mae','velocity_rmse','active_no_choice']})
        terms={}
        if 'unified'in names:
            terms['representation_coverage']={'plain':1,'unified':1,'later':-1,'mirror':-1}
            terms['ABC']={m+a+n:p*q*r for m,p in [('B',1),('D',-1)] for a,q in [('A',1),('N',-1)]
                          for n,r in [('_early',1),('_base',-1)]}
        if 'packet_0_0'in names:
            for j in (1,2):
                terms['A_'+str(j)]={f'packet_{j}_0':1,f'packet_{j}_1':-1,'packet_0_0':-1,'packet_0_1':1}
        for a,z in terms.items():
            interactions[a]={k:paired(z,k)for k in ['qualified','qualified_in_time','all_pass','low_slip']}
        strata={}
        for mission in sorted({g['mission']['mission']for _,_,g,_ in chosen}):
            strata[mission]={k:summarize([z[k]for _,_,g,z in chosen if g['mission']['mission']==mission])for k in names}
        results['tables'][str(speed or 'all')]=dict(surfaces=len(chosen),scores=scores,
                          pairs=pairs,interactions=interactions,tasks=strata)
    return results
def finalize():
    train=get(GATE);validation=get(VALID)
    seen=set(get(SOURCE)['paired_inputs'])
    groups={}
    for v in [validation,*[get(report(tag))for tag in sim.BLOCKS if tag!='validation']]:
        check(not seen.intersection(v['states']),'disjointness')
        seen.update(v['states'])
        if 'tag'in v:groups[v['tag']]=v['tables']
    return dict(new_entries=len(seen)-len(sim.TRAIN),groups=groups,training=train,
                validation=validation,formal=False,immutable_donor=sim.ORIGIN)
def run(out,row,rev):
    tag,*args=row['args']
    if tag=='import':v=audit(out)
    elif tag in IDS:v=simulate(out,tag,*args)
    elif tag=='gate':v=alg.dataset(out,list(sim.TRAIN),getfield)[1]
    elif tag=='fit':v=trainer(out,*args)
    elif tag=='freeze':v=freeze(out)
    elif tag=='validate':v=validation(out)
    elif tag=='report':v=summary(args[0])
    elif tag=='summary':v=finalize()
    else:raise ValueError(tag)
    f=out/'data.json';put(f,v)
    return dict(positions=row['positions'],physical=v.get('physical',0),status='measured',digest=sha(f))
