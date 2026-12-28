"""M8 independent developmental ablations. No J8 label or test reuse."""
from .common import *
from . import continuation as ct,r8_salvage as salvage,m8_driver as sim,j8,j2,w2
from collections import Counter,defaultdict
import numpy as np

ledger=ct.Ledger('m8')
LABEL=ledger.label;PREFIX=ledger.prefix;REG=ledger.reg;D=ledger.D
PLAN=ROOT/'experiments/terrain_memory/p14/m8-protocol.json'
CFG=read(PLAN);GPU=False
P='P04-dev-PX14M8-';GATE=P+'freeze';END=ledger.key(P+'summary')
IDS=list(sim.SINGLE)+list(sim.MULTI)
def job(i,learned):return P+('learned-'if learned else 'rule-')+str(i)
def full():
    rows={}
    add(rows,GATE,'report',['freeze'],0,ram=3,disk=1)
    for i in IDS:
        add(rows,job(i,False),'control',['rule',i],57,ram=4,disk=2)
        add(rows,job(i,True),'control',['learned',i],4*len(sim.design(True,i in sim.MULTI)),[GATE,job(i,False)],ram=4,disk=2)
    add(rows,P+'independent','report',['independent'],0,[job(i,False)for i in IDS],ram=4,disk=1)
    add(rows,P+'summary','summary',['summary'],0,[GATE,P+'independent'],ram=5,disk=1)
    return rows
def load(write=False):return ledger.register(full(),PLAN,write)
def binding():
    return dict(upstream=CFG['upstream'],protocol=sha(PLAN),kernel=sha(sim.LIB),M=sha(w2.m_speed.library),
                veto=j2.binding()['veto'],ancestry=sha(ledger.H),epoch=ledger.epoch)
def verify(row):check(row==dict(row,**binding()),'bound M8')
def await_inputs(t):
    ledger.check()
    b=read(ct.root(CFG['upstream'])/'P14R8'/'boundary.json')
    check(b['source']==t['upstream'] and b['M']==t['M'] and b['veto']==t['veto'],'donor')
    check(len(set(IDS))==96 and min(IDS)>=16800 and max(IDS)<16900,'splits')
    check([sim.MULTI.start,sim.MULTI.stop]==CFG['repeat']and
          [sim.SINGLE.start,sim.SINGLE.stop]==CFG['single'],'ranges')
    for learn in (False,True):
        for long in (False,True):
            arms=sim.design(learn,long)
            check(all(a in arms and b in arms and a!=b for a,b,_ in sim.comparisons(learn,long)),'pairs')
def donor():
    return list(ct.root(CFG['upstream']).glob('P14R8*/accepted/P04-dev-PX14R8-e*-J8-freeze.json'))
def priority(r):
    a,*args=r['args']
    return (['freeze','learned','independent','rule','summary'].index(a),args[0]%32 if args else -1,args)
def group(r):return r['args'][0]
def before_admission(rows,tasks):
    shadow=ledger.shadow(tasks,rows)
    if shadow[GATE]['stage']=='done'and not ledger.get(GATE)['enabled']:
        for i in IDS:
            v=shadow[job(i,True)]
            if v['stage']=='new':v.update(stage='not_selected',reason='original R8 gate closed')
    if any(shadow[job(i,True)]['stage']in ('error','blocked')for i in IDS):
        q=shadow[P+'summary']
        if q['stage']=='new':q.update(stage='blocked',reason='missing paired result')
def admit(row,active,tasks,rows):
    k=row['args'][0]
    if k=='freeze':return bool(donor())
    if k=='summary':
        z=ledger.shadow(tasks,rows)
        return all(z[job(i,True)]['stage']in ('done','not_selected')for i in IDS)
    return len(active)<int(os.getenv('P14_CPU_WORKERS','3'))
def package(out):
    markers=donor()
    check(len(markers)==1,'one trained or closed freeze')
    m=markers[0];rev=CFG['upstream'];key=m.stem
    info=ct.verified(rev,m.parent.parent.name,key)
    if not info['enabled']:return dict(enabled=False,key=key,formal=False)
    check(set(IDS).isdisjoint(info['parents'])and info['parents']==list(j8.plant.TRAIN),'training membership')
    file=ct.root(rev)/key/'policy.npz'
    check(sha(file)==info['weights'],'policy')
    with np.load(file)as z:weights=sim.combine(dict(z))
    f=out/'fusion.npz';np.savez_compressed(f,**{k:v for k,v in weights.items()if k.startswith(('pre_','post_'))})
    return dict(enabled=True,weights=sha(f),origin=sha(file),key=key,formal=False)
def motion(out,i,use):
    k=job(i,use);prior=ledger.previous(k);models={}
    if use:
        p=ledger.get(GATE);f=ledger/GATE/'fusion.npz'
        check(p['enabled']and p['weights']==sha(f),'unfrozen')
        with np.load(f)as z:models=dict(z)
        ref=job(i,False);old=ledger.get(ref)
        if not old['entered']:return dict(entered=False,parent=i,physical=0,groups=[])
        f=ledger/ref/'integration.npz';key=sha(f);check(key==old['state'],'same physics')
        with np.load(f)as z:start=z['q0'],z['state']
    else:
        start,_=salvage.entry(out,prior,i,True)
        if start is None:return dict(entered=False,parent=i,physical=1,groups=[])
        key=sha(out/'integration.npz')
    groups=[]
    for h in range(4):
        dst=out/('field-'+str(h));dst.mkdir()
        saved=next((q/dst.name for q in prior if (q/dst.name/'sealed-field.json').exists()),None)
        if saved:
            v=read(saved/'sealed-field.json')
            for f in saved.glob('*.npz'):salvage.linked(f,dst/f.name)
            check(sha(dst/'trace.npz')==v['digest'] and v['parent']==i and v['field']==h,'panel binding')
            for a in v['rows']:check(sha(dst/(a['saved_as']+'.npz'))==a['trajectory_sha256'],'preserved arm')
        else:v=sim.panel(dst,i,h,start,models,use)
        salvage.cp.cache_field(dst,v);groups.append(v)
    return dict(parent=i,state=key,entered=True,groups=groups,physical=int(not use)+sum(x['physical'] for x in groups))
def summarize(use):
    result={}
    for name,ids in [('single',sim.SINGLE),('repeat',sim.MULTI)]:
        missing=[];inputs=set();assigned=[]
        for i in ids:
            k=job(i,use);data=ledger.get(k)
            if not data['entered']:missing.append(i);continue
            check(data['state']not in inputs and len(data['groups'])==4,'independent')
            inputs.add(data['state'])
            for h,g in enumerate(data['groups']):
                check(sha(ledger/k/('field-'+str(h))/'trace.npz')==g['digest'],'trace')
                r={a['variant']:a for a in g['rows']}
                check(list(r)==list(sim.design(use,name=='repeat')),'same candidates')
                assigned.append((i,r,g['comparisons']))
        for speed in (None,.5,.9):
            table=[(i,r,c)for i,r,c in assigned if not speed or next(iter(r.values()))['speed']==speed]
            if not table:continue
            stats={};effects={}
            for arm in table[0][1]:
                a=[r[arm]for i,r,c in table]
                stats[arm]=dict(strict=sum(v['qualified']for v in a),completed=sum(v['completed']for v in a),
                 in_time=sum(v['qualified_in_time']for v in a),mean_utility=float(np.mean([v['utility']for v in a])),
                 actual_probe=sum(v['n_active']for v in a),vetoed=sum(v['probe_vetoes']for v in a),
                 changed_goals=sum(v['corrected_goals']for v in a),accelerated_ticks=sum(v['corrected_ticks']for v in a),
                 bad_load=sum(v['unverified_lifts']for v in a))
            def paired(terms,metric):
                d=defaultdict(list)
                for i,r,_ in table:
                    if metric in ('loaded15_m','work_J','rmse')and not all(r[k]['completed']for k in terms):continue
                    d[i].append(sum(v*r[k][metric]for k,v in terms.items()))
                return j8.interval([np.mean(z)for z in d.values()])
            for a,b,why in sim.comparisons(use,name=='repeat'):
                arr=[next(t for t in c if t['arm']==a and t['reference']==b)for _,_,c in table]
                effects[a+'-'+b]=dict(type=why,gains=sum(z['gain']for z in arr),losses=sum(z['damage']for z in arr),
                  changed=sum(z['first_command']>=0 for z in arr),earlier=sum(z['before_both']for z in arr),
                  early_gain=sum(z['qualified_rescue']for z in arr),early_harm=sum(z['qualified_damage']for z in arr),
                  paired={k:paired({a:1,b:-1},k)for k in ('utility','qualified','qualified_in_time','rmse','loaded15_m','work_J')})
            terms=dict(active0=1,active1=-1,passive0=-1,passive1=1)
            effects['A_information']={k:paired(terms,k)for k in ('utility','qualified','qualified_in_time')}
            if use:
                factorial={m+'_'+p+'_'+c:v*u*w for m,v in [('mix',1),('value',-1)]
                     for p,u in [('adaptive',1),('natural',-1)]for c,w in [('recover',1),('screen',-1)]}
                effects['conditional_interaction']={k:paired(factorial,k)for k in ('utility','qualified')}
            result[name+'_'+str(speed or 'all')]=dict(assigned=len(table),missing_before_split=missing,arms=stats,effects=effects)
    return result

def run(out,row,rev):
    tag,*args=row['args']
    if tag=='rule' or tag=='learned':v=motion(out,args[0],tag=='learned')
    elif tag=='freeze':v=package(out)
    elif tag=='independent':v=dict(formal=False,rules=summarize(False))
    elif tag=='summary':
        v=ledger.get(P+'independent')
        v['learned']=summarize(True)if ledger.get(GATE)['enabled']else None
    else:raise ValueError(tag)
    f=out/'data.json';put(f,v)
    return dict(positions=row['positions'],physical=v.get('physical',0),status='measured',digest=sha(f))
