"""One immutable J8 graph. No holdout IDs and no selection on delivery outcomes."""
from .common import *
from . import j8_plant as plant,j8_learn as alg, j4,j2,w2,s,u5,c6
from collections import Counter,defaultdict
import numpy as np
LABEL='P14J8'
PREFIX='P04-dev-PX14J8-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/j8-protocol.json'
REG=PLAN.with_name('j8.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
PLANSETS={'base':plant.BASELINE,'stress':plant.BASELINE,'probe':plant.BASELINE,
          'tree':list(plant.TRAIN)+list(plant.VALID),'online':plant.TEST,'route':plant.LONG}
GATE=PREFIX+'gate'
PILOT=PREFIX+'pilot'
PACK=PREFIX+'freeze'
CHECK=PREFIX+'validation'
REPLAY=PREFIX+'replay'
HISTORY=PREFIX+'archive'
END=PREFIX+'summary'
def job(tag,i):return PREFIX+'control-'+tag+'-'+str(i)
def fit(tag,kind,seed):return PREFIX+tag+'-'+kind+'-'+str(seed)
def fits(tag):return [fit(tag,m,k) for k in alg.SEEDS for m in alg.METHODS]
def panelcount(tag,use=True):
    return 4*len(plant.configs(tag,use))+int(tag not in ('probe','stress'))
def build():
    rows={}
    add(rows,REPLAY,'report',['replay'],0,ram=3,disk=1)
    for k in alg.SEEDS:
        for m in alg.METHODS:add(rows,fit('old',m,k),'fit',['old',m,k],0,[REPLAY],gpu=5120,ram=5,disk=1)
    add(rows,HISTORY,'report',['archive'],0,[REPLAY,*fits('old')],ram=3,disk=1)
    for i in plant.TRAIN[:4]:add(rows,job('tree',i),'control',['tree',i],73,ram=4,disk=2)
    add(rows,PILOT,'report',['pilot'],0,[job('tree',i)for i in plant.TRAIN[:4]])
    for i in plant.TRAIN[4:]:add(rows,job('tree',i),'control',['tree',i],73,[PILOT],ram=4,disk=2)
    for i in plant.BASELINE:
        add(rows,job('base',i),'control',['base',i],panelcount('base'),ram=4,disk=2)
        for stage in ('stress','probe'):
            add(rows,job(stage,i),'control',[stage,i],panelcount(stage),[job('base',i)],ram=4,disk=2)
    add(rows,GATE,'report',['gate'],0,[job('tree',i) for i in plant.TRAIN],ram=4,disk=1)
    for k in alg.SEEDS:
        for m in alg.METHODS:add(rows,fit('fit',m,k),'fit',['fit',m,k],0,[GATE],gpu=5120,ram=5,disk=1)
    add(rows,PACK,'report',['freeze'],0,[GATE],ram=4,disk=1)
    for i in plant.VALID:add(rows,job('tree',i),'control',['tree',i],73,[PACK],ram=4,disk=2)
    add(rows,CHECK,'report',['validation'],0,[PACK,*[job('tree',i)for i in plant.VALID]],ram=4,disk=1)
    for tag in ('online','route'):
        for i in PLANSETS[tag]:add(rows,job(tag,i),'control',[tag,i],panelcount(tag),[PACK],ram=4,disk=2)
    for tag in ('base','stress','probe','online','route'):
        add(rows,PREFIX+'report-'+tag,'report',['group',tag],0,[job(tag,i)for i in PLANSETS[tag]],ram=4,disk=1)
    add(rows,END,'summary',['summary'],0,[HISTORY,CHECK,*[PREFIX+'report-'+k for k in ('base','stress','probe','online','route')]])
    return rows

def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),kernel=sha(plant.LIB),M=sha(w2.m_speed.library),
                veto=j2.binding()['veto'],u5=CFG['U5'],u5_set=c6.signed(u5.GATE)['sha256'])
def verify(t):check(t==dict(t,**binding()),'J8 binding')
def await_inputs(t):
    check(t['u5']==c6.CFG['U5'] and t['u5_set']==sha(c6.UP/u5.GATE/'matrix.npz'),'signed U5')
    check(list(alg.SEEDS)==CFG['paired_seeds']and list(alg.METHODS)==CFG['arms'],'seeds and costs')
    ids=[]
    for slot,group in zip(('train','validation','delivery','clock_sensor_probe','routes'),
                          (plant.TRAIN,plant.VALID,plant.TEST,plant.BASELINE,plant.LONG)):
        check([group.start,group.stop]==CFG['ranges_exclusive_end'][slot],'assigned range')
        ids+=list(group)
    check(min(ids)>=16500 and len(set(ids))==len(ids)==288,'disjoint starts')
    j2.params()
def group(row):return row['args'][0]
def priority(row):
    tag,*rest=row['args']
    order=['replay','pilot','gate','freeze','archive','validation','group','summary','old','fit',
           'tree','probe','base','stress','route','online']
    return (order.index(tag),rest)
def admit(row,active,tasks,rows):
    tag=row['args'][0]
    if tag=='freeze' and not all(tasks[k]['stage'] in ('done','not_selected','blocked','error')for k in fits('fit')):return False
    if row['cost'][2]:return sum(bool(x['cost'][2])for x in active)<3
    n=int(os.getenv('P14_CPU_WORKERS','12'))
    if sum(not x['cost'][2]for x in active)>=n:return False
    limits=dict(tree=7,base=3,stress=2,probe=3,route=4,online=7)
    return sum(x['args'][0]==tag for x in active)<limits.get(tag,n)
def before_admission(rows,tasks):
    if tasks[GATE]['stage']=='done':
        if not s.get(GATE)['enabled']:
            for key in fits('fit'):
                if tasks[key]['stage']=='new':tasks[key].update(stage='not_selected',reason='J8 training gate closed')
        if tasks[PACK]['stage']=='new'and any(tasks[k]['stage']in ('blocked','error')for k in fits('fit')):
            tasks[PACK].update(stage='blocked',reason='incomplete paired fits')

def checked(key,name,field):
    p=W/key/name;check(sha(p)==s.get(key)[field],'signed '+name)
    with np.load(p,allow_pickle=False)as z:return dict(z)
def dataset(key):return checked(key,'set.npz','digest')

def motion(out,stage,i):
    from .m_run import fresh
    learn=False;models={}
    if stage in ('online','route'):
        p=s.get(PACK);learn=p['enabled']
        models=checked(PACK,'policy.npz','weights')
    own=stage not in ('probe','stress')
    if own:
        start=fresh(out,i,j8=True)
    else:
        k=job('base',i);prior=s.get(k);start=None
        if prior['entered']:
            v=checked(k,'integration.npz','state');start=(v['q0'],v['state'])
    n=int(own)
    if start is None:return dict(parent=i,entered=False,groups=[],physical=n)
    digest=sha(out/'integration.npz') if own else prior['state']
    if stage in ('online','route')or (stage=='tree'and i in plant.VALID):
        check(digest not in s.get(GATE)['states'],'unseen physical entry')
    groups=[]
    for h in range(4):
        d=out/('field-'+str(h));d.mkdir()
        g=plant.panel(d,i,h,start,stage,models,learn);n+=g['physical'];groups.append(g)
    check(n==panelcount(stage,learn),'routes')
    return dict(parent=i,entered=True,state=digest,groups=groups,physical=n,learned=learn)
def table(ids):
    blocks=[];states=[];parents=[];invalid=0
    for i in ids:
        k=job('tree',i);a=s.get(k)
        if not a['entered']:continue
        check(a['state']==sha(W/k/'integration.npz') and a['state']not in states,'entry')
        states.append(a['state']);parents.append(i)
        check(len(a['groups'])==4,'all worlds')
        for h,g in enumerate(a['groups']):
            f=W/k/('field-'+str(h))/'trace.npz'
            check(sha(f)==g['digest']and g['parent']==i and g['field']==h,'branch binding')
            with np.load(f)as z:
                x=z['events'][::6,0]
                y=z['y'].reshape(3,6,6,10)
                check(z['arms'].tolist()==list(plant.configs('tree')),'actions')
            u=np.array([r['utility']for r in g['rows']]).reshape(3,6)
            invalid+=sum(not r['numerical_ok']for r in g['rows'])
            check((x[:,:100]==x[0,:100]).all(),'pre-contact')
            legal=x[:,252]>.5
            check(np.all(np.ptp(u[~legal],axis=-1)==0.),'closed choice')
            m=x[:,200:248].reshape(3,6,8)
            keep=m[:,:,6]>.5;keep[:,0]=True
            keep[~legal,1:]=False
            blocks.append((x[:,:199],y,u,legal,keep,m[:,:,7]))
    check(len(blocks)>0,'all entries missing')
    t={name:np.stack(w).reshape(len(parents),4,*w[0].shape)
       for name,w in zip(['X','Y','U','L','keep','risk'],zip(*blocks))}
    t['parents']=np.asarray(parents)
    return t,states,invalid
def seal(out,ids,stage):
    t,states,n=table(ids);u=t['U']
    locks=CFG['gates'];legal=float(t['L'].mean())
    utility=j4.bounds(u);passed=j4.bounds(u>0)
    enabled=bool(len(states)==len(ids)and not n and legal>=locks['legal']and
                 (max(utility['conditional_gap'])>=locks['min_utility'] or
                  max(passed['conditional_gap'])>=locks['min_pass']))
    p=out/'set.npz';np.savez_compressed(p,**t)
    info=dict(stage=stage,enabled=enabled,states=states,parents=t['parents'].tolist(),
              legal=legal,utility=utility,passed=passed,strict=int((u>0).sum()),
              assigned=len(ids)*72,observed=int(u.size),invalid=n,digest=sha(p),formal=False)
    if stage=='pilot':
        check(n==0 and np.isfinite(t['X']).all()and np.isfinite(t['Y']).all(),'pilot physics')
    if stage=='validation':
        model=s.get(PACK)
        check(set(states).isdisjoint(s.get(GATE)['states']),'held out')
        info['enabled']=model['enabled']
        if model['enabled']:
            weights=checked(PACK,'policy.npz','weights')
            info['freeze']=model['weights'];info['fixed_after_freeze']=score_validation(t,weights)
    return info

def score_validation(t,p):
    from .z5_policy import neural
    out=[]
    for kind in ['direct','one','short','late','ips','model']:
        for i,pid in enumerate(t['parents']):
            for h,x in enumerate(t['X'][i]):
                a=int(neural(p['pre_'+kind],x[0,:100],3).argmax())
                raw=neural(p['post_'+kind],x[a],6)
                allow=t['keep'][i,h,a]
                z=t['U'][i,h,a]
                b=int(np.where(allow,raw-4*t['risk'][i,h,a],-np.inf).argmax())
                out.append(dict(method=kind,parent=int(pid),field=h,probe=a,selected=b,
                                utility=float(z[b]),regret=float(z[allow].max()-z[b]),strict=bool(z[b]>0)))
    return out

def freeze(out,archive):
    key=REPLAY if archive else GATE
    t=dataset(key)
    if not s.get(key)['enabled']:
        check(not archive,'prior')
        best=np.array(np.unravel_index(t['U'].mean((0,1)).argmax(),(3,6)))
        f=out/'policy.npz';np.savez_compressed(f,fixed=best)
        return dict(enabled=False,fixed=best.tolist(),weights=sha(f),formal=False)
    def read_model(kind,seed):
        k=fit('old' if archive else 'fit',kind,seed)
        v=s.get(k)
        check(v['parents']==t['parents'].tolist()and v['world']==sha(W/k/'world.pt')
              and v['source_set']==s.get(key)['digest']and v['seed']==seed and v['method']==kind,'paired model')
        return checked(k,'actor.npz','actor')
    return alg.assemble(out,t,read_model)

def interval(deltas):
    x=np.asarray(deltas,dtype=float)
    if not len(x):return None
    sample=np.random.default_rng(281228).choice(x,(5000,len(x))).mean(1)
    return dict(n=len(x),mean=float(np.mean(x)),limits=np.quantile(sample,[.025,.975]).tolist())

def review(tag):
    learned=tag in ('online','route') and s.get(PACK)['enabled']
    cases={};missing=[];phys=0;states={}
    for i in PLANSETS[tag]:
        k=job(tag,i);v=s.get(k);phys+=v['physical']
        if not v['entered']:missing.append(i);continue
        check(v['state']not in states.values()and len(v['groups'])==4,'parent uniqueness')
        states[i]=v['state']
        for h,g in enumerate(v['groups']):
            check(g['digest']==sha(W/k/('field-'+str(h))/'trace.npz')and
                  g['mission']==plant.mission(i,tag=='route',tag=='stress')[0],'panel')
            rows={r['variant']:r for r in g['rows']}
            check(list(rows)==list(plant.configs(tag,learned))and len({r['input_sha']for r in rows.values()})==1,'arms')
            cases[i,h]=rows,g['comparisons']
    result={}
    for speed in [None,.5,.9,1.2]:
        subset=[(i,r,c)for (i,_),(r,c)in cases.items()if not speed or next(iter(r.values()))['speed']==speed]
        if not subset:continue
        counts={};effects={};parent_count=len(set(i for i,_,_ in subset))
        check(4*parent_count==len(subset),'complete parents')
        for name in plant.configs(tag,learned):
            obs=[rows[name]for _,rows,_ in subset]
            counts[name]=dict(conditions=len(obs),parents=parent_count,strict=sum(x['qualified']for x in obs),
                completed=sum(x['completed']for x in obs),timely=sum(x['policy_time_ok']for x in obs),
                both=sum(x['qualified_in_time']for x in obs),bad_load=sum(x['unverified_lifts']for x in obs),
                late_bad=sum(x['bad_after_four']for x in obs),invalid=sum(not x['numerical_ok']for x in obs),
                decision_events=sum(x['n_decisions']for x in obs),multi_event=sum(x['n_decisions']>1 for x in obs),
                active=sum(x['n_active']for x in obs),exposed=sum(x['covered']for x in obs),
                second=sum(x['second_exposed']for x in obs),utility=float(np.mean([x['utility']for x in obs])),
                stops=dict(Counter(x['stop']or 'none'for x in obs)))
        def diff(terms,metric):
            scores=defaultdict(list)
            for i,r,_ in subset:
                if metric not in ('utility','qualified','qualified_in_time')and not all(r[a]['completed'] for a in terms):continue
                if any(r[a].get(metric)is None for a in terms):continue
                scores[i].append(sum(r[a][metric]*v for a,v in terms.items()))
            return interval([np.mean(z)for z in scores.values()])
        for a,b,why in plant.pairs(tag,learned):
            q=[next(z for z in c if z['arm']==a and z['reference']==b) for _,_,c in subset]
            effects[a+'-'+b]=dict(why=why,gain=sum(x['gain']for x in q),loss=sum(x['damage']for x in q),
                changed=sum(x['first_command']>=0 for x in q),before=sum(x['before_both']for x in q),
                rescue=sum(x['qualified_rescue'] for x in q),harm=sum(x['qualified_damage'] for x in q),
                differences={k:diff({a:1,b:-1},k)for k in ['qualified','qualified_in_time','utility','rmse','loaded15_m','work_J','vxy_rmse']})
        if tag=='probe' or (tag=='online'and learned):
            def cell(j,m):
                return f'raw{j}_{m}' if tag=='probe' else ('hide'if m else 'see')+str(j)
            for j in [1,2]:
                effects['information'+str(j)]={metric:diff({cell(j,0):1,cell(j,1):-1,cell(0,0):-1,cell(0,1):1},metric)
                                                 for metric in ['utility','qualified','qualified_in_time']}
        result[str(speed or 'all')]=dict(counts=counts,effects=effects)
    return dict(tag=tag,missing=missing,states=states,measured=phys,groups=result,formal=False)

def run(out,row,rev):
    tag,*args=row['args']
    if tag in PLANSETS:result=motion(out,tag,*args)
    elif tag=='replay':result=alg.historical(out)
    elif tag in ('pilot','gate','validation'):
        result=seal(out,dict(pilot=plant.TRAIN[:4],gate=plant.TRAIN,validation=plant.VALID)[tag],tag)
    elif tag in ('old','fit'):
        key=REPLAY if tag=='old'else GATE
        check(s.get(key)['enabled'],'training gate')
        result=alg.fit(out,dataset(key),*args,steps=CFG['world_updates'],updates=CFG['policy_updates'])
        result['source_set']=s.get(key)['digest']
    elif tag in ('archive','freeze'):result=freeze(out,tag=='archive')
    elif tag=='group':result=review(*args)
    elif tag=='summary':
        groups={k:s.get(PREFIX+'report-'+k)for k in ('base','probe','stress','online','route')}
        check(groups['base']['states']==groups['probe']['states']==groups['stress']['states'],'reuse')
        states=s.get(GATE)['states']+s.get(CHECK)['states']
        for k in ('base','online','route'):states.extend(groups[k]['states'].values())
        check(len(states)==len(set(states)),'split')
        result=dict(formal=False,independent_entries=len(states),enabled=s.get(PACK)['enabled'],
                    groups={k:q['groups'].get('all') for k,q in groups.items()},
                    missing={k:q['missing']for k,q in groups.items()})
    else:raise ValueError(tag)
    f=out/'data.json';put(f,result)
    return dict(status='measured',physical=result.get('physical',0),positions=row['positions'],digest=sha(f))
