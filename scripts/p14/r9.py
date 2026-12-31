"""Immutable R9 graph: conditional expansion, training, independent validation and delivery."""
from .common import *
from . import r9_motion as sim,r9_learn as learn,q8,j8,j2,w2,continuation as ct
from collections import Counter,defaultdict
import numpy as np
PLAN=sim.PLAN
CFG=sim.CFG
SCOPE=CFG['scope']
LABEL='P14R9'
PREFIX='P04-dev-PX14R9-'
REG=PLAN.with_name('r9.json')
D=W/LABEL
SOURCE=PREFIX+'input'
PILOT=PREFIX+'pilot'
GATE=PREFIX+'gate'
FREEZE=PREFIX+'freeze'
CHECK=PREFIX+'validation'
END=PREFIX+'summary'
PENDING_GIB=24
FREE_GIB=115
TRIAL=sim.TRAIN[:CFG['pilot']]
EXPAND=sim.TRAIN[CFG['pilot']:]
def key(i,c=None):return PREFIX+'control-'+sim.role(i)+'-'+str(i)+('' if c is None else '-cell'+str(c))
def entry(i):return PREFIX+'entry-'+str(i)
def fit(method,seed):return PREFIX+'fit-'+method+'-'+str(seed)
def fits():return [fit(m,s) for s in CFG['seeds'] for m in CFG['methods']]
def report(tag):return PREFIX+'report-'+tag
def load(write=False):return registry(sys.modules[__name__],write)
def get(k):return ct.verified(os.environ['P04_SHA'],LABEL,k)
def build():
    rows={};grouped=defaultdict(list)
    add(rows,SOURCE,'report',['input'],0,ram=2,disk=1)
    for i in TRIAL:add(rows,key(i),'control',['tree',i],73,[SOURCE],ram=3,disk=2)
    add(rows,PILOT,'report',['pilot'],0,[key(i)for i in TRIAL],ram=3,disk=1)
    for i in EXPAND:add(rows,key(i),'control',['tree',i],73,[PILOT],ram=3,disk=2)
    # Optional predecessors are handled by before_admission + admit; never
    # require a skipped task to have produced an accepted result.
    add(rows,GATE,'report',['gate'],0,[PILOT],ram=3,disk=1)
    for seed in CFG['seeds']:
        for m in CFG['methods']:
            add(rows,fit(m,seed),'fit',['fit',m,seed],0,[GATE],gpu=4096,ram=4,disk=1)
    add(rows,FREEZE,'report',['freeze'],0,[GATE],ram=3,disk=1)
    for i in sim.VAL:add(rows,key(i),'control',['validation',i],73,[SOURCE],ram=3,disk=2)
    add(rows,CHECK,'report',['validate'],0,[FREEZE,*[key(i)for i in sim.VAL]],ram=3,disk=1)
    for tag in sim.STUDIES:
        for i in sim.BLOCKS[tag]:
            shared=tag in sim.SHARED
            if shared:add(rows,entry(i),'control',['entry',i],1,[SOURCE],ram=3,disk=1)
            for c in sim.cells(tag):
                dep=[entry(i)] if shared else [SOURCE]
                if tag in sim.MAIN:dep.append(CHECK)
                count=len(sim.worlds(tag))*len(sim.design(tag))+int(not shared)
                grouped[tag].append(add(rows,key(i,c),'control',[tag,i,c],count,dep,ram=3,disk=2))
        add(rows,report(tag),'report',['report',tag],0,grouped[tag],ram=4,disk=1)
    add(rows,END,'summary',['summary'],0,[CHECK,*[report(tag)for tag in sim.STUDIES]],ram=4,disk=1)
    return rows

def binding():
    return dict(protocol=sha(PLAN),kernel=sha(sim.LIB),M=sha(w2.m_speed.library),veto=j2.binding()['veto'],
        model_xml=sha(w2.m_speed.xml),Q8=sim.ORIGIN,policy=CFG['policy'],formal=False)
def verify(t):check(all(t[k]==v for k,v in binding().items()),'R9 seal')
def await_inputs(t):
    q=read(sim.UP/'P14Q8'/'complete.json')
    check(q['phase']=='complete' and q['published']==778 and q['source']==sim.ORIGIN and
          q['registry']==CFG['registry'] and q['results']==sha(sim.UP/'P14Q8'/'status.json'),'Q8 verified')
    check([i for r in sim.BLOCKS.values()for i in r]==list(range(18560,19120)),'R9 reserved range')
    check(not set(sim.TRAIN)&set(sim.VAL)and len(fits())==30,'split')
    check(sim.q.CFG['probe_prices']==CFG['probe_prices'],'probe prices')
    for tag in sim.STUDIES:
        for enabled in (True,False):
            names=sim.design(tag,enabled)
            check(all(a!=b and a in names and b in names for a,b,_ in sim.pairs(tag,enabled)),'contrast')
    j2.params()
def group(row):
    k,*a=row['args']
    return (k,a[0])if k in ('report','fit')else k
def priority(row):
    k,*v=row['args']
    if k in ('input','gate','fit','freeze','report','validate','pilot','summary'):return (0,k,v[::-1])
    i=v[0];tag=sim.role(i);n=i-sim.BLOCKS[tag].start
    if k=='entry':
        # Feed the shared direction and clock diagnostics immediately.
        return (1,n//2,['mirror','clock','rescue'].index(tag),0,n)
    if k=='tree'and i in TRIAL:return (1,n//3,3,0,n)
    order=['mirror','clock','rescue','probe','tree','validation','joint','retain']
    weights=[2,2,2,1,3,1,2,2]
    j=order.index(tag)
    return (1 if tag not in sim.MAIN else 2,n//weights[j],j,1,v[-1] or 0,n)
def frontier(tasks,keys,decision,output):
    if tasks[decision]['stage']!='done'or tasks[output]['stage']!='new':return
    if not get(decision)['enabled']:
        for k in keys:
            if tasks[k]['stage']=='new':tasks[k].update(stage='not_selected',reason=decision+' gate closed')
    if any(tasks[k]['stage']in ('error','blocked')for k in keys):
        tasks[output].update(stage='blocked',reason='failed prerequisites for '+output)
def before_admission(rows,tasks):
    frontier(tasks,[key(i)for i in EXPAND],PILOT,GATE)
    frontier(tasks,fits(),GATE,FREEZE)
def admit(row,active,tasks,rows):
    tag=row['args'][0]
    if tag in ('gate','freeze'):
        deps=fits()if tag=='freeze'else [key(i)for i in EXPAND]
        if not all(tasks[k]['stage']in ('done','not_selected')for k in deps):return False
    if row['cost'][2]:return sum(bool(r['cost'][2])for r in active)<CFG['lease_gpu_jobs']
    return sum(not r['cost'][2]for r in active)<min(CFG['lease_cpu_max'],int(os.getenv('P14_CPU_WORKERS','15')))

def artifact(k,name,field):
    f=W/k/name
    check(sha(f)==get(k)[field],'artifact '+k)
    with np.load(f)as z:return dict(z)
def bootstrap():
    await_inputs({})
    p=sim.oldpack()
    check(p['pre_q_world'].shape[0]==6 and p['post_later'].shape[0]==6,'frozen donors')
    states=set()
    for rev,label in [(sim.ORIGIN,'P14Q8'),(sim.q.ORIGIN,'P14P8'),(sim.q.old.ORIGIN,'P14O8')]:
        w=ct.root(rev)
        for k in read(w/label/'status.json')['tasks']:
            f=w/k/'integration.npz'
            if f.is_file():states.add(sha(f))
    check(len(states)>=1632,'prior exclusion bank')
    return dict(formal=False,source=sim.ORIGIN,policy=CFG['policy'],states=sorted(states),loaded=sorted(p))
def fresh(out,i):
    from .m_run import fresh as acquire
    start=acquire(out,i,r9=True)
    if start is None:return None,None
    state=sha(out/'integration.npz')
    check(state not in get(SOURCE)['states'],'duplicate physical entry')
    return start,state
def acquire_shared(out,i):
    start,state=fresh(out,i)
    return dict(parent=i,entered=start is not None,state=state,physical=1,formal=False)
def models(trained):
    m=sim.oldpack()
    if trained:
        pack=artifact(FREEZE,'r9-policy.npz','weights')
        for s in ('pre_','post_'):
            for name in ('world','direct','base','uncorr'):
                m[s+'r_'+name]=pack[s+'q_'+name]
        m['value_rnet']=pack['value_rnet']
        # A constant, non-trainable second head. Share pre logits, eligibility
        # prediction, activation cost, queue and original protections.
        m['pre_r_hold']=m['pre_r_world']
        u=np.zeros_like(m['post_r_world']);u[:,199:398]=1.;u[:,-6]=1.
        m['post_r_hold']=u
    return m
def simulate(out,tag,i,cell=None):
    shared=tag in sim.SHARED
    if shared:
        a=get(entry(i));state=a['state'];start=None
        if a['entered']:
            v=artifact(entry(i),'integration.npz','state');start=v['q0'],v['state']
    else:start,state=fresh(out,i)
    count=int(not shared)
    if start is None:return dict(parent=i,entered=False,physical=count,cell=cell,groups=[],formal=False)
    trained=tag in sim.MAIN and get(CHECK)['learned']
    tree=tag in ('tree','validation');p={} if tree else models(trained)
    groups=[]
    for h in range(len(sim.worlds(tag))):
        dest=out/('field-'+str(h));dest.mkdir()
        g=sim.branches(dest,i,h,start)if tree else sim.panel(dest,i,cell,h,start,p,trained)
        check(g['digest']==sha(dest/'trace.npz'),'trace')
        for a in g['rows']:
            check(sha(dest/(a['saved_as']+'.npz'))==a['trajectory_sha256'],'motion')
            for name in ('o8','p8','q8','r9'):
                check(sha(dest/(a['variant']+'-'+name+'.npz'))==a[name+'_trace'],'telemetry')
        put(dest/'sealed-field.json',g)
        groups.append(g);count+=g['physical']
    if tag=='probe':
        with np.load(out/'field-0/trace.npz')as x,np.load(out/'field-1/trace.npz')as y:
            check(np.array_equal(x['events'][:,0,:100],y['events'][:,0,:100]),'hidden pair history')
            if groups[0]['mission']['delay']:
                # If a time budget was actually missed, retain it as a censored comparison.
                for j,(f,g)in enumerate(zip(groups[0]['rows'],groups[1]['rows'])):
                    if not(f['probe_miss']or g['probe_miss']):
                        check(np.array_equal(x['events'][j,0,:199],y['events'][j,0,:199]),'late reveal leak')
    return dict(parent=i,entered=True,cell=cell,state=state,groups=groups,physical=count,learned=trained,formal=False)
def read_tree(i):return get(key(i)),W/key(i)
def gate(out):
    pilot=get(PILOT)
    if not pilot['enabled']:
        return dict(pilot,failed_gate=['pilot']+pilot['failed_gate'],pilot_only=True)
    return learn.dataset(out,sim.TRAIN,read_tree,'train')[1]
def trainer(out,k,s):
    check(get(GATE)['enabled'],'training eligibility')
    return learn.train(out,artifact(GATE,'set.npz','digest'),k,s)
def weights(k,s):
    name=fit(k,s);z=get(name)
    check(z['view']==k and z['seed']==s and z['parents']==list(sim.TRAIN) and z['world']==sha(W/name/'world.pt'),'fit lineage')
    return artifact(name,'actor.npz','actor')
def assemble(out):
    if not get(GATE)['enabled']:return dict(enabled=False,reason='opportunity gate closed',formal=False)
    return learn.assemble(out,artifact(GATE,'set.npz','digest'),weights)
def validate(out):
    t,v=learn.dataset(out,sim.VAL,read_tree,'validation')
    check(set(v['states']).isdisjoint(get(GATE)['states']),'validation separation')
    use=get(FREEZE)['enabled'];p=artifact(FREEZE,'r9-policy.npz','weights') if use else {}
    check(not v['invalid'],'validation numerical fault')
    scores,diag=learn.validate(t,p,use)
    return dict(v,learned=use,after_freeze=True,scores=scores,diagnostics=diag)

def condition_effect(items,fn):
    out=defaultdict(list)
    for i,h,c,d,v in items:out[i].append(fn(v))
    return j8.interval([float(np.mean(out[i]))for i in sorted(out)])

def summary(tag):
    rows=[];states={};missing=[];prefix={};seen={};identity={}
    for i in sim.BLOCKS[tag]:
        for c in sim.cells(tag):
            k=key(i,c);a=get(k)
            if not a['entered']:
                if i not in missing:missing.append(i)
                continue
            owner=entry(i)if tag in sim.SHARED else k
            check(states.setdefault(i,a['state'])==sha(W/owner/'integration.npz')==a['state'],'shared original')
            check(len(a['groups'])==len(sim.worlds(tag)),'assignment completeness')
            for slot,g in enumerate(a['groups']):
                f=W/k/('field-'+str(slot))/'trace.npz'
                check(sha(f)==g['digest']and g['slot']==slot,'group provenance')
                h=g['field'];m=dict(g['mission'],dynamics=g['dynamics'],region=g['layout'])
                check(identity.setdefault((i,h,m['bare']),g['material'])==g['material'],'matched physical material')
                v={}
                for u in g['rows']:
                    check(prefix.setdefault((i,m['phase']),u['input_sha'])==u['input_sha'],'entry mismatch')
                    z=dict(u,joint=u['stop']=='joint_range',load_bad=u['unverified_lifts']>0)
                    v[z['variant']]={k:z[k]for k in q8.METRICS+q8.BOTH+
                        ['ctrl_hash','stop','speed','r9_adjusted','r9_ticks','r9_drops','over2ms','rmse','return_limit','return_missing','return_brief','rl_zero','rr_zero']}
                rows.append((i,h,m['cell'],m,v))
    check(len(states)==len(set(states.values())),'source reuse')
    out=dict(tag=tag,states=list(states.values()),missing=missing,formal=False,tables={})
    if not rows:return out
    names=list(rows[0][-1]);enabled='R9_BA_guard'in names
    check(all(list(v)==names for *_,v in rows),'mixed versions')
    def scores(cases):
        res={}
        for n in names:
            u=[v[n]for *_,v in cases]
            res[n]=dict(q8.summarize(u),intervened=sum(z['r9_adjusted']for z in u),
                        r9_ticks=sum(z['r9_ticks']for z in u),restricted=sum(z['r9_drops']for z in u),
                        clean_all_pass=sum(z['all_pass']and not z['over2ms']for z in u),
                        **{k:sum(int(z[k])for z in u)for k in ['return_limit','return_missing','return_brief','rl_zero','rr_zero']})
        return res
    def treatment(cases):
        terms={}
        if enabled:
            for ix,label in enumerate(['B','A','C']):
                terms[label]={'R9_'+m+p+'_'+s:((1 if (m,p,s)[ix]in ('B','A','guard')else -1)/4)
                     for m in 'BD'for p in 'AN'for s in ('open','guard')}
            terms['ABC']={'R9_'+m+p+'_'+s:((1 if m=='B'else -1)*(1 if p=='A'else -1)*(1 if s=='guard'else -1))
                     for m in 'BD'for p in 'AN'for s in ('open','guard')}
        if tag=='probe':
            for j in (1,2):
                terms['info'+str(j)]={f'packet_{j}_0':1,f'packet_{j}_1':-1,'packet_0_0':-1,'packet_0_1':1}
        return {k:{met:q8.contrasted(cases,t,met)for met in ('qualified','all_pass','joint','low_slip')}for k,t in terms.items()}
    def table(cases,full):
        pairs=sim.pairs(tag,enabled)
        if tag=='clock':
            pairs=[(k,'blend_force','clock')for k in names if k!='blend_force']
        if enabled:
            pairs=[('R9_BA_guard',k,'combined')for k in names if k!='R9_BA_guard']
        if tag=='rescue':
            pairs+=[(k+'_prepare',k+'_return','time')for k in CFG['actions'][1:]]
        effects={}
        for x,y,_ in pairs:
            if full:effects[x+'-'+y]=q8.compare(cases,x,y)
            else:
                values=[int(v[x]['qualified'])-int(v[y]['qualified'])for *_,v in cases]
                effects[x+'-'+y]=dict(gains=values.count(1),damage=values.count(-1),
                    effect=condition_effect(cases,lambda v:int(v[x]['qualified'])-int(v[y]['qualified'])))
        return dict(conditions=len(cases),scores=scores(cases),paired=effects,contrasts=treatment(cases))
    fields={'all':rows}
    if tag=='mirror':
        # Only the untouched model contributes to the main motion evidence.
        fields={dyn:[v for v in rows if v[3]['dynamics']==dyn]for dyn in sim.DYN}
    if tag=='retain':
        fields={str(s):[v for v in rows if v[3]['speed']==s]for s in (.5,.9,1.2)}
    if tag=='probe':
        fields={str(f):[v for v in rows if v[3]['family']==f]for f in range(4)}
    for name,cases in fields.items():
        if not cases:continue
        tab=table(cases,True)
        for sign in (-1,1):
            part=[v for v in cases if v[3]['bend']==sign]
            if part:tab['sign'+str(sign)]=table(part,False)
        if tag=='mirror':
            tab['region']={l+str(s):scores([v for v in cases if v[3]['region']==l and v[3]['bend']==s])
                for l in ['bare','tile_0.36','lane_1.1']for s in (-1,1)}
        if tag=='retain':
            tab['missions']={k:scores([v for v in cases if v[3]['mission']==k])for k in sorted(set(v[3]['mission']for v in cases))}
        out['tables'][name]=tab
    return out
def finalize():
    seen=set(get(SOURCE)['states']);n0=len(seen);groups={}
    t=get(GATE);v=get(CHECK)
    for data in [t,v,*[get(report(tag))for tag in sim.STUDIES]]:
        check(not seen.intersection(data['states']),'no cross-fold reuse')
        seen.update(data['states'])
        if 'tag'in data:groups[data['tag']]=data
    return dict(new_entries=len(seen)-n0,groups=groups,pilot=get(PILOT)['opportunity'],
                training=t,validation=v,formal=False)
def run(out,row,rev):
    tag,*args=row['args']
    if tag=='input':v=bootstrap()
    elif tag=='entry':v=acquire_shared(out,*args)
    elif tag in sim.BLOCKS:v=simulate(out,tag,*args)
    elif tag=='pilot':v=learn.dataset(out,TRIAL,read_tree,'pilot')[1]
    elif tag=='gate':v=gate(out)
    elif tag=='fit':v=trainer(out,*args)
    elif tag=='freeze':v=assemble(out)
    elif tag=='validate':v=validate(out)
    elif tag=='report':v=summary(args[0])
    elif tag=='summary':v=finalize()
    else:raise ValueError(tag)
    f=out/'data.json';put(f,v)
    return dict(positions=row['positions'],physical=v.get('physical',0),status='measured',digest=sha(f))
