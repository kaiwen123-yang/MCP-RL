"""Frozen development DAG for T9. Training and event adaptation have separate admission rules."""
from .common import *
from . import t9_motion as sim,t9_learn as learn,t9_events as evt, t9_predict as forecast, r9, q8, j8, j2, w2, continuation as ct
from collections import Counter,defaultdict
import numpy as np
PLAN=sim.PLAN
CFG=sim.CFG
SCOPE=CFG['scope']
LABEL='P14T9'
PREFIX='P04-dev-PX14T9-'
REG=PLAN.with_name('t9.json')
D=W/LABEL
SOURCE=PREFIX+'input'
SENSORS=PREFIX+'sensors'
PREDICTIONS=PREFIX+'prediction'
PILOT=PREFIX+'pilot'
GATE=PREFIX+'gate'
FREEZE=PREFIX+'freeze'
CHECK=PREFIX+'validation'
TRANS=PREFIX+'credit'
EVENT=PREFIX+'policy'
END=PREFIX+'summary'
PENDING_GIB=24
FREE_GIB=115
TRIAL=sim.TRAIN[:CFG['pilot']]
EXPAND=sim.TRAIN[CFG['pilot']:]
def key(i,tag=None):return PREFIX+'control-'+(tag or sim.role(i))+'-'+str(i)
def fit(method,seed):return PREFIX+'fit-'+method+'-'+str(seed)
def fits():return [fit(m,s) for s in CFG['seeds'] for m in CFG['methods']]
def updates():return [fit('event',s)for s in CFG['seeds']]
def report(tag):return PREFIX+'report-'+tag
def load(write=False):return registry(sys.modules[__name__],write)
def get(k):return ct.verified(os.environ['P04_SHA'],LABEL,k)
def build():
    rows={}
    add(rows,SOURCE,'report',['input'],0,ram=2,disk=1)
    add(rows,SENSORS,'report',['sensors'],0,[SOURCE],ram=5,disk=2)
    early=[]
    for seed in forecast.SEEDS:
        for arch in forecast.MODES:
            early.append(add(rows,fit(arch,seed),'fit',['forecast',arch,seed],0,[SENSORS],gpu=4096,ram=5,disk=1))
    add(rows,PREDICTIONS,'report',['prediction'],0,early,ram=3,disk=1)
    for i in TRIAL:add(rows,key(i),'control',['tree',i],73,[SOURCE],ram=3,disk=2)
    add(rows,PILOT,'report',['pilot'],0,[key(i)for i in TRIAL],ram=3,disk=1)
    for i in EXPAND:add(rows,key(i),'control',['tree',i],73,[PILOT],ram=3,disk=2)
    add(rows,GATE,'report',['gate'],0,[PILOT],ram=3,disk=1)
    for seed in CFG['seeds']:
        for m in CFG['methods']:add(rows,fit(m,seed),'fit',['fit',m,seed],0,[GATE],gpu=4096,ram=5,disk=1)
    add(rows,FREEZE,'report',['freeze'],0,[GATE],ram=3,disk=1)
    for i in sim.VAL:add(rows,key(i),'control',['validation',i],73,[SOURCE],ram=3,disk=2)
    add(rows,CHECK,'report',['validate'],0,[FREEZE,*[key(i)for i in sim.VAL]],ram=3,disk=1)
    for tag in sim.STUDIES:
        assigned=[]
        for i in sim.members(tag):
            dep=dict(info=[CHECK,key(i)],flow=[CHECK],joint=[EVENT],retain=[EVENT]).get(tag,[SOURCE])
            count=sim.shape(tag)+int(tag!='info')
            assigned.append(add(rows,key(i,tag),'control',[tag,i],count,dep,ram=4,disk=2))
        add(rows,report(tag),'report',['report',tag],0,assigned,ram=5,disk=1)
        if tag=='flow':
            add(rows,TRANS,'report',['credit'],0,assigned,ram=4,disk=1)
            for s in CFG['seeds']:
                add(rows,fit('event',s),'fit',['update',s],0,[TRANS],gpu=4096,ram=4,disk=1)
            add(rows,EVENT,'report',['policy'],0,[TRANS],ram=2,disk=1)
    add(rows,END,'summary',['summary'],0,[CHECK,EVENT,*[report(tag)for tag in sim.STUDIES]],ram=5,disk=1)
    return rows

def binding():
    return dict(protocol=sha(PLAN),kernel=sha(sim.LIB),M=sha(w2.m_speed.library),veto=j2.binding()['veto'],
        model_xml=sha(w2.m_speed.xml),R9=sim.ORIGIN,policy=CFG['policy'],formal=False)
def verify(t):check(all(t[k]==v for k,v in binding().items()),'T9 seal')
def await_inputs(t):
    parent=sim.UP/'P14R9';doc=read(parent/'complete.json')
    check(doc['phase']=='complete' and doc['published']==890 and doc['source']==sim.ORIGIN and
          doc['registry']==CFG['registry'] and doc['results']==sha(parent/'status.json'),'R9 verified')
    check([i for r in sim.BLOCKS.values()for i in r]==list(range(19120,19904)),'new range')
    check(not set(sim.TRAIN)&set(sim.VAL)and len(fits())==30,'split')
    check(sim.q.CFG['probe_prices']==CFG['probe_prices'],'pulse cost')
    check(sim.plant.policy.CFG['feedback_penalty']/sim.plant.policy.CFG['temperature']==4.,'rank temperature')
    for tag in sim.STUDIES:
        for enabled in (True,False):
            names=sim.design(tag,enabled)
            check(all(a!=b and a in names and b in names for a,b,_ in sim.pairs(tag,enabled)),'contrast')
    j2.params()
def group(row):
    k,*a=row['args']
    return (k,a[0])if k in ('report','fit','forecast')else k
def priority(row):
    k,*args=row['args']
    if k in ('input','sensors','forecast','prediction','gate','credit','policy','fit','update','freeze','report','validate','pilot','summary'):
        return (0,k,tuple(args[::-1]))
    i=args[0];n=i-sim.members(k).start
    # Start opportunity gathering with the first four mechanical studies.
    groups=['mirror','clock','traction','probe','tree','validation','info','flow','joint','retain']
    weights=[2,2,2,2,4,1,2,3,2,3]
    j=groups.index(k)
    return (1,n//weights[j],j,n)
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
    frontier(tasks,updates(),TRANS,EVENT)
def admit(row,active,tasks,rows):
    tag=row['args'][0]
    if tag in ('gate','freeze','policy'):
        deps=dict(gate=[key(i)for i in EXPAND],freeze=fits(),policy=updates())[tag]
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
    check(p['pre_r_world'].shape[0]==6,'donor ensemble')
    prior=r9.bootstrap()
    states=set(prior['states'])
    for k in read(sim.UP/'P14R9'/'status.json')['tasks']:
        f=sim.UP/k/'integration.npz'
        if f.is_file():states.add(sha(f))
    check(len(states)>=2192,'prior exclusion bank')
    return dict(formal=False,source=sim.ORIGIN,policy=CFG['policy'],states=sorted(states),loaded=sorted(p))
def fresh(out,i):
    from .m_run import fresh as acquire
    start=acquire(out,i,t9=True)
    if start is None:return None,None
    state=sha(out/'integration.npz')
    check(state not in get(SOURCE)['states'],'duplicate physical entry')
    return start,state
def models(trained,refined=False):
    m=sim.oldpack()
    if trained:
        pack=artifact(FREEZE,'t9-policy.npz','weights')
        for s in ('pre_','post_'):
            for name in ('world','direct','base','uncorr','ips'):
                m[s+'t_'+name]=pack[s+'q_'+name]
        m['value_tnet']=pack['value_tnet']
        m['pre_t_hold']=m['pre_t_world']
        m['post_t_hold']=sim.hold_weights(m['post_t_world'])
        if refined:
            m['pre_t_event']=m['pre_t_world']
            m['post_t_event']=artifact(EVENT,'event-policy.npz','weights')['post']
    return m

def simulate(out,tag,i):
    if tag=='info':
        parent=get(key(i))
        if not parent['entered']:return dict(parent=i,entered=False,physical=0,formal=False)
        a=artifact(key(i),'integration.npz','state')
        start,state=(a['q0'],a['state']),parent['state']
    else:start,state=fresh(out,i)
    count=int(tag!='info')
    if start is None:return dict(parent=i,entered=False,physical=count,formal=False)
    trained=tag in ('info','flow',*sim.MAIN) and get(CHECK)['learned']
    refined=tag in sim.MAIN and get(EVENT)['enabled']
    tree=tag in ('tree','validation')
    pack={}if tree or tag=='probe'else models(trained,refined)
    groups=[];trans=[]
    for slot in range(4 if tree else len(sim.worlds(tag))):
        dest=out/('field-'+str(slot));dest.mkdir()
        g=sim.branches(dest,i,slot,start)if tree else sim.panel(dest,i,slot,start,pack,trained,tag,refined)
        check(g['digest']==sha(dest/'trace.npz'),'trace')
        for a in g['rows']:
            check(sha(dest/(a['saved_as']+'.npz'))==a['trajectory_sha256'],'motion')
            for name in ('o8','p8','q8','r9','t9'):
                check(sha(dest/(a['variant']+'-'+name+'.npz'))==a[name+'_trace'],'telemetry')
        if tag=='flow':trans.extend(evt.segments(dest,g))
        put(dest/'sealed-field.json',g)
        groups.append(g);count+=g['physical']
    null=[]
    if tag in ('probe','info'):
        for h in range(0,len(groups),2):
            with np.load(out/f'field-{h}/trace.npz') as x,np.load(out/f'field-{h+1}/trace.npz')as y:
                first=x['events'][:,0];second=y['events'][:,0]
                check(np.array_equal(first[:,:100],second[:,:100]),'hidden prefix')
                for j,(u,v)in enumerate(zip(groups[h]['rows'],groups[h+1]['rows'])):
                    check(u['before_probe']==v['before_probe'],'common hidden history')
                    if groups[h]['mission']['delay'] and not(u['probe_miss']or v['probe_miss']):
                        check(np.array_equal(first[j,:199],second[j,:199]),'late packet')
                        if not(u['post_miss'] or v['post_miss']):check(u['first_action']==v['first_action'],'late choice')
                null.append(dict(cell=h//2,equal_pre=True,distinct_packets=int(np.any(first[:,100:196]!=second[:,100:196],1).sum())))
    return dict(parent=i,entered=True,state=state,groups=groups,physical=count,learned=trained,refined=refined,
                transitions=evt.save(out,trans),event_count=len(trans),hidden=null,formal=False)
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
    use=get(FREEZE)['enabled'];p=artifact(FREEZE,'t9-policy.npz','weights') if use else {}
    check(not v['invalid'],'validation numerical fault')
    scores,diag=learn.validate(t,p,use)
    return dict(v,learned=use,after_freeze=True,scores=scores,diagnostics=diag)
def credit(out):
    if not get(CHECK)['learned']:return dict(enabled=False,reason='no new training')
    rows=[];states=set(get(GATE)['states'])|set(get(CHECK)['states'])
    for i in sim.members('flow'):
        k=key(i);a=get(k)
        if not a['entered']:continue
        check(a['state']not in states,'adaptation state repeated')
        states.add(a['state'])
        if a['transitions']:rows.append(artifact(k,'transitions.npz','transitions'))
    if not rows:return dict(enabled=False,reason='no transitions')
    merged={k:np.concatenate([z[k]for z in rows])for k in rows[0]}
    check(np.isfinite(evt.returns(merged)).all(),'credit intervals')
    active=merged['mask'].sum(1)>1;parents=np.unique(merged['parent'][active])
    enabled=int(active.sum())>=CFG['flow_min'] and len(parents)>=CFG['flow_min_parents']
    f=out/'credit.npz';np.savez_compressed(f,**merged)
    return dict(enabled=enabled,digest=sha(f),transitions=len(active),multiple=int(active.sum()),
                parents=parents.tolist(),formal=False)
def update(out,seed):
    data=artifact(TRANS,'credit.npz','digest')
    old=artifact(FREEZE,'t9-policy.npz','weights')['post_q_world']
    check(set(data['parent'])<=set(sim.members('flow')),'flow-only policy update')
    return evt.improve(out,data,old[CFG['seeds'].index(seed)],seed)
def policy(out):
    if not get(TRANS)['enabled']:return dict(enabled=False,reason='event coverage')
    heads=[artifact(k,'event.npz','actor')['post']for k in updates()]
    f=out/'event-policy.npz';np.savez_compressed(f,post=np.stack(heads))
    return dict(enabled=True,weights=sha(f),seeds=CFG['seeds'],formal=False)

def summary(tag):
    rows=[];missing=[];states=set()
    keys=q8.METRICS+q8.BOTH+['ctrl_hash','stop','dispatch_pass','ctrl_over','zone2_tick','zone2_events',
        'zone2_active','zone2_choice','zone2_slip','t9_steps','t9_damped','r9_adjusted','return_limit',
        'rl_zero','rr_zero','forecast_rmse','stale_rmse','slip_command']
    for i in sim.members(tag):
        k=key(i,tag);data=get(k)
        if not data['entered']:missing.append(i);continue
        owner=key(i)if tag=='info'else k
        check(data['state']==sha(W/owner/'integration.npz')and data['state']not in states,'source')
        states.add(data['state'])
        check(len(data['groups'])==len(sim.worlds(tag)),'balance')
        for slot,g in enumerate(data['groups']):
            check(g['slot']==slot and sha(W/k/f'field-{slot}'/'trace.npz')==g['digest'],'group')
            check(len(set(a['input_sha']for a in g['rows']))==1,'same input')
            arms={}
            for v in g['rows']:
                z=dict(v,joint=v['stop']=='joint_range',load_bad=v['unverified_lifts']>0)
                arms[v['variant']]={key:z[key] for key in keys}
            m=dict(g['mission'],surface=g['material']['name'],dyn=g['dynamics'])
            rows.append((i,g['field'],m['cell'],m,arms))
    result=dict(tag=tag,states=sorted(states),missing=missing,formal=False,tables={})
    if not rows:return result
    names=list(rows[0][-1]);check(all(list(v)==names for *_,v in rows),'panel drift')
    def scores(cases):
        out={}
        for name in names:
            xs=[a[name] for *_,a in cases]
            v=q8.summarize(xs)
            for key in ['dispatch_pass','ctrl_over','zone2_events','zone2_active','zone2_choice','t9_steps',
                        't9_damped','r9_adjusted','return_limit','rl_zero','rr_zero']:
                v[key]=sum(int(x[key])for x in xs)
            v['zone2']=sum(x['zone2_tick']>=0 for x in xs)
            for k in ['forecast_rmse','stale_rmse','velocity_rmse','load_mae','slip_per_m','slip_command','zone2_slip']:
                z=[x[k]for x in xs if x[k] is not None and (x['completed']or k.endswith('rmse') or k=='load_mae')]
                v['mean_'+k]=float(np.mean(z))if z else None
            out[name]=v
        return out
    sections=defaultdict(list)
    for row in rows:
        m=row[3];sections['all'].append(row)
        for term in ['speed','surface','bend','mission','layout','phase']:
            sections[term+'='+str(m[term])].append(row)
        if tag=='mirror':sections[m['dyn']+':'+str(m['bend'])+':'+str(m['bare'])].append(row)
        if tag=='traction':sections[m['surface']+':'+str(m['strip_mu'])].append(row)
        if tag in ('probe','info'):sections['family'+str(m['family'])+'-'+str(m['cell'])].append(row)
        if tag in sim.MAIN:sections['speed'+str(m['speed'])+'-'+m['surface']].append(row)
    for part,cases in sections.items():
        rec=dict(n=len(cases),scores=scores(cases));result['tables'][part]=rec
        if part=='all' and tag not in ('retain','probe','info')or part.startswith('speed=') and tag=='retain':
            lead=next((n for n in ('T9_event','T9_BA_guard','both','blend_forecast','frozen','T9_react') if n in names),names[0])
            rec['paired']={lead+'-'+n:q8.compare(cases,lead,n)for n in names if n!=lead}
            if 'T9_BA_guard'in names:
                terms={}
                for ix,name in enumerate(('B','A','C')):
                    terms[name]={'T9_'+b+a+'_'+c:(1 if (b,a,c)[ix]in('B','A','guard')else -1)/4
                        for b in 'BD' for a in 'AN' for c in ('guard','open')}
                terms['ABC']={'T9_'+b+a+'_'+c:(1 if b=='B'else -1)*(1 if a=='A'else -1)*(1 if c=='guard'else -1)
                        for b in 'BD' for a in 'AN' for c in ('guard','open')}
                rec['conditional']={'T9_BA_guard-'+n:q8.compare(cases,'T9_BA_guard',n)
                                    for n in names if n!='T9_BA_guard'}
                rec['factorial']={k:{q:q8.contrasted(cases,t,q)for q in ('qualified','all_pass','low_slip')}
                                  for k,t in terms.items()}
        if tag=='info'and part.startswith('family')and 'packet_0_0'in names:
            rec['interaction']={str(j):{m:q8.contrasted(cases,{f'packet_{j}_0':1,f'packet_{j}_1':-1,
                'packet_0_0':-1,'packet_0_1':1},m)for m in ('qualified','all_pass')}for j in (1,2)}
    return result

def finalize():
    seen=set(get(SOURCE)['states']);n0=len(seen);groups={}
    t=get(GATE);v=get(CHECK)
    for data in [t,v,*[get(report(tag))for tag in sim.STUDIES]]:
        if data.get('tag')=='info':
            check(set(data['states'])==set(groups['probe']['states']),'same info entries')
        else:
            check(not seen.intersection(data['states']),'no cross-fold reuse')
            seen.update(data['states'])
        if 'tag'in data:groups[data['tag']]=data
    return dict(new_entries=len(seen)-n0,groups=groups,pilot=get(PILOT)['opportunity'],
                training=t,validation=v,flow=get(TRANS),event=get(EVENT),formal=False)
def run(out,row,rev):
    tag,*args=row['args']
    if tag=='input':v=bootstrap()
    elif tag=='sensors':v=forecast.bundle(out)
    elif tag=='forecast':v=forecast.train(out,artifact(SENSORS,'forecast.npz','digest'),*args)
    elif tag=='prediction':
        for k in row['needs']:check(sha(W/k/'forecast.pt')==get(k)['weights'],'prediction seal')
        v=forecast.report([get(k)for k in row['needs']])
    elif tag in sim.BLOCKS or tag=='info':v=simulate(out,tag,*args)
    elif tag=='pilot':v=learn.dataset(out,TRIAL,read_tree,'pilot')[1]
    elif tag=='gate':v=gate(out)
    elif tag=='fit':v=trainer(out,*args)
    elif tag=='freeze':v=assemble(out)
    elif tag=='validate':v=validate(out)
    elif tag=='credit':v=credit(out)
    elif tag=='update':v=update(out,*args)
    elif tag=='policy':v=policy(out)
    elif tag=='report':v=summary(args[0])
    elif tag=='summary':v=finalize()
    else:raise ValueError(tag)
    f=out/'data.json';put(f,v)
    return dict(positions=row['positions'],physical=v.get('physical',0),status='measured',digest=sha(f))
