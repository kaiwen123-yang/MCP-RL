"""P14 Q8. Separate, sealed assignment; W61 leases and the existing P04 publisher."""
from .common import *
from . import q8_motion as sim,q8_learn as learn,j2,j8,w2,continuation as ct
from collections import defaultdict,Counter
import numpy as np
PLAN=sim.PLAN;CFG=sim.CFG;SCOPE=CFG['scope']
LABEL='P14Q8';PREFIX='P04-dev-PX14Q8-';REG=PLAN.with_name('q8.json');D=W/LABEL
SOURCE=PREFIX+'input';GATE=PREFIX+'gate';FREEZE=PREFIX+'freeze';CHECK=PREFIX+'validation';END=PREFIX+'summary'
PENDING_GIB=24;FREE_GIB=115
GROUPS=('handover','probe','clock','short','long','cross','stress')
def key(i,c=None):return PREFIX+'control-'+sim.role(i)+'-'+str(i)+(''if c is None else '-cell'+str(c))
def entry(i):return PREFIX+'entry-'+str(i)
def fit(method,seed):return PREFIX+'fit-'+method+'-'+str(seed)
def fits():return [fit(m,s)for s in CFG['seeds']for m in CFG['methods']]
def report(tag):return PREFIX+'report-'+tag
def load(write=False):return registry(sys.modules[__name__],write)
def get(k):return ct.verified(os.environ['P04_SHA'],LABEL,k)
def build():
    rows={};groups=defaultdict(list)
    add(rows,SOURCE,'report',['input'],0,ram=2,disk=1)
    for tag in ('danger','validation','handover','probe','clock','stress'):
        for i in sim.BLOCKS[tag]:
            planned=1+4*len(sim.design(tag,sim.long_route(i)))
            groups[tag].append(add(rows,key(i),'control',[tag,i],planned,[SOURCE],ram=3,disk=2))
    add(rows,GATE,'report',['gate'],0,groups['danger'],ram=3,disk=1)
    for seed in CFG['seeds']:
        for m in CFG['methods']:
            add(rows,fit(m,seed),'fit',['fit',m,seed],0,[GATE],gpu=4096,ram=4,disk=1)
    add(rows,FREEZE,'report',['freeze'],0,[GATE],ram=3,disk=1)
    add(rows,CHECK,'report',['validate'],0,[FREEZE,*groups['validation']],ram=3,disk=1)
    for tag in sim.MAIN:
        for i in sim.BLOCKS[tag]:
            shared=tag=='cross'
            if shared:add(rows,entry(i),'control',['entry',i],1,[SOURCE],ram=3,disk=1)
            for c in ([0,1,2,3] if shared else [None]):
                dep=[FREEZE,entry(i)]if shared else [FREEZE]
                planned=4*len(sim.design(tag,sim.long_route(i)))+int(not shared)
                groups[tag].append(add(rows,key(i,c),'control',[tag,i,c],planned,dep,ram=3,disk=2))
    for tag in GROUPS:add(rows,report(tag),'report',['report',tag],0,groups[tag],ram=4,disk=1)
    add(rows,END,'summary',['summary'],0,[CHECK,*[report(k)for k in GROUPS]],ram=3,disk=1)
    return rows
def binding():
    return dict(protocol=sha(PLAN),kernel=sha(sim.LIB),M=sha(w2.m_speed.library),veto=j2.binding()['veto'],
                P8=sim.ORIGIN,policy=CFG['policy'],formal=False)
def verify(t):check(all(t[k]==v for k,v in binding().items()),'Q8 seal')
def await_inputs(t):
    b=read(sim.UP/'P14P8'/'complete.json')
    check(b['phase']=='complete' and b['registry']==CFG['registry'] and b['source']==sim.ORIGIN and b['published']==625,'prior complete')
    check([i for r in sim.BLOCKS.values()for i in r]==list(range(17952,18560)),'reserved ranges')
    check(len(fits())==30,'paired fits')
    for tag,ids in sim.BLOCKS.items():
        for long in set(map(sim.long_route,ids)):
            for enabled in [True,False]:
                v=sim.design(tag,long,enabled)
                check(len(set(v.values()))==len(v),'duplicated arm '+tag)
                if tag in GROUPS:
                    check('P8_later'in v and 'rule'in v,'mandatory controls')
                    check(all(a in v and b in v and a!=b for a,b,_ in sim.pairs(tag,long,enabled)),'pairs')
    j2.params()
def group(row):
    tag,*rest=row['args']
    return (tag,rest[0])if tag in ('report','fit')else tag
def priority(row):
    tag,*rest=row['args']
    if tag in ('input','gate','fit','freeze','report','validate','summary'):return (-1,tag,rest[::-1])
    weights=dict(danger=7,validation=2,handover=2,probe=2,clock=1,stress=1,entry=1,short=5,long=8,cross=2)
    order=['danger','handover','validation','probe','entry','clock','stress','cross','long','short']
    n=rest[0]-sim.BLOCKS['cross'if tag=='entry'else tag].start
    return (n//weights[tag],order.index(tag),rest)
def before_admission(rows,tasks):
    if tasks[GATE]['stage']=='done'and tasks[FREEZE]['stage']=='new':
        if not get(GATE)['enabled']:
            for k in fits():
                if tasks[k]['stage']=='new':tasks[k].update(stage='not_selected',reason='Q8 no training opportunity')
        if any(tasks[k]['stage']in ('error','blocked')for k in fits()):
            tasks[FREEZE].update(stage='blocked',reason='incomplete paired models')
def admit(row,active,tasks,rows):
    if row['args'][0]=='freeze'and not all(tasks[k]['stage']in ('done','not_selected')for k in fits()):return False
    if row['cost'][2]:return sum(bool(r['cost'][2])for r in active)<CFG['lease_gpu_jobs']
    return sum(not r['cost'][2]for r in active)<min(CFG['lease_cpu_max'],int(os.getenv('P14_CPU_WORKERS','15')))

def artifact(k,name,field):
    f=W/k/name
    check(sha(f)==get(k)[field],'artifact '+k)
    with np.load(f)as z:return dict(z)
def models(trained):
    p=sim.oldpack()
    if trained:p.update(artifact(FREEZE,'q8-policy.npz','weights'))
    return p
def bootstrap(out):
    p=sim.oldpack()
    check(p['pre_later'].shape[0]==6 and p['post_later'].shape[0]==6,'P8 later')
    # Inventory for exclusion. No score from a previous evaluation enters learning.
    prior=set()
    for rev,scope in ((sim.ORIGIN,'P14P8'),(sim.old.ORIGIN,'P14O8')):
        folder=ct.root(rev)
        for k in read(folder/scope/'status.json')['tasks']:
            f=folder/k/'integration.npz'
            if f.is_file():prior.add(sha(f))
    check(len(prior)>=1024,'signed O8/P8 bank')
    return dict(formal=False,source=sim.ORIGIN,policy=CFG['policy'],states=sorted(prior),loaded=list(sorted(p)))
def fresh(out,i):
    from .m_run import fresh as acquire
    start=acquire(out,i,q8=True)
    if start is None:return None,None
    digest=sha(out/'integration.npz')
    check(digest not in get(SOURCE)['states'],'duplicate state')
    return start,digest
def acquire_shared(out,i):
    start,state=fresh(out,i)
    return dict(parent=i,entered=start is not None,state=state,physical=1,formal=False)
def simulate(out,tag,i,cell=None):
    if tag=='cross':
        a=get(entry(i));state=a['state'];start=None
        if a['entered']:
            v=artifact(entry(i),'integration.npz','state');start=v['q0'],v['state']
    else:start,state=fresh(out,i)
    count=int(tag!='cross')
    if start is None:return dict(parent=i,entered=False,physical=count,cell=cell,groups=[],formal=False)
    learned=tag in sim.MAIN and get(FREEZE)['enabled']
    tree=tag in ('danger','validation');p={}if tree else models(learned)
    groups=[]
    for h in range(4):
        dest=out/('field-'+str(h));dest.mkdir()
        g=sim.branches(dest,i,h,start)if tree else sim.panel(dest,i,h,start,p,learned,cell)
        check(g['digest']==sha(dest/'trace.npz'),'trace')
        for a in g['rows']:
            check(sha(dest/(a['saved_as']+'.npz'))==a['trajectory_sha256'],'motion')
            for n in ['o8','p8','q8']:
                check(sha(dest/(a['variant']+'-'+n+'.npz'))==a[n+'_trace'],'side record')
        put(dest/'sealed-field.json',g)
        groups.append(g);count+=g['physical']
    return dict(parent=i,entered=True,cell=cell,state=state,groups=groups,physical=count,learned=learned,formal=False)
def read_tree(i):return get(key(i)),W/key(i)
def trainer(out,k,s):
    check(get(GATE)['enabled'],'training gate')
    return learn.train(out,artifact(GATE,'set.npz','digest'),k,s)
def weights(k,s):
    name=fit(k,s);z=get(name)
    check(z['view']==k and z['seed']==s and z['parents']==list(sim.TRAIN) and z['world']==sha(W/name/'world.pt'),'model lineage')
    return artifact(name,'actor.npz','actor')
def assemble(out):
    if not get(GATE)['enabled']:return dict(enabled=False,reason='Q8 gate closed',formal=False)
    return learn.assemble(out,artifact(GATE,'set.npz','digest'),weights)
def validate(out):
    t,v=learn.dataset(out,sim.VAL,read_tree,True)
    check(set(v['states']).isdisjoint(get(GATE)['states']),'separate validation')
    use=get(FREEZE)['enabled'];v.update(learned=use,after_freeze=True,scores=learn.validate(t,models(use),use))
    return v

METRICS=['qualified','completed','qualified_in_time','low_slip','all_pass','joint','load_bad',
         'menu_one','n_active','active_no_choice','probe_offers','gate_declines','pulse_ticks','clip_events',
         'swing_changes','ramp_ticks','moved_feet','due_checks','ready_by_due','waiting_ticks','physical_not_ready',
         'held_despite_load','unverified_lifts','over2ms','second_exposed']
BOTH=['slip_per_m','work_J','rmse','load_mae','velocity_rmse']
def summarize(rows):
    return dict(n=len(rows),**{key:int(sum(r[key]for r in rows)) for key in METRICS},
        stops=dict(Counter(r['stop']or'end'for r in rows)))
def contrasted(items,terms,metric):
    per=defaultdict(list)
    for i,h,cell,mission,v in items:
        if metric in BOTH and not all(v[n]['completed']for n in terms):continue
        per[i].append(sum(a*v[name][metric]for name,a in terms.items()))
    return j8.interval([np.mean(seq)for seq in per.values()])
def compare(items,a,b):
    deltas=[int(v[a]['qualified'])-int(v[b]['qualified'])for _,_,_,_,v in items]
    return dict(gains=deltas.count(1),damage=deltas.count(-1),
        changed=sum(v[a]['ctrl_hash']!=v[b]['ctrl_hash']for *_,v in items),
        effects={k:contrasted(items,{a:1,b:-1},k) for k in ['qualified','all_pass','qualified_in_time','joint','low_slip',*BOTH]})
def crossover(items,names):
    # Four conditions per original integration. Direction contrasts stay within a phase.
    cells=defaultdict(dict)
    for i,h,cell,_,v in items:cells[i,h][cell]=v
    out={}
    for name in names:
        values=defaultdict(list);by_cell=[]
        for ix in range(4):
            by_cell.append(summarize([u[ix][name]for u in cells.values()]))
        for (i,h),v in cells.items():
            check(sorted(v)==[0,1,2,3],'paired direction cells')
            for metric in ['joint','qualified','all_pass','waiting_ticks']:
                z=np.array([v[c][name][metric]for c in range(4)],dtype=float)
                values[i,metric].append([.5*(z[2]+z[3]-z[0]-z[1]),.5*(z[1]+z[3]-z[0]-z[2]),z[3]-z[2]-z[1]+z[0]])
        effects={}
        for metric in ['joint','qualified','all_pass','waiting_ticks']:
            u=np.array([np.mean(x,0)for (i,k),x in values.items()if k==metric])
            effects[metric]={k:j8.interval(u[:,j])for j,k in enumerate(['direction','phase','interaction'])}
        out[name]=dict(cells=by_cell,effects=effects)
    return out

def summary(tag):
    data=[];states=[];missing=[];case_hash={};material={}
    for i in sim.BLOCKS[tag]:
        master=None
        for cell in ([0,1,2,3] if tag=='cross'else [None]):
            k=key(i,cell);a=get(k)
            if not a['entered']:
                if i not in missing:missing.append(i)
                continue
            if master is None:
                master=a['state'];states.append(master)
                check(master==sha(W/(entry(i)if tag=='cross'else k)/'integration.npz'),'entry')
            check(a['state']==master and len(a['groups'])==4,'common source')
            for h,g in enumerate(a['groups']):
                f=W/k/('field-'+str(h))/'trace.npz'
                check(sha(f)==g['digest']and len({r['input_sha']for r in g['rows']})==1,'paired conditions')
                u=g['rows'][0];p=g['mission']['phase']
                check(case_hash.setdefault((i,p),u['input_sha'])==u['input_sha'],'unmatched phase')
                check(material.setdefault((i,h),(g['material'],g['mission']['layout'],g['mission']['frac']))==
                      (g['material'],g['mission']['layout'],g['mission']['frac']),'ground drift')
                v={}
                for r in g['rows']:
                    z=dict(r,joint=r['stop']=='joint_range',load_bad=r['unverified_lifts']>0)
                    v[z['variant']]={k:z[k]for k in METRICS+BOTH+['ctrl_hash','stop','speed']}
                data.append((i,h,cell,g['mission'],v))
    check(len(set(states))==len(states),'reused parent')
    res=dict(tag=tag,states=states,missing=missing,formal=False,tables={})
    if not data:return res
    names=list(data[0][-1])
    enabled='Q8'in names
    check(all(list(v)==names for *_,v in data),'consistent designs')
    if tag=='cross':
        check(all(case_hash[i,0]!=case_hash[i,1]for i in sim.BLOCKS[tag]if i not in missing),'phase change')
        res['cross']=crossover(data,names)
    for speed in [None,.5,.9,1.2]:
        cases=data if speed is None else [r for r in data if r[-2]['speed']==speed]
        if not cases:continue
        pairs={(a,b):None for a,b,_ in sim.pairs(tag,sim.long_route(cases[0][0]),enabled)}
        if tag in ('short','long')and enabled:
            pairs.update({('P8_handover','P8_later'):None,('no_value','P8_later'):None})
        effects={a+'-'+b:compare(cases,a,b)for a,b in pairs}
        terms={}
        if 'BN_base'in names:
            terms['ABC']={('Q8' if z else 'no_handover')if m=='B'and a=='A'else m+a+('_transfer'if z else '_base'):p*q*(1 if z else -1)
                  for m,p in [('B',1),('D',-1)] for a,q in [('A',1),('N',-1)]for z in [0,1]}
        if 'packet_0_0'in names:
            for j in (1,2):
                terms['information_'+str(j)]={f'packet_{j}_0':1,f'packet_{j}_1':-1,'packet_0_0':-1,'packet_0_1':1}
        interactions={k:{metric:contrasted(cases,w,metric)for metric in ['qualified','qualified_in_time','all_pass','low_slip']}
                      for k,w in terms.items()}
        scores={k:summarize([v[k]for *_,v in cases])for k in names}
        sub={}
        for mission in sorted({e[3]['mission']for e in cases}):
            sub[mission]={n:summarize([v[n]for i,h,c,d,v in cases if d['mission']==mission])for n in names}
        res['tables'][str(speed or 'all')]=dict(assigned=len(cases),scores=scores,pairs=effects,interactions=interactions,missions=sub)
    return res
def finalize():
    t=get(GATE);v=get(CHECK)
    seen=set(get(SOURCE)['states'])
    groups={}
    for data in [t,v,*[get(report(tag))for tag in GROUPS]]:
        check(not seen.intersection(data['states']),'independent development sets')
        seen.update(data['states'])
        if 'tag'in data:groups[data['tag']]=data
    return dict(new_entries=len(seen)-len(get(SOURCE)['states']),groups=groups,training=t,validation=v,formal=False)
def run(out,row,rev):
    tag,*args=row['args']
    if tag=='input':v=bootstrap(out)
    elif tag=='entry':v=acquire_shared(out,*args)
    elif tag in sim.BLOCKS:v=simulate(out,tag,*args)
    elif tag=='gate':v=learn.dataset(out,sim.TRAIN,read_tree)[1]
    elif tag=='fit':v=trainer(out,*args)
    elif tag=='freeze':v=assemble(out)
    elif tag=='validate':v=validate(out)
    elif tag=='report':v=summary(args[0])
    elif tag=='summary':v=finalize()
    else:raise ValueError(tag)
    f=out/'data.json';put(f,v)
    return dict(positions=row['positions'],physical=v.get('physical',0),status='measured',digest=sha(f))
