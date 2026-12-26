"""Z2. Complete the six original continuations on the original Z prefixes only."""
from .common import *
from . import p,p3,p5,s,z,o_sim as sim,decision_bound
from .report_round import simple,difference
from collections import defaultdict
import numpy as np
LABEL='P14Z2'
D=W/LABEL
PREFIX='P04-dev-PX14Z2-'
PLAN=ROOT/'experiments/terrain_memory/p14/z2-protocol.json'
REG=PLAN.with_name('z2.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
END=PREFIX+'summary'
GPU=False
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i,n in zip(z.PARENTS,CFG['reuse']):add(rows,job(i),'control',['table',i],73-n,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),kernel=sha(p3.LIB),Z=CFG['Z'],prior_Z=sha(z.REG),P3=CFG['P3'],
                observer=sha(sim.FITROOT/'history_2601.npz'))
def verify(q):check(all(q[k]==v for k,v in binding().items()),'Z2 seal')
def await_inputs(report):
    old=BASE/('MCP-RL-p04-'+CFG['P3'][:12])/'work/p04'
    check(read(old/p3.LABEL/'complete.json')['phase']=='complete' and sha(old.parents[1]/'work/pulseP3/p3_trot.so')==report['kernel'],'P3 kernel')
    check(p5.CFG['z']==CFG['Z'] and read(p5.ZW/z.LABEL/'complete.json')['phase']=='complete','Z source')
    for i in z.PARENTS:existing(i)
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    other=BASE/('MCP-RL-p04-'+CFG['P5'][:12])/'work/p04/P14P5/latest.json'
    return len(active)+len(read(other).get('active',[]))<int(os.getenv('P14_CPU_WORKERS','15'))
def existing(i):
    d=p5.original(z.job(i));known={};lookup={}
    for a in d['arms']:
        if a['name']=='closed':
            check(a['cut']==3 and not a['valid_slot'],'late branch')
            continue
        check(a['cut']==12 and a['valid_slot'] and not a['pre_late']and not a['post_late'],'Z window')
        key=a['field'],a['pre'],a['post']
        if key in known:
            prev=known[key]
            check(all(prev[k]==a[k]for k in ('ctrl_hash','ticks','stop','decision_prefix','utility','qualified')),'ambiguous action')
        else:known[key]=a
        lookup[a['field'],a['name']]=a
    check(len(known)==CFG['reuse'][i-z.PARENTS.start]and len(lookup)==60,'old count')
    check(all(0<sum(k[:2]==(h,t) for k in known)<6 for h,t in np.ndindex(4,3)),'shared anchors')
    return d,known,lookup
def replay(i):
    d,known,look=existing(i);env=sim.environment(p3.LIB)
    inputs=p5.inputs(i);obs=sim.observer('history_2601')
    def trial(h,a,b):
        return sim.run(env,inputs,i,.9,route=d['spec']['route'],terrain=p.FAMILIES[h],obs=obs,
                  length=d['spec']['length'],offset=d['x0']-(.68+1.9*.9),n=3000,
                  map_params=d['spec']['params'][h],pre=a,post=b)
    h=(i-z.PARENTS.start)%4
    ref=look[h,('return','screen','multi','fixed','direct','ips')[(i-z.PARENTS.start)//4]]
    v,*_=trial(h,ref['pre'],ref['post'])
    check(all(v[k]==ref[k]for k in ('event','decision','consumed','ctrl_hash','stop','ticks','rmse','work_J','slip_m')),'Z exact command replay')
    return known,look,trial,dict(field=h,pre=ref['pre'],post=ref['post'],name=ref['name'],ctrl_hash=ref['ctrl_hash'])
def physical(out,i):
    known,look,trial,replica=replay(i)
    fresh=0;records=[];overview=[]
    X=np.zeros((4,3,8,52),'f4');U=np.zeros((4,3,6))
    for h,a in np.ndindex(4,3):
        prev=next(v for k,v in known.items()if k[:2]==(h,a));input_packet=None
        commands=[];block=[]
        for b in range(6):
            key=(h,a,b)
            if key in known:
                m=known[key]
                source=p5.ZW/z.job(i)/(m['key']+'.npz')
                check(sha(source)==m['trajectory_sha256'],'Z trajectory')
                with np.load(source)as w:cmd=w['command']
                row=simple(m)
                row.update(source_job=z.job(i),borrowed=True)
            else:
                name=f'c{h}a{a}b{b}'
                put(out/'live.json',dict(at=now(),phase=name,completed=1+fresh,planned=73-len(known)))
                v,trace,e,r=trial(*key)
                td=v['decision'];ev=v['event'];cmd=trace[:,37:49].copy()
                check(td==prev['decision'] and ev==prev['event']and v['consumed']==td==prev['consumed']and td>=0,'same clock')
                check(p.hash_rows(trace[:td,:49])==prev['decision_prefix'],'Z decision prefix')
                packet=p.observe(trace,e,ev,td,v['watch'])
                if input_packet is None:input_packet=packet
                check(np.array_equal(input_packet,packet),'after-choice leak')
                fresh+=1
                ok,u=p.loss(v)
                v.update(key=name,qualified=ok,utility=u,borrowed=False,decision_prefix=prev['decision_prefix'],field=h)
                sim.save(out/(name+'.npz'),v,trace,e,r)
                row=simple(v)
            check(row['decision_prefix']==prev['decision_prefix'] and row['ticks']==len(cmd) and p.hash_rows(cmd)==row['ctrl_hash'],'hash')
            check((row['qualified'],row['utility'])==p.loss(row),'unchanged utility')
            block.append(row);commands.append(cmd);U[key]=row['utility']
        X[h,a]=input_packet
        for tag in ['screen','return','multi']:
            old=look[h,tag]
            if old['pre']!=a:continue
            for b,row in enumerate(block):
                c=old['post'];n=min(len(commands[b]),len(commands[c]))
                ids=np.flatnonzero((commands[b][:n]!=commands[c][:n]).any(1))
                shift=round((ids[0]-old['consumed'])*2) if len(ids)else None
                check(shift is None or shift>=0,'early command')
                row['ms_from_'+tag]=int(shift)if shift is not None else None
        records.extend(block)
        if look[h,'screen']['pre']==a:
            screen,ret,raw=[look[h,m]for m in ('screen','return','multi')]
            check(a==ret['pre']==raw['pre'] and screen['proposal']==ret['proposal']==raw['post'],'matched proposal')
            desc=dict(parent=i,field=h,pre=a,proposed=raw['post'],screened=screen['post'],returned=ret['post'],
                   triggered=screen['screen_flag'],screen=screen['qualified'],feedback=ret['qualified'],
                   multi=raw['qualified'],potential=sum(int(v['qualified'])for v in block),
                   best=float(max(v['utility']for v in block)),return_utility=ret['utility'],screen_utility=screen['utility'])
            for label in ['screen','return','multi']:
                times=[v['ms_from_'+label]for v in block if v['qualified']and v['ms_from_'+label]is not None]
                desc['earliest_'+label]=min(times)if times else None
            overview.append(desc)
    check(fresh+len(known)==72 and len(overview)==4 and len(records)==72,'Z2 count')
    check(np.array_equal(X[:,:,:4],np.broadcast_to(X[0,0,:4],X[:,:,:4].shape)),'old information')
    np.savez_compressed(out/'matrix.npz',X=X,U=U)
    return dict(parent=i,rows=records,opportunity=overview,reused=len(known),added=fresh,
                physical=fresh+1,replica=replica,matrix=sha(out/'matrix.npz'))
def opportunity(rows):
    output=dict(n=len(rows),possible=sum(a['potential']>0 for a in rows))
    for key,base in [('screen','screen'),('return','feedback'),('multi','multi')]:
        failed=[a for a in rows if not a[base]]
        eligible=[a for a in failed if a['potential']>0]
        times=[a['earliest_'+key] for a in eligible]
        check(all(t is not None for t in times),'unchanged but different result')
        output[key]=dict(strict=len(rows)-len(failed),salvageable=len(eligible),early=sum(t<=16 for t in times),
             later=sum(t>16 for t in times),failed_all_posts=len(failed)-len(eligible))
    return output
def report(g):
    check([a['parent']for a in g]==list(z.PARENTS),'complete root order')
    r=[v for a in g for v in a['opportunity']]
    U=np.array([[v['utility']for v in a['rows']]for a in g]).reshape(24,4,3,6)
    return dict(roots=len(g),reused=sum(v['reused']for v in g),added=sum(v['added']for v in g),
             duplicates_checked=len(g),opportunity=opportunity(r),flagged=opportunity([a for a in r if a['triggered']]),
             not_flagged=opportunity([a for a in r if not a['triggered']]),success=decision_bound.decompose((U>0).astype(float)),
             utility=decision_bound.decompose(U),formal=False,retrain=False)
def run(out,row,rev):
    if row['kind']=='summary':
        data=report([s.get(k)for k in sorted(row['needs'])]);count=0
    else:
        data=physical(out,row['args'][1]);count=data['physical']
        check(count==row['positions'],'count')
    put(out/'data.json',data)
    return dict(status='measured',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
