"""Z policy export and live whole-body feedback comparison on new moving parents."""
from .common import *
from . import n,n2,p,p3,q,o,o_sim as sim,s
from pathlib import Path
import numpy as np
from collections import Counter
LABEL='P14Z'
D=W/LABEL
PREFIX='P04-dev-PX14Z-'
PLAN=ROOT/'experiments/terrain_memory/p14/z-protocol.json'
REG=PLAN.with_name('z.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
QW=BASE/('MCP-RL-p04-'+CFG['Q'][:12])/'work/p04'
LIB=ROOT/'work/onlineZ/z_trot.so'
PARENTS=range(16424,16448)
CHECK=PREFIX+'export'
END=PREFIX+'summary'
SEED=CFG['seed']
def entry(i):return PREFIX+'entry-'+str(i)
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    add(rows,CHECK,'report',['export'],0,ram=1,disk=1)
    for i in PARENTS:add(rows,entry(i),'entry',['entry',i],1,ram=2.4,disk=1)
    for i in PARENTS:add(rows,job(i),'control',['joint',i],65,[CHECK,entry(i)],ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,[CHECK],ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),lib=sha(LIB),Q=CFG['Q'],registry_Q=sha(q.REG),
                event=sha(ROOT/'scripts/p14/z_policy.hpp'),observer=sha(o.N2W/n2.FIT/'history_2601.npz'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'Z seal')
def await_inputs(report):
    v=read(QW/q.LABEL/'boundary.json')
    check(v['source']==CFG['Q'] and v['registry']==report['registry_Q'],'Q owner')
def local(k):return q.verified(k,W,read(D/'boundary.json')['source'])
def before_admission(rows,tasks):
    if tasks[CHECK]['stage']=='done' and tasks[CHECK].get('assets') and not local(CHECK)['ready']:
        for k in rows:
            if k.startswith(PREFIX+'control-')and tasks[k]['stage']=='new':
                tasks[k].update(stage='not_selected',reason='no verified learned actor')
def priority(r):
    x=r['args'];return (dict(export=0,joint=1,entry=2,summary=3)[x[0]],x[1:])
def group(r):return r['args'][0]
def admit(r,active,tasks,rows):
    a=r['args'][0]
    if a=='summary':
        return all(t.get('assets') or t['stage']in ('not_selected','blocked','error') for k,t in tasks.items() if k!=END)
    if a=='export':return (QW/q.LABEL/'complete.json').is_file()
    if a=='joint':
        if not all(tasks[k].get('assets')for k in r['needs']):return False
        if not local(CHECK)['ready']:return False
    # Entry collection can proceed independently, but cannot crowd earlier queues.
    other=0
    for rev,lane in [(CFG['S2'],'S2'),(CFG['Y'],'Y'),(p3.CFG['S'],'S'),(p3.CFG['P2'],'P2'),
            (q.CONFIG['p3'],'P3'),(p.PROTO['N'],'N')]:
        z=BASE/('MCP-RL-p04-'+rev[:12])/('work/p04/P14'+lane+'/latest.json')
        if z.is_file():other+=len(read(z).get('active',[]))
    return len(active)+other<int(os.getenv('P14_CPU_WORKERS','15'))
def export_one(order,net_a,net_b,name):
    index=order.index(name)
    rows=[]
    for f in range(5):
        k=5*index+f
        for z,d,r in [(net_a,104,3),(net_b,218,6)]:
            check(z['W'][k].shape==(d,32) and z['V'][k].shape==(32,r)and (z['scale'][k]>0).all(),'actor schema')
            rows.extend(z[col][k].reshape(-1)for col in ('center','scale','W','b','V','c'))
    x=np.concatenate(rows).astype(np.float64)
    check(len(x)==5*11309 and np.isfinite(x).all(),'actor size')
    return x
def fetch(out):
    fin=read(QW/q.LABEL/'complete.json')
    if fin['phase']!='complete':return dict(ready=False,why='Q incomplete')
    result=q.verified(q.END,QW,CFG['Q'])
    if result.get('not_selected')or result.get('technical_missing'):
        return dict(ready=False,why='no qualified Q models')
    turn=q.verified(q.job(SEED),QW,CFG['Q'])
    base=QW/q.job(SEED)
    # Q assets are signed. Verify whole tar stream, including exported actor arrays.
    from p04.delivery import closed
    from p08.retire import verify_group
    src,files=closed(POOL/(q.job(SEED)+'.json'))
    assets=read(PUB/'complete'/(q.job(SEED)+'.json'))['assets']
    check(src==CFG['Q']and len(assets)==1,'Q asset split')
    verify_group(files,assets[0])
    with np.load(base/'actor-initial.npz')as a,np.load(base/'actor-continuation.npz')as b:
        heads={name:export_one(turn['actor_order'],a,b,name)for name in turn['actor_order']}
    np.savez_compressed(out/'heads.npz',**heads)
    gate=q.verified(q.GATE,QW,CFG['Q'])
    with np.load(base/'predictions.npz')as f:mask=f['sampled']
    matrix=QW/q.GATE/'matrix.npz'
    check(sha(matrix)==gate['matrix'],'P3 table')
    with np.load(matrix)as d:U=d['U']
    fixed=(U*mask).sum((0,1))/np.maximum(1,mask.sum((0,1)))
    idx=int(np.argmax(fixed))
    return dict(ready=True,source=CFG['Q'],seed=SEED,actors=list(heads),sha256=sha(out/'heads.npz'),
                fixed=[idx//6,idx%6],asset=assets[0]['id'],frozen_train=gate['parents'])
def options(fixed):
    # name, network, prescribed probe/post (-1 for learned), shadow mode, simulated latest slot.
    methods=[
      ('M',None,0,0,0,12),('fixed',None,*fixed,0,12),
      ('ips','ips',-1,-1,0,12),('constant','constant_dr',-1,-1,0,12),
      ('direct','direct_dr',-1,-1,0,12),('first','first_dr',-1,-1,0,12),
      ('multi','multi_dr',-1,-1,0,12),('screen','multi_dr',-1,-1,1,12),
      ('return','multi_dr',-1,-1,2,12),('closed','multi_dr',-1,-1,2,3)]
    for j in range(3):
        methods+=[(f'old{j}','old_dr',j,-1,0,12),(f'fresh{j}','multi_dr',j,-1,0,12)]
    return methods
def arrange(head,pre,post,mode,blind=False,budget=1650.,threshold=.115):
    count=0 if head is None else 5
    check(count or (pre>=0 and post>=0),'no trained actor')
    info=np.array([count,pre,post,int(blind),mode,budget,threshold,.045],float)
    return info if not count else np.r_[info,head]
def score_python(x,weights,post):
    # Independent formulation of the exported actor heads. Reconstruct from the causal packet.
    a=x[3]
    features=np.r_[a,a-x[0]]
    idx=[*range(11),*range(21,45),47,50]
    if post:
        recent=np.concatenate([(x[k]-a)[idx]for k in (4,5,7)])
        if weights[3]>.5:recent[:]=0
        features=np.r_[features,recent,np.eye(3)[int(weights[1])]]
    n=int(weights[0]);d=len(features);h=32;r=6 if post else 3
    z=weights[8:].reshape(n,11309)
    if post:z=z[:,2*104+104*32+32+32*3+3:]
    y=np.clip((features-z[:,:d])/z[:,d:2*d],-4,4)
    u=2*d+d*h
    hidden=np.tanh(np.einsum('ni,nih->nh',y,z[:,2*d:u].reshape(n,d,h))+z[:,u:u+h])
    w=u+h
    return (np.einsum('nh,nho->no',hidden,z[:,w:w+h*r].reshape(n,h,r))+z[:,w+h*r:w+h*r+r]).mean(0)
def verify_scores(a,z,e,weights):
    event=a['event'];t=a['decision']
    if event<0 or t<0 or t>=len(z) or weights[0]==0:return None
    feat=p.observe(z,e,event,t,a['watch'])
    clone=weights.copy();clone[1]=e[t,128]
    diff=float(np.max(np.abs(score_python(feat,clone,False)-e[t,136:139])))
    if a['consumed']>=0:
        diff=max(diff,float(np.max(abs(score_python(feat,clone,True)-e[t,139:145]))))
    check(diff<.002,'online features do not match exported policy')
    return diff
def design(i):
    j=i-16424;check(i in PARENTS,'ID')
    a=((j*7+3)%24+.5)/24
    b=((j*13+5)%24+.5)/24
    friction=.105+.105*a;Y=53+32*b;depth=.0185-.013*b;k=.0044-.0029*b
    return dict(route=(j//2)%2,length=.135 if j%8<4 else .315,
            params=[(.5,10000.,0.,0.),(friction,10000.,0.,0.),(.5,Y,depth,k),(friction,Y,depth,k)])

def trial(out,i):
    entry_k=entry(i)
    startdata=local(entry_k)
    if not startdata['entered']:return dict(arms=[],reason='no native entry',physical=0)
    file=W/entry_k/'integration.npz'
    check(sha(file)==startdata['state'],'Z handover')
    with np.load(file)as raw:start=raw['q0'],raw['state']
    exported=local(CHECK)
    check(exported['ready'] and sha(W/CHECK/'heads.npz')==exported['sha256'],'Z export')
    with np.load(W/CHECK/'heads.npz')as raw:heads={k:raw[k] for k in raw.files}
    info=design(i)
    control=options(exported['fixed'])
    env=sim.environment(LIB)
    args=dict(env=env,start=start,parent=i,speed=.9,route=info['route'],n=3000,obs=sim.observer('history_2601'))
    loc,z0,_,_=sim.run(**args,policy=arrange(None,0,0,0))
    ev=loc['event'];watch=loc['watch']
    if ev<9 or watch<0:return dict(arms=[],locator=loc,reason='no locator',physical=1)
    x0=float(z0[ev,100+3*watch]-.055)
    rows=[];count=1
    for h,params in enumerate(info['params']):
        base=None;preholds={};heads_applied={}
        # Counterbalance evaluation priority, without changing any physical inputs.
        tests=control[(i+h)%len(control):]+control[:(i+h)%len(control)]
        for name,actor,probe,b,mode,cut in tests:
            key=f'c{h}_{name}'
            put(out/'live.json',dict(phase=key,at=now(),completed=count,planned=65))
            w=arrange(heads[actor] if actor else None,probe,b,mode,actor=='old_dr')
            a,z,e,r=sim.run(**args,terrain=p.FAMILIES[h],map_params=params,length=info['length'],
                          offset=x0-(.68+1.9*.9),cut=cut,policy=w)
            count+=1
            err=verify_scores(a,z,e,w)
            t=a['decision'];event=a['event']
            qd=e[-1]
            slot=a['consumed']
            zero=max(0,event)
            before=event==ev and a['watch']==watch and a['patch_tick']>=0 and abs(event-a['patch_tick'])<=2 and p.same(z0,z,max(0,a['patch_tick']))
            ok,u=p.loss(a)
            first=int(qd[128]);candidate=int(qd[129]);last=int(qd[130])
            a.update(name=name,field=h,key=key,qualified=ok,utility=u,aligned=bool(before),actor=actor,
                pre=first,proposal=candidate,post=last,pre_late=bool(qd[131]),post_late=bool(qd[132]),
                pre_us=float(qd[133]),review_us=float(qd[134]),screen_flag=bool(qd[135]),score_parity=err,
                first_tick_us=float(z[event,116])if event>=0 else None,
                commit_tick_us=float(z[t,116])if t>=0 else None,
                valid_slot=bool(slot>=0 and t>=0 and not qd[132]),
                decision_prefix=p.hash_rows(z[:max(0,t),:49]),pre_prefix=p.hash_rows(z[:zero,:49]),
                actuator_review=qd[150:198].reshape(6,8).tolist(),alternative_motion=qd[198:204].tolist())
            preholds[name]=z[:,37:49].copy()
            heads_applied[name]=a
            if name=='M':base=preholds[name]
            sim.save(out/(key+'.npz'),a,z,e,r)
            rows.append(a)
        for x,y in [('return','screen'),('screen','multi'),('return','multi'),('multi','M'),
                    ('fresh0','old0'),('fresh1','old1'),('fresh2','old2'),('return','closed')]:
            u=preholds[x];v=preholds[y];n0=min(len(u),len(v))
            diff=np.flatnonzero((u[:n0]!=v[:n0]).any(1))
            a=heads_applied[x];b=heads_applied[y]
            mean=int(diff[0])if len(diff) else -1
            same=int(a['decision']==b['decision']and a['decision']>=0 and a['decision_prefix']==b['decision_prefix'])
            if x.startswith('fresh')and not a['pre_late']and not b['pre_late']and min(a['decision'],b['decision'])>=0:
                check(same,'non-matched pre')
            a.setdefault('contrasts',{})[y]=dict(first_change=mean,common_prefix=same,changed=int(len(diff)),
                 shift=mean-a['decision']if mean>=0 and a['decision']>=0 else None)
        check(heads_applied['closed']['consumed']<0 and heads_applied['closed']['post']==0,'late packet used')
    return dict(spec=info,locator=loc,x0=x0,arms=rows,physical=count)
def interval(delta):
    x=np.array(delta,float)
    if not len(x):return None
    boot=np.random.default_rng(51127).integers(0,len(x),size=(20000,len(x)))
    lo,hi=np.quantile(x[boot].mean(1),[.025,.975])
    return dict(mean=float(x.mean()),low=float(lo),high=float(hi),parents=len(x))
def compare(data):
    usable=[d for d in data if len(d['arms'])==64]
    z=[a for d in usable for a in d['arms']]
    totals=dict(registered_parents=len(PARENTS),entered=len(usable),physical=sum(a['physical']for a in data),
          scored=len(z),failed_entrance=[d.get('reason')for d in data if not d['arms']],formal_test=False)
    if not z:return totals
    keys=[v[0]for v in options([0,0])]
    summaries={};comparisons={}
    table={name:{(a['parent'],a['field']):a for a in z if a['name']==name} for name in keys}
    for tag,by in table.items():
        s=list(by.values())
        assert len(s)==4*len(usable)
        t=[a['commit_tick_us'] for a in s if a['decision']>=0]
        summaries[tag]=dict(n=len(s),qualified=sum(a['qualified']for a in s),motion=sum(a['success']for a in s),
            utility=float(np.mean([a['utility']for a in s])),aligned=sum(a['aligned']for a in s),
            late=sum(a['post_late']for a in s),pre_late=sum(a['pre_late']for a in s),
            actuated=sum(a['valid_slot']for a in s),screened=sum(a['screen_flag']for a in s),
            over2ms=sum(v>2000 for v in t),tick_us=np.quantile(t,[.5,.95,.99,1]).tolist()if t else None,
            pre_count=dict(Counter(str(a['pre'])for a in s)),post_count=dict(Counter(str(a['post'])for a in s)))
    ids=sorted(set(a['parent']for a in z))
    def vector(k,col):
        return np.array([[float(table[k][(i,h)][col])for h in range(4)]for i in ids])
    for a,b in [('multi','M'),('multi','fixed'),('multi','constant'),('multi','ips'),('multi','direct'),('multi','first'),
            ('return','screen'),('return','multi'),('return','M'),('return','closed'),('screen','multi'),
            ('fresh0','old0'),('fresh1','old1'),('fresh2','old2')]:
        x=vector(a,'qualified');y=vector(b,'qualified')
        stable=[(table[a][i],table[b][i])for i in table[a] if not table[a][i]['stop'] and not table[b][i]['stop']]
        r=dict(utility=interval((vector(a,'utility')-vector(b,'utility')).mean(1)),success=interval((x-y).mean(1)),
             gained=int((x>y).sum()),lost=int((x<y).sum()),both_completed=len(stable),
             differences_on_completers={k:float(np.mean([l[k]-m[k]for l,m in stable])) if stable else None
                    for k in ('slip_m','work_J','rmse','projection_Nms','max_yield_m')})
        if b in next(iter(table[a].values())).get('contrasts',{}):
            rv=[(v,v['contrasts'][b])for v in table[a].values()]
            r.update(common=sum(x['common_prefix']for v,x in rv),different=sum(x['changed']>0 for v,x in rv),
                   timely_rewrite=sum(bool(x['common_prefix'] and x['changed']>0 and v['valid_slot'] and
                     v['commit_tick_us']<=2000 and 0<=x['shift']<=8 and v['post']!=table[b][k]['post'])for k,v in table[a].items()for x in [v['contrasts'][b]]))
        comparisons[f'{a}-{b}']=r
    effects={}
    for j in (1,2):
        d0=vector('fresh0','utility')-vector('old0','utility')
        d1=vector('fresh'+str(j),'utility')-vector('old'+str(j),'utility')
        effects[str(j)]=dict(interaction=interval((d1-d0).mean(1)),net=interval((vector('fresh'+str(j),'utility')-vector('fresh0','utility')).mean(1)))
    return dict(totals,methods=summaries,paired=comparisons,probe=effects)
def run(out,row,rev):
    step,*a=row['args'];count=0
    if step=='export':ans=fetch(out)
    elif step=='entry':
        from .m_run import fresh
        v=fresh(out,a[0]);count=1
        ans=dict(parent=a[0],entered=v is not None,state=sha(out/'integration.npz')if v is not None else None)
    elif step=='joint':
        ans=trial(out,a[0]);count=ans['physical'];check(count in (0,1,65),'new parent counts')
    elif step=='summary':
        res=local(CHECK)
        if not res['ready']:ans=dict(skipped=True,reason=res['why'])
        else:
            status=read(D/'status.json')['tasks']
            keys=[job(i) for i in PARENTS if status[job(i)]['stage']=='done']
            ans=compare([local(k)for k in keys])
            ans['missing']=[i for i in PARENTS if job(i) not in keys]
    else:raise ValueError(step)
    put(out/'data.json',ans)
    return dict(status='measured'if not ans.get('skipped') else 'not_selected',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
