"""Re-test Z's same frozen controller under a simultaneous contact solution."""
from .common import *
from . import z,p5,p,j2,v2,s,o_sim as sim
from .report_round import pair,difference
from pathlib import Path
import numpy as np
LABEL='P14Z3'
D=W/LABEL
PREFIX='P04-dev-PX14Z3-'
PLAN=ROOT/'experiments/terrain_memory/p14/z3-protocol.json'
REG=PLAN.with_name('z3.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/transportZ3/z3_trot.so'
END=PREFIX+'summary'
V2=BASE/('MCP-RL-p04-'+CFG['V2'][:12])/'work/p04'
HEAD=p5.ZW/z.CHECK/'heads.npz'
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in z.PARENTS:add(rows,job(i),'control',['frozen',i],33,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),lib=sha(LIB),seed=z.SEED,weights=sha(HEAD),Z=CFG['Z'],
                code=sha(ROOT/'scripts/p14/z_policy.hpp'),rate=sha(ROOT/'scripts/p14/v2_boundary.hpp'))
def verify(a):check(all(a[k]==v for k,v in binding().items()),'Z3 identity')
def await_inputs(report):
    old=read(p5.ZW/z.LABEL/'boundary.json')
    check(old['event']==report['code'] and old['source']==CFG['Z']and p5.original(z.CHECK)['sha256']==report['weights'],'frozen policy')
    check(j2.signed(V2,CFG['V2'],v2.END)['model_check'] and
              read(V2/v2.LABEL/'boundary.json')['boundary']==report['rate'],'V2 mechanics')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    path=BASE/('MCP-RL-p04-'+CFG['V3'][:12])/'work/p04/P14V3/latest.json'
    return len(active)+len(read(path).get('active',[]))<int(os.getenv('P14_CPU_WORKERS','15'))
def inputs(i):
    d=p5.original(z.job(i));export=p5.original(z.CHECK)
    check(export['seed']==z.SEED and export['sha256']==sha(HEAD),'fixed seed')
    with np.load(HEAD)as f:heads={k:f[k]for k in f.files}
    info=d['spec'];x0=d['x0']
    config=z.options(export['fixed']);bank={(a['field'],a['name']):a for a in d['arms']}
    env=sim.environment(LIB)
    base=dict(env=env,start=p5.inputs(i),parent=i,speed=.9,route=info['route'],n=3000,obs=sim.observer('history_2601'))
    def run(h,arm):
        name,actor,pre,b,mode,cut=arm
        w=z.arrange(heads[actor]if actor else None,pre,b,mode,actor=='old_dr')
        a,tr,e,r=sim.run(**base,terrain=p.FAMILIES[h],map_params=info['params'][h],length=info['length'],
                           offset=x0-(.68+1.9*.9),cut=cut,policy=w)
        err=z.verify_scores(a,tr,e,w)
        t=a['decision'];event=a['event'];q=e[-1]
        old=bank[h,name];a['qualified'],a['utility']=p.loss(a)
        pre_hash=p.hash_rows(tr[:max(0,event),:49])
        aligned=(event==old['event']and abs(event-a['patch_tick'])<=2 and a['watch']==old['watch']and pre_hash==old['pre_prefix'])
        check(q[216]==0.,'reference geometry')
        a.update(name=name,field=h,key=f'c{h}_{name}',aligned=bool(aligned),actor=actor,borrowed=False,
           pre=int(q[128]),proposal=int(q[129]),post=int(q[130]),pre_late=bool(q[131]),post_late=bool(q[132]),
           pre_us=float(q[133]),review_us=float(q[134]),screen_flag=bool(q[135]),score_parity=err,
           first_tick_us=float(tr[event,116])if event>=0 else None,commit_tick_us=float(tr[t,116])if t>=0 else None,
           valid_slot=bool(a['consumed']>=0 and t>=0 and not q[132]),pre_prefix=pre_hash,
           decision_prefix=p.hash_rows(tr[:max(0,t),:49]),actuator_review=q[150:198].reshape(6,8).tolist(),
           alternative_motion=q[198:204].tolist(),rate_error=float(max(q[214],q[218])),inner_solves=int(q[215]),
           old_score=old['qualified'],old_utility=old['utility'],old_pre=old['pre'],old_post=old['post'])
        return a,tr,e,r
    return d,bank,config,run
def control(out,i,persist=sim.save):
    d,bank,config,run=inputs(i)
    # Assignment rotated among the non-learned and learned dry controllers, preserving deadlines.
    test=config[(i-z.PARENTS.start)%16];h=(i-z.PARENTS.start)//4%2
    sentinel,*_=run(h,test);old=bank[h,test[0]]
    matched=all(sentinel[k]==old[k]for k in ('ctrl_hash','stop','ticks','slip_m','qualified'))
    check(matched or sentinel['pre_late']or (sentinel['post_late']and sentinel['cut']==12),'unexpected dry discrepancy')
    rows=[];count=1
    for k,a in bank.items():
        if k[0]>=2:continue
        src=p5.ZW/z.job(i)/(a['key']+'.npz')
        check(sha(src)==a['trajectory_sha256'],'original dry arm')
        rows.append(dict(a,borrowed=True,source_job=z.job(i),old_score=a['qualified'],old_utility=a['utility'],old_pre=a['pre'],old_post=a['post']))
    for h in (2,3):
        by={};u={}
        for v in config[(i+h)%16:]+config[:(i+h)%16]:
            name=v[0];put(out/'live.json',dict(at=now(),phase=f'{h}_{name}',completed=count,planned=33))
            a,tr,e,r=run(h,v)
            persist(out/(a['key']+'.npz'),a,tr,e,r)
            by[name]=a;u[name]=tr[:,37:49].copy()
            rows.append(a);count+=1
        for left,right in [('return','screen'),('screen','multi'),('return','multi'),('multi','M'),
                           ('fresh0','old0'),('fresh1','old1'),('fresh2','old2'),('return','closed')]:
            a=by[left];b=by[right];n=min(len(u[left]),len(u[right]))
            idx=np.flatnonzero(np.any(u[left][:n]!=u[right][:n],axis=1))
            t=int(idx[0])if len(idx)else -1
            same=int(a['decision']==b['decision']and a['decision']>=0 and a['decision_prefix']==b['decision_prefix'])
            if not a['pre_late']and not b['pre_late']and (left.startswith('fresh')or right in ('screen','multi','closed')):
                check(same,'common proposal prefix')
            a.setdefault('contrasts',{})[right]=dict(first_change=t,common_prefix=same,changed=len(idx),
                    shift=t-a['decision']if t>=0 and a['decision']>=0 else None)
        check(not by['closed']['valid_slot'] and by['closed']['post']==0,'late command')
    return dict(arms=rows,parent=i,physical=count,identity=matched,replica=test[0],field=sentinel['field'])
def report(groups):
    total=z.compare(groups)
    new=[v for g in groups for v in g['arms']if not v['borrowed']]
    check(len(new)==768,'only yielding conditions')
    extra={}
    for left,right in [('multi','M'),('multi','fixed'),('multi','direct'),('multi','first'),('return','M'),
                        ('return','screen'),('return','multi'),('fresh0','old0'),('fresh1','old1'),('fresh2','old2')]:
        contrast=pair(new,left,right,'name')
        delta=[]
        for i in z.PARENTS:
            m=sum((int(a['qualified'])-int(a['old_score']))*(1 if a['name']==left else -1)for a in new
                  if a['parent']==i and a['name'] in (left,right))
            delta.append(m/2.)
        contrast['model_interaction']=difference(delta)
        extra[left+'-'+right]=contrast
    return dict(original_design=total,changed_only=extra,identical=sum(d['identity']for d in groups),
         max_residual=max(a['rate_error'] for a in new),invalid_rate=sum(a['rate_error']>1.e-5 for a in new),
         different_pre=sum(a['pre']!=a['old_pre']for a in new),changed_post=sum(a['post']!=a['old_post']for a in new),
         late_natural=sum((a['pre_late']or a['post_late'])and a['name']!='closed'for a in new),formal=False)
def run(out,row,rev):
    if row['kind']=='summary':
        obj=report([s.get(k)for k in row['needs']]);n=0
    else:
        obj=control(out,row['args'][1]);n=obj['physical'];check(n==33 and len(obj['arms'])==64,'paired')
    put(out/'data.json',obj)
    return dict(status='measured',physical=n,positions=row['positions'],digest=sha(out/'data.json'))
