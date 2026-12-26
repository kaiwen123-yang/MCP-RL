"""P4. Extend the measured P3 bank using mechanical options on identical histories."""
from .common import *
from . import p,p2,p3,q,s,y,o_sim as sim,decision_bound
from pathlib import Path
import numpy as np
LABEL='P14P4'
D=W/LABEL
PREFIX='P04-dev-PX14P4-'
PLAN=ROOT/'experiments/terrain_memory/p14/p4-protocol.json'
REG=PLAN.with_name('p4.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/rangeP4/p4_trot.so'
END=PREFIX+'summary'
ACTIONS={6:(1,0),7:(4,0),8:(5,0),9:(5,4)}
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in p.PARENTS:add(rows,job(i),'control',['extend',i],49,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),lib=sha(LIB),parent=sha(p3.REG),observer=sha(sim.FITROOT/'history_2601.npz'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'P4 identity')
def await_inputs(report):
    check(read(q.P3W/p3.LABEL/'complete.json')['phase']=='complete','P3 input')
    check(read(q.P3W/p3.END/'data.json')['eligible']==list(p.PARENTS),'history alignment')
    check(read(BASE/('MCP-RL-p04-'+CFG['z'][:12])/'work/p04/P14Z/latest.json')['physics_positions']==1584,'Z complete physical set')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    last=BASE/('MCP-RL-p04-'+CFG['X2'][:12])/'work/p04/P14X2/latest.json'
    return len(active)+len(read(last).get('active',[]))<int(os.getenv('P14_CPU_WORKERS','15'))
def old(i):
    key=p3.job(i)
    path,r=verified_job(key)
    check(path==q.P3W/key and r['source']==CFG['p3'] and sha(path/'data.json')==r['digest'],'P3 receipt')
    d=read(path/'data.json')
    check(d['eligible']and d['post_prefix']and d['old_equal']and d['table']==sha(path/'table.npz'),'P3 common state')
    with np.load(path/'table.npz')as f:bank={k:f[k] for k in f.files}
    return d,bank
def old_path(i,v):
    parent=(p3.P2W/p2.job(i))if v['from_P2']else(q.P3W/p3.job(i))
    f=parent/(v['key']+'.npz')
    check(sha(f)==v['trajectory_sha256'],'retained trajectory')
    return f
def prepare(i):
    oldrows,bank=old(i)
    scene=oldrows['spec']
    return oldrows,bank,dict(env=sim.environment(LIB),start=sim.inputs(i),parent=i,speed=.9,
                            route=scene['route'],n=3000,obs=sim.observer('history_2601'),sense=0,
                            length=scene['length'],offset=oldrows['locator_x']-(.68+1.9*.9))
def evaluate(args,source,h,a,b):
    flag,legacy=ACTIONS[b] if b in ACTIONS else (0,b)
    return sim.run(**args,terrain=p.FAMILIES[h],map_params=source['spec']['conditions'][h],
                   pre=a,post=legacy,policy=[CFG['duration_ticks'],flag,*y.SPEC['args']])
def physical(out,i,debug=False):
    source,bank,args=prepare(i)
    h=(i-p.BEGIN)%4;a=(i-p.BEGIN)%3;b=(i-p.BEGIN)%6
    replay,z,signals,r=evaluate(args,source,h,a,b)
    original=source['rows'][h*18+a*6+b]
    same=bool(replay['ctrl_hash']==original['ctrl_hash'] and replay['ticks']==original['ticks']
              and replay['event']==original['event'] and replay['stop']==original['stop'])
    record=dict(original=original['ctrl_hash'],replay=replay['ctrl_hash'],identity=same,index=[h,a,b])
    if not same:return dict(physical=1,rows=[],replica=record,paired=False)
    Y=np.zeros((4,3,4,3,8));U=np.zeros((4,3,4));rows=[];matched=True
    for h in range(4):
        for a in range(3):
            base=source['rows'][h*18+a*6]
            with np.load(old_path(i,base))as oldz:before=oldz['command']
            for b in ACTIONS:
                key=f'c{h}a{a}b{b}'
                put(out/'live.json',dict(phase=key,at=now(),completed=len(rows)+1,planned=49))
                v,z,e,r=evaluate(args,source,h,a,b)
                t=v['decision'];event=v['event']
                hist=p.observe(z,e,event,t,v['watch'])
                agree=(t==base['decision'] and event==base['event'] and
                       p.hash_rows(z[:max(0,t),:49])==base['control_to_slot_sha256']and
                       np.array_equal(hist,bank['features'][h,a,0]))
                matched=matched and agree
                ok,u=p.loss(v)
                N=min(len(z),len(before));diff=np.flatnonzero(np.any(z[:N,37:49]!=before[:N],axis=1))
                change=int(diff[0])if len(diff)else -1
                check(change<0 or (v['consumed']>=0 and change>=v['consumed']),'counterfactual changed before commit')
                v.update(field=h,pre=a,post=b,paired_prefix=bool(agree),qualified=ok,utility=u,
                        changed=change,changed_by_slot=bool(change>=t>=0 and change-t<=8),key=key,
                        active_ticks=int((e[:,61]>0).sum()),search_count=int((abs(e[:,192:196])>0).sum()),
                        physical_flags=ACTIONS[b][0],first_difference_ms=(change-event)*2 if change>=0 else None)
                Y[h,a,b-6]=p.milestones(v,z,e,r).reshape(3,8);U[h,a,b-6]=u
                sim.save(out/(key+'.npz'),v,z,e,r)
                rows.append(v)
                if debug:return dict(replica=record,paired=bool(matched),rows=rows)
    # Only added labels are stored. The 6 original labels and the input packets stay at source.
    np.savez_compressed(out/'additional.npz',milestones=Y.astype('f4'),utilities=U)
    return dict(physical=len(rows)+1,rows=rows,replica=record,paired=bool(matched),
            parent=i,source=source['table'],added=sha(out/'additional.npz'))
def bounds(x):
    z=decision_bound.decompose(x)
    z['all_failed']=int((x.max(axis=(2,3))==0).sum())
    z['per_field_all_failed']=(x.max(axis=(2,3))==0).sum(axis=0).tolist()
    z['means']=x.mean((0,1)).tolist()
    return z
def report(groups,root=W):
    ans=dict(matched=sum(v['paired']for v in groups),identity=sum(v['replica']['identity']for v in groups),
         new_physical=sum(v['physical']for v in groups),changed=sum(a['changed']>=0 for v in groups for a in v['rows']),
         changed_before_24=sum(a['changed_by_slot']for v in groups for a in v['rows']),
         permission=False,formal=False)
    if ans['matched']!=40:return ans
    A=[];B=[]
    for v in groups:
        i=v['parent'];fn=root/job(i)/'additional.npz'
        d,x=old(i)
        check(d['table']==v['source']and sha(fn)==v['added'],'bank crosscheck')
        with np.load(fn)as z:B.append(z['utilities'])
        A.append(x['utilities'])
    A=np.array(A);B=np.concatenate((A,np.array(B)),axis=3)
    ans.update(previous=dict(utility=bounds(A),success=bounds((A>0).astype(float))),
               expanded=dict(utility=bounds(B),success=bounds((B>0).astype(float))))
    d=ans['expanded']
    ans['permission']=bool(d['utility']['net_packet']['mean']>=.010 and
                    round(d['success']['net_packet']['mean']*160)>=4)
    return ans
def run(out,row,rev):
    if row['kind']=='summary':data=report([s.get(k)for k in row['needs']]);count=0
    else:
        data=physical(out,row['args'][1]);count=data['physical']
        check(count in (1,49),'new count')
    put(out/'data.json',data)
    return dict(status='measured',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
