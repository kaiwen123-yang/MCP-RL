"""Development fork bank for within-contact intervention. Same M plant as O."""
from .common import *
from . import n,n2,o
from pathlib import Path
from statistics import median
from collections import Counter
import hashlib
LABEL="P14P"
PREFIX="P04-dev-PX14P-"
PLAN=ROOT/"experiments/terrain_memory/p14/p-protocol.json"
REG=PLAN.with_name("p.json")
PROTO=read(PLAN)
SCOPE=PROTO['study']
GPU=False
D=W/LABEL
END=PREFIX+'summary'
OW=BASE/('MCP-RL-p04-'+PROTO['O'][:12])/'work/p04'
NW=n2.NW
FAMILIES=['sham','slick','yield','both']
BEGIN=16384
PARENTS=range(BEGIN,BEGIN+40)
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in PARENTS:
        add(rows,job(i),'control',['table',i],74,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),kernel=sha(ROOT/'work/terrainO/o_trot.so'),
        old=sha(ROOT/'work/fast62/m_trot.so'),original_N=PROTO['N'],original_O=PROTO['O'],
        observer=sha(o.N2W/n2.FIT/'history_2601.npz'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'P seal')
def await_inputs(report):
    check(report['kernel']==read(OW/'P14O/boundary.json')['native'] and report['old']==read(n.OLD)['binary'],'O binary')
    z=read(OW/o.GATE/'data.json')
    check(z['pass_identity'] and z['same']==144 and z['sham_contacts']==72,'O equivalence')
    check(read(o.N2W/n2.FIT/'data.json')['models']['history_2601']['sha256']==report['observer'],'N2 observer')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(row,active,tasks,rows):
    if row['kind']=='summary':return not active
    i=row['args'][1]
    if not (PUB/'complete'/(n.job('entry',i)+'.json')).exists():return False
    peers=sum(len(read(d/'latest.json').get('active',[])) for d in (NW/'P14N',OW/'P14O',o.N2W/'P14N2') if (d/'latest.json').is_file())
    return len(active)+peers<int(os.getenv('P14_CPU_WORKERS','15'))
def design(i):
    a=i-BEGIN
    check(0<=a<40,'P assignment')
    # Permuted strata expose strengths in every fold, without repeating instances.
    d=((a*17+7)%40+.5)/40
    mu=.110+.090*d
    w=((a*23+3)%40+.5)/40
    onset=52.+32.*w
    depth=.018-.012*w
    k=.0045-.003*w
    return dict(parent=i,fold=a//8,route=(a//2)%2,length=.135 if (a//4)%2==0 else .315,
                conditions=[(.5,10000.,0.,0.),(mu,10000.,0.,0.),(.5,onset,depth,k),(mu,onset,depth,k)])
def observe(z,e,event,td,watch):
    import numpy as np
    # The last input is from one tick BEFORE the forced action.
    if event<9 or td!=event+4 or len(z)<=td or watch<0:return np.zeros((8,52),'f4')
    idx=event+np.array([-8,-4,-2,-1,0,1,2,3])
    assert idx[-1]==td-1
    kin=e[idx,88:100].reshape(-1,4,3)
    pos=e[idx,100:112].reshape(-1,4,3)
    # Target and diagonal partner ordered first. No absolute translation or ground labels.
    order=np.array([watch,3-watch,1-watch,2+watch])
    q=e[idx,64:76].reshape(-1,4,3)[:,order[:2]].reshape(-1,6)
    dq=e[idx,76:88].reshape(-1,4,3)[:,order[:2]].reshape(-1,6)
    u=z[idx-1,37:49].reshape(-1,4,3)[:,order[:2]].reshape(-1,6)
    r=np.column_stack((e[idx,:4],e[idx,4:8][:,order]/149.17486248,e[idx,112:115],e[idx,115:119],
       q,dq,u-q,kin[:,order].reshape(-1,12),pos[:,order[:2]].reshape(-1,6),np.full(len(idx),float(watch))))
    check(r.shape==(8,52),'state vector')
    return np.round(r,6).astype('f4')
def loss(a):
    ok=bool(a['loaded_success'] and a['rmse']<=.09)
    cost=a['rmse']/.9+a['slip_m']/a['target_m']+4*a['max_yield_m']+.1*abs(a['attainment']-1.)
    return ok,(1./(1.+cost) if ok else 0.)
def milestones(a,z,e,r):
    import numpy as np
    td=a['decision'];rows=[]
    if td<0:td=len(z)
    ids=np.flatnonzero(z[td:,74])+td
    for k in (1,2,4):
        reached=len(ids)>=k
        end=(ids[k-1]+1)if reached else len(z)
        if end<=td:rows.extend([0.]*8);continue
        vx=z[td:end,19]*np.cos(r[td:end,1])+z[td:end,20]*np.sin(r[td:end,1])
        rows.extend([float(reached),(end-td)*.002,np.mean(vx-r[td:end,0]),z[td:end,117].sum(),
            z[td:end,118].sum(),e[end-1,57],z[td:end,2].min(),np.mean(z[td:end,73]>0)])
    return np.array(rows,'f4')
def hash_rows(v):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
def same(a,b,end):
    import numpy as np
    if end<0:return False
    return np.array_equal(a[:end,:49],b[:end,:49])
def physical(out,i):
    import numpy as np
    from . import o_sim as sim
    old=n.job('entry',i)
    s,d=verified_job(old)
    check(s==NW/old and d['source']==PROTO['N'] and d['digest']==sha(s/'data.json'),'N input')
    start=sim.inputs(i)
    spec=design(i)
    if start is None:return dict(spec=spec,reason='no_entry',physical=0,rows=[])
    env=sim.environment()
    obs=sim.observer('history_2601')
    options=dict(parent=i,speed=.9,route=spec['route'],n=3000,obs=obs,sense=0)
    a0,z0,e0,r0=sim.run(env,start,**options)
    f=a0['watch'];t=a0['event']
    if f<0 or t<0:return dict(spec=spec,physical=1,reason='no_scheduled_landing',locator=a0,rows=[])
    x0=float(z0[t,100+f*3]-.055)
    offset=x0-(.68+1.9*.9)
    tracks=[];outcomes=[];rows=[];same_hidden=True;post_verified=True;duplicate=False
    signature=hash_rows(z0[:max(0,t-1),:49])
    sim.save(out/'locator.npz',a0,z0,e0,r0)
    for field,params in enumerate(spec['conditions']):
        neutral=None;earliest=None
        for pre in range(3):
            reference=None
            for post in range(6):
                key=f'c{field}a{pre}b{post}'
                put(out/'live.json',dict(at=now(),phase=key,completed=len(rows)+1,planned=74))
                a,z,e,r=sim.run(env,start,terrain=FAMILIES[field],map_params=params,offset=offset,length=spec['length'],
                                 pre=pre,post=post,**options)
                td=a['decision'];ev=a['event'];watch=a['watch']
                h=observe(z,e,ev,td,watch)
                if pre==0 and post==0:
                    neutral=z;earliest=ev
                before=(ev==earliest and same(neutral,z,max(0,ev)))
                if post==0:
                    reference=z;refh=h;decision=td
                pre_equal=before and td==decision and same(reference,z,max(0,td)) and np.array_equal(h,refh)
                post_verified=post_verified and pre_equal
                count=min(len(reference),len(z))
                changes=np.flatnonzero(np.any(z[:count,37:49]!=reference[:count,37:49],1))
                changed=int(changes[0]) if len(changes) else -1
                first=a['patch_tick']
                clean=ev==t and watch==f and first>=0 and abs(first-ev)<=2 and same(z0,z,max(0,first))
                same_hidden=same_hidden and clean
                ok,u=loss(a)
                a.update(field=field,key=key,paired_prefix=bool(pre_equal),aligned=bool(clean),changed=changed,
                         changed_by_slot=bool(changed>=td>=0 and changed<=td+12 and a['consumed']>=0),
                         qualified=ok,utility=u,feature_sha256=hash_rows(h),
                         control_to_slot_sha256=hash_rows(z[:max(0,td),:49]))
                # Every case keeps the control, state and pre-commit evidence, including failures.
                sim.save(out/(key+'.npz'),a,z,e,r)
                if field==pre==post==0:
                    b,zz,ee,rr=sim.run(env,start,terrain='sham',map_params=params,offset=offset,length=spec['length'],**options)
                    duplicate=bool(same(z,zz,len(z)) and len(z)==len(zz) and np.array_equal(e,ee) and
                                   np.array_equal(z[:,117:],zz[:,117:]) and same(z,z0,len(z)) and len(z)==len(z0))
                    put(out/'duplicate.json',dict(replica=b,base=a0['ctrl_hash'],match=duplicate))
                tracks.append(h);outcomes.append(milestones(a,z,e,r));rows.append(a)
    features=np.array(tracks).reshape(4,3,6,8,52)
    # Old packet copies must be identical for any new-information contrast.
    old_packets=features[:,:,:,:4,:]
    old_equal=bool(np.array_equal(old_packets,np.broadcast_to(old_packets[0,0,0],old_packets.shape)))
    np.savez_compressed(out/'table.npz',features=features,
        milestones=np.array(outcomes).reshape(4,3,6,3,8),utilities=np.array([a['utility']for a in rows]).reshape(4,3,6))
    return dict(spec=spec,locator=a0,locator_x=x0,stamp=signature,physical=len(rows)+2,
        duplicate=duplicate,inputs_aligned=bool(same_hidden),old_equal=old_equal,post_prefix=bool(post_verified),
        eligible=bool(old_equal and same_hidden and duplicate and post_verified),
        table=sha(out/'table.npz'),rows=rows)

def gather(k):
    root,d=verified_job(k)
    check(d['source']==os.environ['P04_SHA'] and root==W/k and d['digest']==sha(root/'data.json'),'P receipt')
    data=read(root/'data.json')
    if data.get("rows"):check(sha(root/'table.npz')==data['table'],'P labels')
    return data
def oracle(utilities):
    # U has axes [parent, field, probe, post]. The blind optimum is fixed within each parent/probe.
    full=utilities.max(3).mean(1)
    blind=utilities.mean(1).max(2)
    return full,blind,full-blind
def summary(alljobs):
    import numpy as np
    rows=[a for x in alljobs for a in x['rows']]
    valid=[x for x in alljobs if x.get('eligible')]
    result=dict(parents=len(alljobs),attempted=sum(z['physical'] for z in alljobs),planned=2960,
         trajectories=len(rows),qualified=sum(r['qualified']for r in rows),
         eligible=[x['spec']['parent']for x in valid],
         status_counts=dict(Counter(x.get('reason')or('verified'if x.get('eligible')else 'misaligned')for x in alljobs)),
         termination=dict(Counter(a['stop']or ('passed' if a['qualified']else 'tracking') for a in rows)),
         unaligned=[x['spec']['parent'] for x in alljobs if not x.get('inputs_aligned')],
         prefix_mismatch=[x['spec']['parent'] for x in alljobs if not x.get('post_prefix')],
         inside_slot=sum(x['changed_by_slot'] for x in rows),
         no_slot=sum(x['consumed']<0 for x in rows),
         permission=False,formal_test=False)
    if not valid:return result
    u=np.array([[r['utility']for r in d['rows']]for d in valid]).reshape(-1,4,3,6)
    for name,y in [('U',u),('qualified',(u>0).astype(float))]:
        full,blind,gap=oracle(y)
        result[name]=dict(full=full.mean(0).tolist(),blind=blind.mean(0).tolist(),value=gap.mean(0).tolist(),
            gain_parents=(gap>1.e-6).sum(0).tolist(),arm_mean=y.mean((0,1)).tolist(),by_surface=y.mean(0).tolist())
    result['permission']=bool(len(valid)>=32 and result['inside_slot']>=320 and
                     max(result['U']['value'])>=.002 and max(result['U']['gain_parents'])>=8)
    return result
def run(out,row,rev):
    if row['kind']=='summary':
        data=summary([gather(k)for k in row['needs']]);count=0
    else:
        data=physical(out,row['args'][1]);count=data['physical']
        check(count in (0,1,74),'P denominator')
    put(out/'data.json',data)
    return dict(status='measured'if not data.get('reason')else data['reason'],
         positions=row['positions'],physical=count,digest=sha(out/'data.json'))
