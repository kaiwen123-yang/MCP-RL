"""P3. One-bit contact latch at the high-rate plant, with exact P2 lineage."""
import numpy as np
from .common import *
from . import p,p2,n,n2,o,o_sim as sim
LABEL='P14P3'
PREFIX='P04-dev-PX14P3-'
PLAN=ROOT/'experiments/terrain_memory/p14/p3-protocol.json'
REG=PLAN.with_name('p3.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
D=W/LABEL
END=PREFIX+'summary'
P2W=BASE/('MCP-RL-p04-'+CFG['P2'][:12])/'work/p04'
SW=BASE/('MCP-RL-p04-'+CFG['S'][:12])/'work/p04'
LIB=ROOT/'work/pulseP3/p3_trot.so'
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in p.PARENTS:
        add(rows,job(i),'control',['latch',i],74,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),base=sha(p.PLAN),kernel=sha(LIB),O=sha(sim.LIB),
         observer=sha(o.N2W/n2.FIT/'history_2601.npz'),p2=CFG['P2'])
def verify(x):check(all(x[k]==v for k,v in binding().items()),'P3 provenance')
def await_inputs(report):
    q=read(P2W/p2.LABEL/'boundary.json')
    check(q['source']==CFG['P2'] and q['protocol']==report['base'] and q['kernel']==report['O']
          and report['observer']==q['observer'],'same P2 base')
    check(read(P2W/p2.job(p.BEGIN)/'data.json')['old_equal'] is False,'reproduced timing counterexample')
def group(r):return r['kind']
def priority(r):return r['args']
def admit(row,active,tasks,rows):
    if row['kind']=='summary':return not active
    i=row['args'][1]
    if not (PUB/'complete'/(p2.job(i)+'.json')).exists():return False
    peers=sum(len(read(d/'latest.json').get('active',[]))for d in [p.NW/n.LABEL,p.OW/o.LABEL,P2W/p2.LABEL,SW/'P14S']if(d/'latest.json').is_file())
    return len(active)+peers<int(os.getenv('P14_CPU_WORKERS','15'))
def original(i):
    k=p2.job(i)
    root,z=verified_job(k)
    check(root==P2W/k and z['source']==CFG['P2'] and sha(root/'data.json')==z['digest'],'P2 job')
    check(read(PUB/'complete'/(k+'.json'))['source']==CFG['P2'],'P2 publication')
    rec=read(root/'data.json')
    if rec.get('table'):check(sha(root/'table.npz')==rec['table'],'P2 table')
    return root,rec
def physical(out,i):
    root,rec=original(i)
    if not rec['rows']:return dict(spec=rec['spec'],reason=rec['reason'],physical=0,rows=[],reused=0)
    env=sim.environment(LIB);start=sim.inputs(i);s=p.design(i)
    check(rec['spec']==json.loads(json.dumps(s)),'matched design')
    with np.load(root/'table.npz') as f:
        X=f['features'].copy();Y=f['milestones'].copy()
    args=dict(parent=i,speed=.9,route=s['route'],n=3000,obs=sim.observer('history_2601'),sense=0)
    loc,z0,_,_=sim.run(env,start,**args)
    check(loc['ctrl_hash']==rec['locator']['ctrl_hash'],'trajectory-neutral reference')
    t=loc['event'];f=loc['watch'];x0=rec['locator_x']
    count=1;records=[];reuse=0;fields=[];aligned=True;paired=True;replica=False
    for j,cond in enumerate(s['conditions']):
        opts=dict(args,terrain=p.FAMILIES[j],map_params=cond,offset=x0-(.68+1.9*.9),length=s['length'])
        old=rec['rows'][18*j:18*(j+1)]
        neutral=sim.run(env,start,**opts)
        count+=1
        a,z,e,r=neutral
        h=p.observe(z,e,a['event'],a['decision'],a['watch'])
        check(a['ctrl_hash']==old[0]['ctrl_hash'] and a['input_sha']==old[0]['input_sha'],'neutral command invariance')
        if j==0:
            b,zz,ee,_=sim.run(env,start,**opts);count+=1
            replica=bool(np.array_equal(e,ee) and p.same(z,zz,len(z)) and np.array_equal(z[:,117:],zz[:,117:])
                         and len(z)==len(zz)==len(z0) and p.same(z,z0,len(z)))
            put(out/'duplicate.json',dict(duplicate=b,locator=loc,match=replica))
        t0=a['event']
        hit=a['patch_tick']
        clean=t0==t and t0>0 and hit>=0 and abs(hit-t0)<=2 and a['watch']==f and p.same(z0,z,max(0,hit))
        aligned=aligned and clean
        valid=(len(old)==18 and all(v['event']==t0 and v['decision']==a['decision']and v['paired_prefix']for v in old)
            and a['decision']>=0 and np.array_equal(X[j,0,0],h) and
            p.hash_rows(z[:a['decision'],:49])==old[0]['control_to_slot_sha256'])
        fields.append(dict(condition=j,initial_contact=hit,old_event=old[0]['event'],event=t0,
            decision=a['decision'],aligned=bool(clean),reuse=bool(valid),same_ctrl=True))
        if valid:
            for v in old:
                check(sha(root/(v['key']+'.npz'))==v['trajectory_sha256'],'P2 arm identity')
                records.append(dict(v,from_P2=True,aligned=bool(clean)))
            reuse+=18;continue
        for probe in range(3):
            for post in range(6):
                key=f'c{j}a{probe}b{post}'
                put(out/'live.json',dict(phase=key,at=now(),completed=len(records),planned=72,physical=count))
                if not probe and not post:v,zz,ee,rr=neutral
                else:v,zz,ee,rr=sim.run(env,start,**opts,pre=probe,post=post);count+=1
                ev=v['event'];td=v['decision'];obs=p.observe(zz,ee,ev,td,v['watch'])
                if post==0:reference=zz;refh=obs;decision=td
                same=bool(ev==t0 and p.same(z,zz,max(0,ev))and td==decision and p.same(reference,zz,max(0,td))and np.array_equal(obs,refh))
                paired=paired and same
                size=min(len(reference),len(zz))
                delta=np.flatnonzero(np.any(zz[:size,37:49]!=reference[:size,37:49],1))
                change=int(delta[0])if len(delta)else -1
                ok,u=p.loss(v)
                v.update(key=key,field=j,paired_prefix=same,aligned=bool(clean and ev==t0),from_P2=False,
                  changed=change,changed_by_slot=bool(change>=td>=0 and change<=td+12 and v['consumed']>=0),
                  qualified=ok,utility=u,feature_sha256=p.hash_rows(obs),control_to_slot_sha256=p.hash_rows(zz[:max(0,td),:49]))
                X[j,probe,post]=obs;Y[j,probe,post]=p.milestones(v,zz,ee,rr).reshape(3,8)
                sim.save(out/(key+'.npz'),v,zz,ee,rr)
                records.append(v)
    old=np.array_equal(X[:,:,:,:4],np.broadcast_to(X[0,0,0,:4],X[:,:,:,:4].shape))
    check(len(records)==72 and count==6+(72-reuse)//18*17,'P3 counts')
    U=np.array([v['utility']for v in records]).reshape(4,3,6)
    np.savez_compressed(out/'table.npz',features=X,milestones=Y,utilities=U)
    return dict(physical=count,rows=records,spec=s,locator=loc,locator_x=x0,fields=fields,source_P2=sha(root/'data.json'),
                eligible=bool(old and aligned and paired and replica),inputs_aligned=bool(aligned),old_equal=bool(old),
                post_prefix=bool(paired),duplicate=replica,table=sha(out/'table.npz'),reused=reuse)
def run(out,row,rev):
    if row['kind']=='summary':
        data=[p.gather(k) for k in row['needs']]
        ans=p.summary(data)
        ans.update(reused=sum(v['reused']for v in data),new_physical=sum(v['physical']for v in data),replay_checks=sum(1 for v in data if v['rows'])*6,
                   total_positions=len(data)*74,paired_arms=sum(len(v['rows']) for v in data))
        count=0
    else:
        ans=physical(out,row['args'][1]);count=ans['physical']
    put(out/'data.json',ans)
    return dict(status='measured'if not ans.get('reason')else ans['reason'],physical=count,positions=row['positions'],digest=sha(out/'data.json'))
