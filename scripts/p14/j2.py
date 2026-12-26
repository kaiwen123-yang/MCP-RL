"""Restricted-signal joint physical event tree. No legacy J worker is resumed."""
from .common import *
from . import a2,p,s,s3,s3_fit as fit,o_sim as sim,decision_bound
from .report_round import difference
import numpy as np
from pathlib import Path
LABEL='P14J2'
D=W/LABEL
PREFIX='P04-dev-PX14J2-'
PLAN=ROOT/'experiments/terrain_memory/p14/j2-protocol.json'
REG=PLAN.with_name('j2.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/eventsJ2/j2_trot.so'
OLD=BASE/('MCP-RL-p04-'+CFG['S3'][:12])/'work/p04'
STIM=BASE/('MCP-RL-p04-'+CFG['A2'][:12])/'work/p04'
END=PREFIX+'summary'
IDS=range(16200,16248)
PRE=(0,3,7)
SAMPLES=(1,10,30,80)
def entry(i):return PREFIX+'entry-'+str(i)
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,ram=2.4,disk=1)
    for i in IDS:add(rows,job(i),'control',['tree',i],73,[entry(i)],ram=2,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2.5,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),kernel=sha(LIB),S3=CFG['S3'],A2=CFG['A2'],
                veto=[sha(OLD/s3.network(seed)/'model.npz')for seed in s3.CFG['seeds']])
def verify(t):check(all(t[k]==v for k,v in binding().items()),'J2 seal')
def signed(root,r,key):
    owner,a=verified_job(key);f=root/key/'data.json'
    check(owner==f.parent and a['source']==r and a['digest']==sha(f),'source job')
    return read(f)
def await_inputs(report):
    check(read(OLD/s3.LABEL/'complete.json')['phase']=='complete'and read(STIM/a2.LABEL/'complete.json')['phase']=='complete','S3 & A2')
    check(signed(OLD,CFG['S3'],s3.END)['engineering']['veto']['all_pass'],'S3 check')
    check(signed(STIM,CFG['A2'],a2.END)['eligible']==[3],'A2 normal')
    params()
def priority(r):return (0 if r['kind']=='control' else 1,r['args'][-1])
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    peer=BASE/('MCP-RL-p04-'+CFG['S4'][:12])/'work/p04/P14S4/latest.json'
    return len(active)+len(read(peer).get('active',[]))<int(os.getenv('P14_CPU_WORKERS','15'))
def params():
    models=[]
    for seed in s3.CFG['seeds']:
        k=s3.network(seed);r=signed(OLD,CFG['S3'],k)
        f=OLD/k/'model.npz';check(sha(f)==r['digest'],'load gate')
        models.append(fit.parameters(f,3))
    return s3.params('veto',dict(net=models),'normal')
def design(i,start=16200,count=48):
    check(start<=i<start+count and count%8==0,'assignment')
    j=i-start
    rng=np.random.default_rng(126700+start)
    pick=lambda a,b:a+(b-a)*(rng.permutation(count)[j]+.5)/count
    mu=pick(.095,.235);Y=pick(53.,103.);k=pick(.0014,.0045);b=pick(.006,.020)
    return dict(parent=i,fold=j//8,route=(j//2)%2,width=.36 if j%8<4 else 1.10,
            params=[(.5,1.e4,0.,0.),(mu,1.e4,0.,0.),(.5,Y,b,k),(mu,Y,b,k)])
def setup(i,state,lib=LIB,custom=None):
    d=design(i)if custom is None else custom
    return d,dict(env=sim.environment(lib),parent=i,speed=.9,route=d['route'],start=state,n=3000,horizon=130,**params())
def control(args,j=0,b=0,c=0,**surface):
    selected=[c,2,0]if args['env'][1].moving else [c]
    return sim.run(**args,pre=PRE[j],post=b,policy=selected,**surface)
def location(args):
    first,z,e,r=control(args)
    ev=first['event'];f=first['watch']
    # Geometry is used only to place the surface. All candidate worlds then remain fixed.
    i=ev if ev>=0 and f in (0,1)else min(len(z)-1,1775)
    pos=z[i,0]+e[i,100+3*f]if f in (0,1)else z[i,0]+.28
    return first,float(pos-.070)
def terrain(d,k,origin):
    return dict(terrain=p.FAMILIES[k],length=d['width'],offset=origin-(.68+1.9*.9),map_params=d['params'][k])
def packet(e,r,t,watch,arm):
    # 4 time points at .002, .020, .060, .160 seconds before a command.
    # No current command, true contact channels, terrain indices, free-body translation, elapsed path ID or outcomes.
    if t<max(SAMPLES)or watch not in (0,1):return np.zeros(198,'f4')
    u=e[t-np.array(SAMPLES)]
    vector=np.column_stack((u[:,:8],u[:,112:119],u[:,66:76:3],u[:,78:88:3],
               u[:,168:180],u[:,200:208],u[:,232:235],u[:,244:246]))
    check(vector.shape==(4,48),'sensor history')
    return np.r_[vector.flatten(),r[t-1,:3],watch,(t-arm)*.002,1.].astype('f4')
def sequence(a,tr,e,r):
    arm=int(e[-1,25]);event=a['event'];d=a['decision'];c=int(e[-1,251])
    f=a['watch']
    u=packet(e,r,arm,f,arm)
    v=packet(e,r,d if a['consumed']>=0 else -1,f,arm)
    y=packet(e,r,c,f,arm)
    if c>=0:check(a['consumed']>=0 and c>a['consumed'] and tr[c,74]==1,'second choice time')
    return (arm,event,d,c),(u,v,y)
def physical(out,i,state,sample=False,*,lib=LIB,custom=None):
    spec,args=setup(i,state,lib,custom)
    loc,origin=location(args)
    rows=[];pairs=[];X=np.zeros((4,3,3,2,3,198),'f4')
    Y=np.zeros((4,3,3,2,3,8),'f4');U=np.zeros((4,3,3,2))
    identity=False
    for h in range(4):
        conditions=terrain(spec,h,origin);refs={};old=None
        for a,b,c in np.ndindex(3,3,2):
            name=f'h{h}a{a}b{b}c{c}'
            put(out/'live.json',dict(at=now(),phase=name,completed=len(rows)+1,planned=73))
            d,z,e,r=control(args,a,b,c,**conditions)
            k=h,a,b,c
            if k==(0,0,0,0):
                identity=all(loc[p]==d[p]for p in ('ctrl_hash','stop','ticks','rmse','slip_m'))
                check(identity,'sham versus no strip')
            clocks,features=sequence(d,z,e,r)
            arm,event,t,w=clocks
            old_hash=p.hash_rows(z[:arm,:49])if arm>=0 else None
            if old is None:old=(arm,old_hash)
            check(old==(arm,old_hash),'pre-mask mismatch')
            key=0
            if a or b or c:
                base=(a,b,0)if c else (a,0,0)if b else (0,0,0)
                chosen=refs[base];level=2 if c else 1 if b else 0
                begin=w if c else d['consumed'] if b else event
                z0,seed,anch=chosen
                check(np.array_equal(np.array(features[:level+1]),np.array(seed[:level+1])),'packet changed before decision')
                if begin<0:
                    check(len(z)==len(z0)and np.array_equal(z[:,:49],z0),'void action')
                    shift=None
                else:
                    check(np.array_equal(z[:begin,:49],z0[:begin]) and begin==anch[level],'causal prefix')
                    keep=min(len(z),len(z0))
                    diff=np.flatnonzero((z[:keep,37:49]!=z0[:keep,37:49]).any(1))
                    shift=int(diff[0])-begin if len(diff)else None
                    check(shift is None or shift>=0,'negative delay')
                pairs.append(dict(parent=i,field=h,pre=a,post=b,swing=c,level=level,slot=begin>=0,
                       shift_ms=None if shift is None else shift*2,changed=shift is not None))
            if not c:refs[a,b,c]=z[:,:49].copy(),features,(event,d['consumed'],w)
            d['qualified'],d['utility']=p.loss(d)
            X[k]=np.array(features);U[k]=d['utility'];Y[k]=p.milestones(d,z,e,r).reshape(3,8)
            d.update(key=name,pre=a,post=b,swing=c,field=h,arm_tick=arm,swing_tick=w,slot=d['consumed']>=0,
               swing_slot=w>=0,pre_hash=old_hash,probe_seen=int((e[:,254]>0).sum()),pulse_issued=int((e[:,255]>0).sum()),
               pulse_mean=float(e[event:event+4,255].sum()/4)if event>=0 else 0.,
               first_contact_delta_ms=int(2*(event-d['patch_tick']))if min(event,d['patch_tick'])>=0 else None,
               first_close=int(np.argmax(e[:,29]))if e[:,29].any()else -1)
            extra={}
            if args['env'][1].moving:
                check(not e[-1,186],'J3 moving geometry')
                d.update(rate_error=float(max(e[-1,184],e[-1,188])),extra_sweeps=int(e[-1,190]))
                extra['boundary']=e[:,180:191].astype('f4')
            path=out/(name+'.npz')
            np.savez_compressed(path,**extra,state=z[::5,:37],command=z[:,37:49],stride=5,ref=r[::5],checks=z[:,112:128].astype('f4'),
                   events=z[:,73:88].astype('f4'),clock=e[:,24:35].astype('f4'),loads=e[:,12:16].astype('f4'),
                   estimate=e[:,:12].astype('f4'),patch=e[:,36:61].astype('f4'),history=e[:,240:256].astype('f4'))
            d['trajectory_sha256']=sha(path);rows.append(d)
        if sample:return dict(pairs=pairs,rows=rows,identity=identity)
    check(len(rows)==72 and len(pairs)==68,'tree size')
    prefix=bool(np.array_equal(X[...,0,:],np.broadcast_to(X[0,0,0,0,0],X[...,0,:].shape)))
    np.savez_compressed(out/'tree.npz',X=X,Y=Y,U=U)
    return dict(parent=i,spec=spec,entered=True,locator=loc,x0=origin,rows=rows,pairs=pairs,identity=identity,
           paired_parent=prefix,tree=sha(out/'tree.npz'),physical=73)
def report(groups):
    valid=[d for d in groups if d.get('entered')]
    signature=dict(entered=len(valid),skipped=[d['parent']for d in groups if not d.get('entered')],
        replicas=sum(d['identity']for d in valid),paired=sum(d['paired_parent']for d in valid),formal=False,permitted=False)
    if not valid:return signature
    comparisons=[a for d in valid for a in d['pairs']]
    checks={}
    for k in range(3):
        cmp=[a for a in comparisons if a['level']==k]
        possible=[v for v in cmp if v['slot']]
        checks[str(k)]=dict(candidates=len(cmp),slots=len(possible),changed=sum(v['changed']for v in possible),
            early=sum(v['shift_ms']is not None and v['shift_ms']<=16 for v in possible))
    U=np.array([[v['utility']for v in d['rows']]for d in valid]).reshape(-1,4,3,6)
    success=decision_bound.decompose((U>0.).astype(float))
    value=decision_bound.decompose(U);n=len(valid)*4
    filters=[len(valid)>=42 and signature['paired']==signature['replicas']==len(valid),
             checks['1']['slots']>=.9*checks['1']['candidates'],
             round(success['net_packet']['mean']*n)>=6 or value['net_packet']['mean']>=.015,
             all(checks[str(j)]['slots']>0 and checks[str(j)]['changed']>=.25*checks[str(j)]['slots']for j in (1,2))]
    signature.update(success=success,utility=value,filters=filters,permission_basis='J2 only',permitted=all(filters),counts=checks,
           strict_per_program=(U>0).sum(axis=(0,1)).tolist(),all_failed=(U.max(axis=(2,3))==0).sum(0).tolist())
    return signature
def run(out,row,rev):
    stage,*args=row['args']
    if stage=='entry':
        from .m_run import fresh
        state=fresh(out,args[0]);n=1
        data=dict(parent=args[0],entered=state is not None,state=sha(out/'integration.npz')if state else None)
    elif stage=='tree':
        i=args[0];q=s.get(entry(i))
        if q['entered']:
            f=W/entry(i)/'integration.npz'
            check(q['state']==sha(f),'J2 entry state')
            with np.load(f)as t:state=t['q0'],t['state']
            data=physical(out,i,state);n=73
        else:data=dict(parent=i,entered=False,reason='entry');n=0
    else:
        data=report([s.get(k)for k in row['needs'] if k.startswith(PREFIX+'control-')]);n=0
    put(out/'data.json',data)
    return dict(status='measured'if data.get('entered',True)else 'no_entry',physical=n,positions=row['positions'],digest=sha(out/'data.json'))
