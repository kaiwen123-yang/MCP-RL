"""S4. Estimate the cost of lengthening the terminal difference and spacing IMU samples."""
from .common import *
from . import p,p5,z,s,x,x2,y,o,o_sim as sim,s3,s3_fit as fit
from .report_round import pair
import numpy as np
LABEL='P14S4'
D=W/LABEL
PREFIX='P04-dev-PX14S4-'
PLAN=ROOT/'experiments/terrain_memory/p14/s4-protocol.json'
REG=PLAN.with_name('s4.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/timingS4/s4_trot.so'
END=PREFIX+'summary'
TRANSFER=['mean','R5','R25','R1','R05']
IDS=[*x2.TEST,*z.PARENTS]
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in IDS:
        n=13 if i in x2.TEST else 45+5*(i<16432)
        add(rows,job(i),'control',['rate',i],n,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(lib=sha(LIB),protocol=sha(PLAN),S3=CFG['S3'],Z=CFG['Z'],S3_grid=sha(s3.REG))
def verify(k):check(all(k[q]==v for q,v in binding().items()),'S4 identity')
def before(i):
    key=s3.job(i);root,r=verified_job(key)
    check(r['source']==CFG['S3'] and r['digest']==sha(root/'data.json') and
              read(PUB/'complete'/(key+'.json'))['source']==CFG['S3'],'S3 receipt')
    prior={}
    for a in read(root/'data.json')['arms']:
        if a['variant']not in ('N','fastN')or a['stage']not in ('normal','stress'):continue
        check(sha(root/(a['key']+'.npz'))==a['trajectory_sha256'],'S3 motion')
        name='R5' if a['variant']=='fastN'else 'mean'
        prior[a['stage'],name]=dict(a,source_job=key,variant=name,borrowed=True)
    check(len(prior)==4,'S3 records')
    return prior
def await_inputs(report):
    check(p5.CFG['z']==CFG['Z'] and read(p5.ZW/'P14Z/complete.json')['phase']=='complete','Z status')
    check(not set(x2.TEST)&set(z.PARENTS),'distinct groups')
    for i in x2.TEST:before(i)
def priority(r):return (r['args'][-1] in z.PARENTS,r['args'])
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    path=BASE/('MCP-RL-p04-'+CFG['A2'][:12])/'work/p04/P14A2/latest.json'
    return len(active)+len(read(path).get('active',[]))<int(os.getenv('P14_CPU_WORKERS','15'))
def settings(arm,phase):
    period,decimate=CFG['rates'][arm]
    a=x.params('Y_S2');a['controller']='both'
    a['obs'][7]=float(period>0);a['obs'][5]=decimate
    a['obs']=np.r_[a['obs'],period]
    if phase=='fifo':a['hold']=1
    return a
def conditions(i):
    route=(i//2)%2
    if i in x2.TEST:
        yield 'normal','hard',.9,route,6000
        yield 'stress','hard',1.2,route,6000
    else:
        check(i in z.PARENTS,'ID')
        for lab in ('stress','fifo'):yield lab,'hard',1.2,route,6000
        for f in CFG['strips']:yield f,f,1.2,route,3600
        if i<16432:yield 'long','hard',1.2,3,30000
def inputs(i):
    if i in z.PARENTS:return p5.inputs(i)
    path,out=fit.source(x2.job('entry',i),'X2')
    check(out['entered'] and sha(path/'integration.npz')==out['state'],'X2 state')
    with np.load(path/'integration.npz')as v:return v['q0'],v['state']
def scenario(env,state,i,case,arm):
    label,f,v,route,n=case
    k=settings(arm,label)
    a,tr,e,ref=sim.run(env,state,i,v,route=route,terrain=f,n=n,length=1.65 if i>=16480 else 1.1,
           offset=.018 if (i//2)%2 else -.018,map_params=o.PROTO['media'].get(f),**k)
    lift=s.audit(a,tr,e)
    a.update(key=label+'_'+arm,variant=arm,utility=p.loss(a)[1],borrowed=False)
    return a,tr,e,ref,lift
def run_rates(out,i):
    base=i in x2.TEST
    state=inputs(i);env=sim.environment(LIB)
    n=13 if base else 45+5*(i<16432)
    count=0;rows=[]
    if base:
        old=before(i);case=list(conditions(i))[1]
        v,*_=scenario(env,state,i,case,'R5')
        check(all(v[k]==old['stress','R5'][k]for k in ('ctrl_hash','stop','ticks','slip_m','qualified')),'S4 fast recovery')
        count+=1
    for case in conditions(i):
        label,f,v,route,ticks=case
        for arm in (list(CFG['rates'])if base else TRANSFER):
            if base and (label,arm)in old:
                a=old[label,arm]
                check((a['speed'],a['route'],a['configured_n'])==(v,route,ticks),'same command')
            else:
                put(out/'live.json',dict(phase=label+'_'+arm,at=now(),completed=count,planned=n))
                a,tr,e,r,lifts=scenario(env,state,i,case,arm)
                path=out/(a['key']+'.npz')
                np.savez_compressed(path,state=tr[::5,:37],stride=5,command=tr[:,37:49],ref=r[::5],
                    checks=tr[:,112:128].astype('f4'),events=tr[:,73:88].astype('f4'),patch=e[:,36:61].astype('f4'),
                    truth=e[:,12:16].astype('f4'),estimate=e[:,:12].astype('f4'),innovation=e[:,224:240].astype('f4'),lifts=lifts)
                a['trajectory_sha256']=sha(path);count+=1
            a.update(scene=label,stage=('X2_'if base else 'Z_')+(label if f=='hard' else 'strip'),period=CFG['rates'][arm][0])
            rows.append(a)
    return dict(arms=rows,physical=count,parent=i,same_source_replica=base)
def summarize(rows):
    out={}
    for title,n in [('X2_normal',24),('X2_stress',24),('Z_stress',24),('Z_fifo',24),('Z_long',8),('Z_strip',168)]:
        data=[a for a in rows if a['stage']==title];t={}
        for arm in (CFG['rates']if title.startswith('X2')else TRANSFER):
            q=[a for a in data if a['variant']==arm];check(len(q)==n,'S4 denominator')
            t[arm]=dict(n=n,motion=sum(a['success']for a in q),strict=sum(a['qualified']for a in q),
              reached=sum(a['patch_tick']>=0 for a in q)if title=='Z_strip'else None,
              joint=sum(a['stop']=='joint_range'for a in q),load_fail=sum(a['unverified_lifts']for a in q),
              lifts=sum(a['lift_requests']for a in q),paired=pair(data,arm,'R5')if arm!='R5'else None)
        out[title]=t
    eligible=[]
    for arm in TRANSFER:
        val=[out[k][arm]['strict']for k in ('X2_stress','Z_stress','Z_long','Z_fifo','Z_strip')]
        if all(v>=t for v,t in zip(val,[20,20,5,18,out['Z_strip']['mean']['strict']])):eligible.append(arm)
    return dict(tables=out,eligible=eligible,formal=False)
def run(out,row,rev):
    if row['kind']=='summary':
        obj=summarize([v for k in row['needs']for v in s.get(k)['arms']]);count=0
    else:
        obj=run_rates(out,row['args'][1]);count=obj['physical'];check(count==row['positions'],'count')
    put(out/'data.json',obj)
    return dict(status='measured',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
