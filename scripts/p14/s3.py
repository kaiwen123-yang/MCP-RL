"""Assess event-aligned, learned and analytical support gates on the same Y5 mechanics."""
from .common import *
from . import s3_fit as fit,s,s2,x,x2,y,p,o,o_sim as sim
from .report_round import pair
import numpy as np
LABEL='P14S3'
D=W/LABEL
PREFIX='P04-dev-PX14S3-'
PLAN=ROOT/'experiments/terrain_memory/p14/s3-protocol.json'
REG=PLAN.with_name('s3.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=True
LIB=ROOT/'work/observedS3/s3_trot.so'
GATE=PREFIX+'gate'
END=PREFIX+'summary'
DEV=range(16456,16464)
TEST=x2.TEST
def job(i):return PREFIX+'control-'+str(i)
def network(seed):return PREFIX+'fit-'+str(seed)
def build():
    rows={}
    for seed in CFG['seeds']:add(rows,network(seed),'fit',['fit',seed],0,ram=7,gpu=4096,disk=1)
    deps=list(rows)
    for i in DEV:add(rows,job(i),'control',['calibration',i],88,deps,ram=1.5,disk=1)
    add(rows,GATE,'report',['gate'],0,list(rows),ram=1,disk=1)
    for i in TEST:add(rows,job(i),'control',['check',i],91+5*(i<16472),[GATE,*deps],ram=1.8,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(lib=sha(LIB),protocol=sha(PLAN),source_x=CFG['X'],source_s=CFG['S2'],source_check=CFG['X2'],
                predictor=sha(ROOT/'scripts/p14/s3_fit.py'))
def verify(z):check(all(z[k]==v for k,v in binding().items()),'S3 source')
def await_inputs(report):
    for kind in ('S2','X','X2'):
        stage=fit.path(kind)/('P14'+kind)
        check(read(stage/'boundary.json')['source']==CFG[kind]and read(stage/'complete.json')['phase']=='complete','incomplete input')
    check(not set(TEST)&set(DEV),'no parent reuse')
    check(read(fit.path('Z2')/'P14Z2/latest.json')['physics_positions']==1028,'Z2 finished physics')
def priority(row):return row['args']
def group(row):return row['kind']
def admit(row,active,tasks,rows):
    if row['kind']=='fit':return sum(t['kind']=='fit'for t in active)<3
    return len(active)<int(os.getenv('P14_CPU_WORKERS','15'))
def params(name,models,condition):
    gait,fast,mode,t=CFG['arms'][name]
    opts=x.params('Y_S2')
    opts['controller']=gait
    v=opts['obs'];v[7]=fast
    if mode in (2,3):
        v[3:5]=0.;v[9]=0.;v[10]=1.e8
    if condition=='decimate':v[5]=10
    if condition=='fifo':opts['hold']=1
    parts=[v,np.array([mode,t,3 if mode>=2 else 0])]
    if mode>=2:parts.extend(models['linear'if mode==2 else 'net'])
    opts['obs']=np.ascontiguousarray(np.concatenate(parts),np.float64)
    return opts
def heads():
    files=[]
    for seed in CFG['seeds']:
        key=network(seed);model=W/key/'model.npz';info=s.get(key)
        check(info['seed']==seed and info['digest']==sha(model),'S3 model file')
        files.append(model)
    return {k:[fit.parameters(f,m)for f in files] for k,m in [('linear',2),('net',3)]}
def source(i):
    dev=i in DEV
    tag='X' if dev else 'X2'
    owner=x.entry(i)if dev else x2.job('entry',i)
    base,meta=fit.source(owner,tag)
    check(meta['entered'] and meta['state']==sha(base/'integration.npz'),'S3 original entry')
    with np.load(base/'integration.npz')as q:state=q['q0'],q['state']
    old={}
    keys=[x.job('transfer',i)] if dev else [x2.job('control-check',i)]+([x2.job('control-long',i)]if i<16472 else [])
    for k in keys:
        where,d=fit.source(k,tag)
        for v in d['arms']:
            if v['variant']!=('Y_S2' if dev else 'Y5'):continue
            check(sha(where/(v['key']+'.npz'))==v['trajectory_sha256'],'S3 prior telemetry')
            label='long' if v['stage']=='long'else v['scene']
            old[label]=dict(v,source_job=k,variant='S2',borrowed=True)
    check(len(old)==12+(not dev and i<16472),'S3 reuse')
    return state,old
def settings(i):
    route=(i//2)%2 if i<16480 else 2
    dev=i in DEV
    for field in (['grip16','mild','blend']if dev else y.SPEC['worlds']):
        yield field,field,.9,route,3600
    if dev:
        for v in (.9,1.2):
            for r in (0,1,2):yield 'v'+str(int(10*v))+'r'+str(r),'hard',v,r,3600
    else:
        for n,v in [('slow',.5),('normal',.9),('stress',1.2),('fifo',.9),('decimate',.9)]:
            yield n,'hard',v,(i//2)%2,6000
        if i<16472:yield 'long','hard',.9,3,30000
def simulate(env,state,i,name,models,spec):
    label,field,v,route,ticks=spec
    args=params(name,models,label)
    a,z,e,r=sim.run(env,state,i,v,route,terrain=field,map_params=o.PROTO['media'].get(field),n=ticks,
        length=1.65 if i>=16480 else 1.1,offset=.018 if(i//2)%2 else -.018,**args)
    g=s.audit(a,z,e)
    vld=fit.labels(e[:,12:16])
    if len(g):check(np.array_equal(vld[g[:,0].astype(int)-2,g[:,1].astype(int)],g[:,7]),'support label')
    mode=int(args['obs'][17]);parity=None
    if mode>=2:
        h=fit.inputs(e[:,:12],e[:,224:240])
        sm=fit.reference(h[::11],args['obs'])
        parity=float(np.max(abs(sm-e[2::11,244:246])))
        check(parity<1.e-4,'online inference parity')
        pairid=e[2:,242].astype(int)
        observed=e[2:,244:246][np.arange(len(pairid)),pairid]
        check(np.array_equal(observed>=args['obs'][18],e[2:,246]>0),'decision trace')
    veto=int(((e[:,246]==0)&(e[:,247:251].sum(1)==4)).sum())
    a.update(key=label+'_'+name,variant=name,borrowed=False,net_parity=parity,aux_veto=veto,
             criterion=mode,high_rate=bool(args['obs'][7]),utility=p.loss(a)[1])
    return a,z,e,r,g
def physical(out,i):
    dev=i in DEV;labels=list(CFG['arms'])if dev else s.get(GATE)['advance']
    models=heads();state,old=source(i);env=sim.environment(LIB)
    grid=list(settings(i))
    expected=88 if dev else 91+5*(i<16472)
    rep=[a for a in grid if a[0]in old and a[0]!='long']
    sample=rep[i%len(rep)]
    a,*_=simulate(env,state,i,'S2',models,sample);prior=old[sample[0]]
    check(all(a[k]==prior[k]for k in ('ctrl_hash','ticks','stop','slip_m','qualified')),'S3 replica')
    count=1;rows=[]
    for case in grid:
        condition,field,v,route,ticks=case
        for name in labels:
            if name=='S2'and condition in old:
                row=old[condition].copy()
                check((v,route,ticks)==(row['speed'],row['route'],row['configured_n']),'S3 baseline pairing')
                row['utility']=p.loss(row)[1]
            else:
                put(out/'live.json',dict(phase=condition+'_'+name,at=now(),completed=count,planned=expected))
                row,z,e,r,g=simulate(env,state,i,name,models,case)
                dest=out/(row['key']+'.npz')
                np.savez_compressed(dest,state=z[::5,:37],stride=5,command=z[:,37:49],ref=r[::5],
                     checks=z[:,112:128].astype('f4'),events=z[:,73:88].astype('f4'),patch=e[:,36:61].astype('f4'),
                     truth=e[:,12:16].astype('f4'),estimate=e[:,:12].astype('f4'),innovation=e[:,224:240].astype('f4'),
                     history=e[:,240:251].astype('f4'),lifts=g)
                row['trajectory_sha256']=sha(dest);count+=1
            row.update(scene=condition,condition=condition,stage='dev'if dev else ('wide'if i>=16480 else 'strip')if field!='hard'else condition)
            rows.append(row)
    check(count==expected and len(rows)==len(labels)*len(grid),'S3 denominator')
    return dict(arms=rows,parent=i,physical=count,replica=sample[0],ctrl_hash=a['ctrl_hash'])
def choose(rows):
    stats={}
    for name in CFG['arms']:
        a=[r for r in rows if r['variant']==name]
        check(len(a)==72 and len(set(r['parent']for r in a))==8,'S3 calibration')
        stats[name]=dict(nominal=sum(r['qualified']for r in a if r['speed']==.9),stress=sum(r['qualified']for r in a if r['speed']==1.2),
           failed_lifts=sum(r['unverified_lifts']for r in a),motion=sum(r['success']for r in a))
    def rank(key):
        a=stats[key]
        return a['nominal'],a['stress'],-a['failed_lifts'],a['motion']
    take=['S2','linear','net']+[max(pool,key=rank)for pool in (['N','norm','normN'],['fast','fastN'],['veto','vetoN'])]
    return dict(advance=take,stats=stats,formal=False)
def summary(rows,gate):
    samples={}
    for label,num in [('strip',192),('wide',96),('slow',24),('normal',24),('stress',24),('fifo',24),('decimate',24),('long',8)]:
        allrows=[r for r in rows if r['stage']==label]
        rec={}
        for name in gate['advance']:
            z=[r for r in allrows if r['variant']==name]
            check(len(z)==num,'S3 test counts')
            rec[name]=dict(n=num,qualified=sum(a['qualified']for a in z),motion=sum(a['success']for a in z),
                 lifts=sum(a['lift_requests']for a in z),failed_lifts=sum(a['unverified_lifts']for a in z),
                 joint_stop=sum(a['stop']=='joint_range'for a in z),mean_utility=float(np.mean([a['utility']for a in z])),
                 compare=pair(allrows,name,'S2')if name!='S2' else None)
        samples[label]=rec
    checks={}
    for name in gate['advance']:
        nominal=sum(r['qualified'] for r in rows if r['variant']==name and r['stage']=='normal'and r['parent']<16480)
        tests=[samples['long'][name]['qualified']>=5,nominal>=12]
        tests+=[samples[k][name]['qualified']>=samples[k]['S2']['qualified']for k in ('strip','stress')]
        checks[name]=dict(nominal_first16=nominal,rules=tests,all_pass=all(tests))
    return dict(by_stage=samples,gate=gate,engineering=checks,formal=False)
def run(out,row,rev):
    kind,*args=row['args'];count=0
    if kind=='fit':d=fit.fit(out,args[0])
    elif kind in ('calibration','check'):
        d=physical(out,args[0]);count=d['physical']
    else:
        dev=kind=='gate'
        rows=[a for k in row['needs'] if k.startswith(PREFIX+'control-') and (int(k.split('-')[-1])in DEV)==dev for a in s.get(k)['arms']]
        d=choose(rows)if dev else summary(rows,s.get(GATE))
    put(out/'data.json',d)
    return dict(status='measured',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
