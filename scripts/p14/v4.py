"""Complete the restricted 2 x 2 x 2 factorial without duplicating inert surface runs."""
from .common import *
from . import x,x2,y,o,p,s,s3,s3_fit as fit,j2,v2
from .report_round import pair,difference
import numpy as np
LABEL='P14V4'
D=W/LABEL
PREFIX='P04-dev-PX14V4-'
PLAN=ROOT/'experiments/terrain_memory/p14/v4-protocol.json'
REG=PLAN.with_name('v4.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
END=PREFIX+'summary'
V2=BASE/('MCP-RL-p04-'+CFG['V2'][:12])/'work/p04'
MODES=('base','Y5','guard','both')
WORLDS=y.SPEC['worlds']
WET=WORLDS[6:]
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in x2.TEST:add(rows,job(i),'control',['factorial',i],38,ram=1.8,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(
             protocol=sha(PLAN),lib=sha(v2.LIB),S3=CFG['S3'],X2=CFG['X2'],physical_source=CFG['V2'])
def verify(d):check(all(d[k]==v for k,v in binding().items()),'V4 seal')
def await_inputs(info):
    check(read(V2/v2.LABEL/'boundary.json')['kernel']==info['lib'] and
          read(V2/v2.END/'data.json')['model_check'],'V2 numerical gate')
    check(s3.CFG['X2']==CFG['X2']and j2.CFG['S3']==CFG['S3'],'parents')
    for k in WORLDS:check((k in WET)==bool(o.PROTO['media'].get(k,[0,0,0,0])[2]>0.),'dry vs yielding')
def group(row):return row['kind']
def priority(r):return r['args']
def admit(r,active,tasks,rows):
    other=0
    for k in ('Z3','V3'):
        f=BASE/('MCP-RL-p04-'+CFG[k][:12])/'work/p04'/('P14'+k)/'latest.json'
        other+=len(read(f).get('active',[]))
    return len(active)+other<int(os.getenv('P14_CPU_WORKERS','15'))
def original(i):
    old={}
    for cohort,k,arms in [('X2',x2.job('control-check',i),{'base':'base','Y5':'Y5'}),('S3',s3.job(i),{'veto':'both'})]:
        src=BASE/('MCP-RL-p04-'+CFG[cohort][:12])/'work/p04'
        rec=j2.signed(src,CFG[cohort],k)
        for a in rec['arms']:
            if a['scene']not in WORLDS or a['variant']not in arms:continue
            name=arms[a['variant']]
            f=src/k/(a['key']+'.npz')
            check(sha(f)==a['trajectory_sha256'],'immutable arm')
            old[a['scene'],name]=dict(a,variant=name,borrowed=True,origin=k,model=0,rate_error=0.,
                       stage='primary' if i<16480 else 'wide',utility=p.loss(a)[1])
    check(len(old)==36,'V4 originals')
    k=x2.job('entry',i)
    path,meta=fit.source(k,'X2')
    check(sha(path/'integration.npz')==meta['state'],'X2 entry')
    with np.load(path/'integration.npz')as t:state=t['q0'],t['state']
    return state,old
def setup(i,lib=v2.LIB):
    state,old=original(i);sim=v2.sim
    env=sim.environment(lib)
    guard=j2.params()
    def scene(field,name,mode):
        v=guard.copy()if name in ('guard','both')else s3.params('S2',None,'normal')
        v['obs']=v['obs'].copy();v['obs'][13]=5 if name in ('Y5','both')else 0
        route=2 if i>=16480 else (i//2)%2
        a,z,e,r=sim.run(env,state,i,.9,route=route,n=3600,terrain=field,offset=.018 if(i//2)%2 else -.018,
           length=1.65 if i>=16480 else 1.1,map_params=o.PROTO['media'].get(field),policy=[0,mode,0],**v)
        lift=s.audit(a,z,e)
        check(e[-1,186]==0,'V4 constraint field')
        a.update(variant=name,scene=field,stage='primary'if i<16480 else 'wide',model=mode,
                rate_error=float(max(e[-1,184],e[-1,188])),inner_solves=int(e[-1,185]),utility=p.loss(a)[1])
        return a,z,e,r,lift
    return old,scene
def physical(out,i):
    prior,sim=setup(i)
    arms=[];n=0;checks=[];names=['base','Y5','both']
    for field,mode,name in [(WET[i%6],0,names[i%3]),(WORLDS[i%6],2,names[(i//3)%3])]:
        a,*_=sim(field,name,mode);b=prior[field,name]
        check(all(a[k]==b[k]for k in ('ctrl_hash','ticks','slip_m','stop','qualified','patch_tick')),'V4 sentinel')
        checks.append([field,mode,name,a['ctrl_hash']]);n+=1
    for field in WORLDS:
        for name in MODES:
            base=prior.get((field,name))
            for mode in (0,2):
                if mode==0 and base:
                    a=base
                elif mode==2 and field not in WET:
                    a=dict(base,model=2,borrowed=True,invariant=True)
                else:
                    key=f'{field}_{name}_m{mode}'
                    put(out/'live.json',dict(phase=key,at=now(),completed=n,planned=38))
                    a,z,e,r,lift=sim(field,name,mode)
                    dest=out/(key+'.npz')
                    np.savez_compressed(dest,command=z[:,37:49],state=z[::5,:37],stride=5,ref=r[::5],
                        events=z[:,73:88].astype('f4'),checks=z[:,112:128].astype('f4'),plant=e[:,180:190].astype('f4'),
                        patch=e[:,36:61].astype('f4'),estimate=e[:,:12].astype('f4'),loads=e[:,12:16].astype('f4'),
                        history=e[:,240:256].astype('f4'),lifts=lift)
                    a.update(key=key,trajectory_sha256=sha(dest),borrowed=False)
                    if mode==0:base=a
                    n+=1
                a.update(cohort='yielding'if field in WET else 'dry',saw=bool(a['patch_tick']>=0));arms.append(a)
    return dict(parent=i,arms=arms,replicas=checks,physical=n)
def assess(rows):
    data={}
    for m in (0,2):
        selected=[r for r in rows if r['model']==m]
        summary={}
        for name in MODES:
            q=[a for a in selected if a['variant']==name]
            summary[name]=dict(n=len(q),strict=sum(a['qualified']for a in q),motion=sum(a['success']for a in q),
                   exposed=sum(a['saw']for a in q),strict_exposed=sum(a['saw']and a['qualified']for a in q),
                   joint=sum(a['stop']=='joint_range'for a in q),wrong=sum(a['unverified_lifts']for a in q),
                   lifts=sum(a['lift_requests']for a in q),utility=float(np.mean([a['utility'] for a in q])))
        contrasts={}
        for l,r in [('Y5','base'),('guard','base'),('both','Y5'),('both','guard'),('both','base')]:
            c=pair(selected,l,r)
            left={(v['parent'],v['scene']):v['ctrl_hash']for v in selected if v['variant']==l}
            right={(v['parent'],v['scene']):v['ctrl_hash']for v in selected if v['variant']==r}
            c['different_commands']=sum(left[k]!=right[k]for k in left)
            contrasts[l+'-'+r]=c
        data[str(m)]=dict(summary=summary,contrasts=contrasts)
    grid={(a['parent'],a['scene'],a['model'],a['variant']):int(a['qualified'])for a in rows}
    parents=sorted(set(a['parent']for a in rows));scenes=sorted(set(a['scene']for a in rows))
    check(len(grid)==len(parents)*len(scenes)*8==len(rows),'balanced cells')
    F=np.array([[[[grid[i,h,m,n]for n in MODES]for m in (0,2)]for h in scenes]for i in parents]).mean(1)
    mech=F[:,:,1]-F[:,:,0];guard=F[:,:,2]-F[:,:,0]
    factor=F[:,:,3]-F[:,:,2]-mech
    triple=dict(legacy=difference(factor[:,0]),coupled=difference(factor[:,1]),change=difference(factor[:,1]-factor[:,0]))
    return dict(data=data,mech_change=difference(mech[:,1]-mech[:,0]),guard_change=difference(guard[:,1]-guard[:,0]),
            guard_given_Y5_change=difference((F[:,1,3]-F[:,1,1])-(F[:,0,3]-F[:,0,1])),interaction=triple)
def summarize(groups):
    rows=[a for z in groups for a in z['arms']]
    check(len(rows)==2304 and len({g['parent']for g in groups})==24,'V4 coverage')
    out=dict(identities=sum(len(g['replicas'])for g in groups),max_error=max(a['rate_error']for a in rows),
             unverified=sum(a['rate_error']>1.e-5 for a in rows),formal=False)
    for group in ('primary','wide'):
        for lab in ('all','dry','yielding'):
            out[group+'_'+lab]=assess([r for r in rows if r['stage']==group and (r['cohort']==lab or lab=='all')])
    return out
def run(out,row,rev):
    if row['kind']=='summary':data=summarize([s.get(k)for k in row['needs']]);n=0
    else:
        data=physical(out,row['args'][1]);n=data['physical'];check(n==38 and len(data['arms'])==96,'V4 count')
    put(out/'data.json',data)
    return dict(status='measured',physical=n,positions=row['positions'],digest=sha(out/'data.json'))
