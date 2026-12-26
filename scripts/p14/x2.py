"""Restricted transfer controller. Hysteresis uses measured motion at loaded feet only."""
from .common import *
from . import x,y,s,s2,p,o,o_sim as sim
import numpy as np
from pathlib import Path
LABEL='P14X2'
PREFIX='P04-dev-PX14X2-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/x2-protocol.json'
REG=PLAN.with_name('x2.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/adaptiveX2/x2_trot.so'
ORIGINAL=BASE/('MCP-RL-p04-'+CFG['X'][:12])/'work/p04'
Z=BASE/('MCP-RL-p04-'+CFG['Z'][:12])/'work/p04/P14Z'
GATE=PREFIX+'gate'
END=PREFIX+'summary'
TEST=range(16464,16488)
def job(stage,i):return PREFIX+stage+'-'+str(i)
def build():
    rows={}
    for i in x.ROOTS:add(rows,job('control-dev',i),'control',['dev',i],98,ram=1.5,disk=1)
    for i in TEST:add(rows,job('entry',i),'entry',['entry',i],1,ram=2.4,disk=1)
    add(rows,GATE,'report',['gate'],0,[job('control-dev',i)for i in x.ROOTS],ram=.8,disk=1)
    for i in TEST:
        for stage,count in [('check',48),('long',3)]:
            if stage=='long'and i>=16472:continue
            add(rows,job('control-'+stage,i),'control',[stage,i],count,[GATE,job('entry',i)],ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(lib=sha(LIB),protocol=sha(PLAN),X=CFG['X'],previous=sha(x.REG),earlier=sha(ROOT/'work/combinedX/x_trot.so'))
def verify(z):check(all(z[k]==v for k,v in binding().items()),'X2 source')
def await_inputs(report):
    check(read(ORIGINAL/'P14X/complete.json')['phase']=='complete','X source')
    check(read(ORIGINAL/'P14X/boundary.json')['lib']==report['earlier'],'X binary')
    check(read(x.folder('S2')/'P04-dev-PX14S2-gate/data.json')['selected']=='strong','strong')
def priority(r):
    a=r['args'];return (dict(dev=0,gate=1,entry=2,check=3,long=4,summary=5)[a[0]],a[1:])
def group(r):return r['args'][0]
def admit(r,active,tasks,rows):
    other=len(read(Z/'latest.json').get('active',[]))
    return len(active)+other<int(os.getenv('P14_CPU_WORKERS','15'))
def original(i):
    k=x.job('transfer',i)
    root,v=verified_job(k)
    check(root==ORIGINAL/k and v['source']==CFG['X'] and sha(root/'data.json')==v['digest'] and
          read(PUB/'complete'/(k+'.json'))['source']==CFG['X'],'X verified control')
    data=read(root/'data.json')
    rows=[]
    for a in data['arms']:
        if a['variant']not in ['M_S2','Y_S2']:continue
        name='base' if a['variant']=='M_S2'else 'Y5'
        check(sha(root/(a['key']+'.npz'))==a['trajectory_sha256'],'X trajectory')
        rows.append(dict(a,variant=name,stage='dev',source_job=k,utility=p.loss(a)[1]))
    check(len(rows)==24,'old conditions')
    return rows
def settings(name):
    flags,threshold=CFG['levels'][name];param=x.params('M_S2')
    param['obs'][13]=flags;param['obs']=np.r_[param['obs'],threshold,.220]
    return param
def scene(env,state,i,field,name,stage):
    offset=.018 if(i//2)%2 else -.018
    route=3 if stage=='long'else 2 if i>=16480 else (i//2)%2
    a,z,e,r=sim.run(env,state,i,.9,route=route,terrain=field,offset=offset,length=1.65 if i>=16480 else 1.1,
            n=30000 if stage=='long' else 3600,map_params=o.PROTO['media'].get(field),**settings(name))
    lift=s.audit(a,z,e)
    enabled=e[:,244]>0
    switches=np.flatnonzero(enabled & ~np.r_[False,enabled[:-1]])
    first=a['patch_tick']
    a.update(stage=stage,variant=name,scene=field,key=field+'_'+name,pressure=bool(i>=16480),
         enabled=float(enabled.mean()),n_switches=len(switches),first_enabled=int(switches[0])if len(switches)else -1,
         enabled_before=float(enabled[:first].mean()) if first>0 else None,integral_peak=float(e[:,240:244].max()),
         reached_bottom=y.bottom(a),utility=p.loss(a)[1])
    return a,z,e,r,lift
def develop(old,env,state,i):
    matched=[]
    for field,name in [('grip16','Y5'),('firm','base')]:
        a,z,e,r,L=scene(env,state,i,field,name,'dev')
        prior=next(v for v in old if v['scene']==field and v['variant']==name)
        matched.append(dict(variant=name,scene=field,source=prior['ctrl_hash'],actual=a['ctrl_hash'],
             matched=bool(prior['ctrl_hash']==a['ctrl_hash']and prior['stop']==a['stop']and prior['slip_m']==a['slip_m'])))
    return matched
def physical(out,stage,i):
    env=sim.environment(LIB);count=0;matched=[];rows=[]
    if stage=='dev':
        path=ORIGINAL/x.entry(i)
        entry=read(path/'data.json')
        data=path/'integration.npz'
        check(sha(data)==entry['state'],'X entry')
        with np.load(data)as d:state=d['q0'],d['state']
        rows=original(i);matched=develop(rows,env,state,i);count=2
        if not all(v['matched']for v in matched):
            return dict(arms=[],identity=matched,physical=2,reason='replay drift')
        labels=[k for k in CFG['levels']if k not in ('base','Y5')]
    else:
        g=s.get(GATE)
        meta=s.get(job('entry',i))
        if not meta['entered']or not g['matched']:return dict(arms=[],physical=0,reason='no input')
        path=W/job('entry',i)/'integration.npz';check(sha(path)==meta['state'],'X2 entry')
        with np.load(path)as d:state=d['q0'],d['state']
        labels=['base','Y5',g['active']]
        if stage!='long':labels.insert(2,g['fixed'])
    fields=['hard']if stage=='long'else y.SPEC['worlds']
    planned=len(fields)*len(labels)+count
    for field in fields:
        for name in labels:
            put(out/'live.json',dict(at=now(),phase=field+'_'+name,completed=count,planned=planned))
            a,z,e,r,L=scene(env,state,i,field,name,stage)
            f=out/(a['key']+'.npz')
            np.savez_compressed(f,command=z[:,37:49],state=z[::5,:37],stride=5,ref=r[::5],events=z[:,73:88].astype('f4'),
                checks=z[:,112:128].astype('f4'),patch=e[:,36:61].astype('f4'),estimate=e[:,:12].astype('f4'),
                feedback=e[:,192:208].astype('f4'),innovation=e[:,224:240].astype('f4'),switched=e[:,240:246].astype('f4'),lifts=L)
            a['trajectory_sha256']=sha(f)
            rows.append(a);count+=1
    return dict(arms=rows,identity=matched,physical=count)
def choose(records):
    num=sum(r['matched']for p in records for r in p['identity'])
    if num!=32:return dict(matched=False,count=num)
    rows=[v for q in records for v in q['arms']]
    tally={}
    for label in CFG['levels']:
        arms=[r for r in rows if r['variant']==label]
        check(len(arms)==192,'development denom')
        tally[label]=dict(qualified=sum(r['qualified']for r in arms),success=sum(r['success']for r in arms),
            anchor=sum(r['qualified'] for r in arms if r['scene']in ['sham','firm','grip32']),
            value=float(sum(r['utility']for r in arms)))
    def rank(k):
        a=tally[k];return a['qualified'],a['success'],a['value']
    def pick(pool):
        good=[k for k in pool if tally[k]['anchor']>=tally['base']['anchor']-1]
        return max(good or pool,key=rank),good
    fixed,yes=pick(['search','shear'])
    active,usable=pick([k for k in CFG['levels']if k not in ['base','search','shear','Y5']])
    return dict(matched=True,count=num,tally=tally,fixed=fixed,active=active,qualified=bool(usable),
              eligible=usable,fixed_eligible=yes)
def run(out,row,rev):
    stage,*args=row['args'];nphys=0
    if stage=='entry':
        from .m_run import fresh
        v=fresh(out,args[0]);nphys=1
        data=dict(entered=v is not None,parent=args[0],state=sha(out/'integration.npz') if v else None)
    elif stage=='gate':data=choose([s.get(k)for k in row['needs']])
    elif stage=='summary':
        arms=[a for k in row['needs']if k.startswith(PREFIX+'control-')and not k.startswith(PREFIX+'control-dev-')for a in s.get(k)['arms']]
        data=dict(gate=s.get(GATE),formal=False,n=len(arms),
           check=s.table([t for t in arms if not t['pressure']and t['stage']=='check']),
           pressure=s.table([t for t in arms if t['pressure']]),long=s.table([t for t in arms if t['stage']=='long']))
    else:
        data=physical(out,stage,*args);nphys=data['physical']
        check(nphys in (0,2,row['positions']),'X2 attempted')
    put(out/'data.json',data)
    return dict(status='measured'if not data.get('reason')else 'skipped',physical=nphys,positions=row['positions'],digest=sha(out/'data.json'))
