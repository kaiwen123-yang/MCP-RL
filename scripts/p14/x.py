"""X: paired mechanical response and current-IMU transfer under the original and restricted sensor contracts."""
from .common import *
from . import s,s2,n,n2,o,p,y,o_sim as sim
from pathlib import Path
import numpy as np
LABEL="P14X"
PREFIX="P04-dev-PX14X-"
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/x-protocol.json'
REG=PLAN.with_name('x.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/combinedX/x_trot.so'
ROOTS=range(16448,16464)
END=PREFIX+'summary'
METHODS=['M_truth','Y_truth','M_S2','Y_S2']
def folder(name):return BASE/('MCP-RL-p04-'+CFG[name][:12])/'work/p04'
def entry(i):return PREFIX+'entry-'+str(i)
def job(stage,i):return PREFIX+'control-'+stage+'-'+str(i)
def build():
    rows={}
    for i in ROOTS:add(rows,entry(i),'entry',['entry',i],1,ram=2.4,disk=1)
    for i in ROOTS:
        for k,num in [('factor',12),('transfer',48),('long',2)]:
            if k=='long' and i>=16456:continue
            add(rows,job(k,i),'control',[k,i],num,[entry(i)],ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),lib=sha(LIB),y=sha(y.REG),s2=sha(s2.REG),code=sha(ROOT/'scripts/p14/o_trot.cpp'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'X seal')
def await_inputs(report):
    check(read(folder('Y')/'P14Y/boundary.json')['source']==CFG['Y'] and read(folder('S2')/'P14S2/boundary.json')['source']==CFG['S2'],'prior identity')
    check(len(set(range(16424,16448))&set(ROOTS))==0,'new bank')
def priority(r):
    a=r['args'];return (dict(factor=0,transfer=1,long=2,entry=3,summary=4)[a[0]],a[1:])
def group(r):return r['args'][0]
def admit(r,active,tasks,rows):
    phase=r['args'][0]
    if phase in ('factor','transfer','long'):
        if not (PUB/'complete'/(y.GATE+'.json')).is_file() or not (PUB/'complete'/(s2.GATE+'.json')).is_file():return False
        if not all(tasks[k].get('assets')for k in r['needs']):return False
    other=0
    for tag in ('Y','S2','S','P3','P2','Z','Q'):
        f=folder(tag)/('P14'+tag)/'latest.json'
        if f.is_file():other+=len(read(f).get('active',[]))
    return len(active)+other<int(os.getenv('P14_CPU_WORKERS','15'))
def params(kind,flags=0):
    truth=kind.endswith('_truth')
    cfg=s2.parameters('prior'if truth else 'strong')
    v=cfg['obs']
    if truth:
        v[10]=1.e8;cfg['sense']=0;cfg['limit']=4.
    elif kind.startswith('b'):
        if not(flags&1):v[9]=0
        if not(flags&2):v[10]=1.e8
        if not(flags&4):v[3:5]=0.
    elif kind=='aged':v[12]=1
    elif kind=='imu':v[6]=.05
    elif kind=='held':cfg['hold']=1
    tag=5 if kind.startswith('Y_')else 0
    cfg['obs']=np.r_[v,tag,y.SPEC['args']]
    return cfg
def rows(stage,i):
    if stage=='factor':
        for a in range(8):yield f'b{a}',a,'hard',.9,6000
        for name in ('aged','imu','held','stress'):yield name,7,'hard',1.2 if name=='stress'else .9,6000
    elif stage=='transfer':
        for k in y.SPEC['worlds']:
            for name in METHODS:yield name,7,k,.9,3600
    else:
        for name in ['M_S2','Y_S2']:yield name,7,'hard',.9,30000
def trial(out,stage,i):
    entry_meta=s.get(entry(i))
    if not entry_meta['entered']:return dict(arms=[],reason='entry')
    data=W/entry(i)/'integration.npz'
    check(sha(data)==entry_meta['state'],'entry digest')
    with np.load(data)as v:start=v['q0'],v['state']
    env=sim.environment(LIB)
    for k,name in [(y.GATE,'Y'),(s2.GATE,'S2')]:
        f,r=verified_job(k)
        check(f==folder(name)/k and r['source']==CFG[name] and r['digest']==sha(f/'data.json'),'signed development choice')
        g=read(f/'data.json')
        if name=='Y':check(g['identity']==16 and g['selected']==5,'Y zero intervention')
        else:check(g['identity'],'S2 zero intervention')
    table=list(rows(stage,i));arms=[]
    route=3 if stage=='long'else ((i-ROOTS.start)//2)%2
    for t,(kind,flags,field,v,count)in enumerate(table):
        name=f'{field}_{kind}'
        put(out/'live.json',dict(at=now(),phase=name,completed=t,planned=len(table)))
        a,z,e,r=sim.run(env,start,i,v,route,terrain=field,n=count,map_params=o.PROTO['media'].get(field),
                         offset=.018 if (i//2)%2 else -.018,**params(kind,flags))
        lifts=s.audit(a,z,e)
        a.update(key=name,variant=kind,stage=stage,flags=flags,selected_y=kind.startswith('Y_'),scene=field,
                 reached_bottom=y.bottom(a),search_ticks=int((abs(e[:,192:196])>1.e-7).any(1).sum()),
                 velocity_trigger=int((e[:,200:204]>.01).any(1).sum()),veto_pct=float(100*np.mean(e[:,234]<-1.45)),
                 correction_age_ticks=int(e[-1,239]!=len(z)-1))
        f=out/(name+'.npz')
        np.savez_compressed(f,state=z[::5,:37],ref=r[::5],stride=5,command=z[:,37:49],
            events=z[:,73:88].astype('f4'),checks=z[:,112:128].astype('f4'),patch=e[:,36:61].astype('f4'),
            estimate=e[:,:12].astype('f4'),truth=e[:,12:16].astype('f4'),innovation=e[:,224:240].astype('f4'),
            response=e[:,192:224].astype('f4'),substep_Fz=e[:,128:168].astype('f4'),lifts=lifts)
        a['trajectory_sha256']=sha(f);arms.append(a)
        print(i,name,a['qualified'],a['stop'],a['unverified_lifts'],flush=True)
    return dict(arms=arms)
def run(out,row,rev):
    stage,*a=row['args'];count=0
    if stage=='entry':
        from .m_run import fresh
        v=fresh(out,a[0]);count=1
        data=dict(parent=a[0],entered=v is not None,state=sha(out/'integration.npz')if v else None)
    elif stage=='summary':
        grouped={k:[] for k in ['factor','transfer','long']}
        missing=[]
        for k in row['needs']:
            if not k.startswith(PREFIX+'control-'):continue
            d=s.get(k)
            if not d['arms']:missing.append(k)
            for r in d['arms']:grouped[r['stage']].append(r)
        data=dict(results={k:s.table(z) for k,z in grouped.items()},missing=missing,
            n={k:len(z)for k,z in grouped.items()},formal=False)
    else:
        data=trial(out,stage,*a);count=len(data['arms'])
        check(count in (0,row['positions']),'partial X')
    put(out/'data.json',data)
    return dict(status='no_entry'if data.get('reason')else 'measured',positions=row['positions'],physical=count,digest=sha(out/'data.json'))
