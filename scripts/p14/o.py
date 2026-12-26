"""O measures distinct material response, raw motion and observer dependence; no policy training."""
from .common import *
from . import n,n2
from pathlib import Path
from collections import Counter
from statistics import median
LABEL='P14O'
PREFIX='P04-dev-PX14O-'
PLAN=ROOT/'experiments/terrain_memory/p14/o-protocol.json'
REG=PLAN.with_name('o.json')
PROTO=read(PLAN)
SCOPE=PROTO['study']
GPU=False
D=W/LABEL
END=PREFIX+'summary'
GATE=PREFIX+'identity'
N2W=BASE/('MCP-RL-p04-'+PROTO['N2'][:12])/'work/p04'
def job(stage,i,b):
    return PREFIX+f'control-{stage}-{i}-{b}'
def build():
    rows={}
    for i in PROTO['parents']:
        add(rows,job('identity',i,0),'control',['identity',i,0],18,ram=1,disk=1)
    add(rows,GATE,'report',['gate'],0,list(rows),ram=.7,disk=1)
    for i in PROTO['parents']:
        for b in range(1,4):
            add(rows,job('surface',i,b),'control',['surface',i,b],36,[GATE],ram=1,disk=1)
            add(rows,job('sensors',i,b),'control',['sensors',i,b],18,[GATE],ram=1,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),native=sha(ROOT/'work/terrainO/o_trot.so'),
        M=sha(ROOT/'work/fast62/m_trot.so'),code=sha(ROOT/'scripts/p14/o_trot.cpp'),
        contact=sha(ROOT/'scripts/p14/o_world.hpp'),N2=PROTO['N2'])
def verify(x):check(all(x[k]==v for k,v in binding().items()),'O provenance')
def await_inputs(report):
    check(report['M']==read(n.OLD)['binary'],'M dependency')
    check(read(N2W/'P14N2/boundary.json')['source']==PROTO['N2'],'N2 owner')
def priority(row):
    a=row['args'];return (dict(identity=0,gate=1,surface=2,sensors=3,summary=4)[a[0]],a[2:] or [],a[1:2])
def group(row):return row['args'][0]
def admit(row,active,tasks,rows):
    if row['args'][0]=='sensors':
        f=PUB/'complete'/(n2.FIT+'.json')
        if not f.is_file():return False
    # Coexist with N and N2. Do not change global W61 parameters.
    peers=0
    for d in [n2.NW/'P14N',N2W/'P14N2']:
        if (d/'latest.json').is_file():
            q=read(d/'latest.json')
            peers+=len(q.get('active',[]))
    return len(active)<max(0,int(os.getenv('P14_CPU_WORKERS','15'))-peers)
def payload(k):
    p,z=verified_job(k)
    check(p==W/k and z['source']==os.environ['P04_SHA'] and sha(p/'data.json')==z['digest'],'O evidence')
    return read(p/'data.json')
def grid(stage,i,b):
    offset=.018 if (i//2)%2 else -.018
    if stage=='identity':
        for v in PROTO['speeds']:
            for t in range(3):
                for cond in ['hard','sham']:yield v,t,cond,dict(terrain=cond,offset=offset)
    elif stage=='surface':
        for t in range(3):
            for k,p in PROTO['media'].items():
                yield PROTO['speeds'][b-1],t,k,dict(terrain=k,map_params=p,offset=offset)
    elif stage=='sensors':
        for t in range(3):
            for k,(s,l,h) in PROTO['sensing'].items():
                yield PROTO['speeds'][b-1],t,k,dict(terrain='hard',sense=s,lag=l,hold=h)
def physical(out,stage,i,b):
    import numpy as np
    from . import o_sim as sim
    obs=None
    if stage!='identity':
        if not payload(GATE)['pass_identity']:return dict(reason='identity failed',arms=[])
    if stage=='sensors':
        root,meta=verified_job(n2.FIT)
        check(root==N2W/n2.FIT and meta['source']==PROTO['N2'] and sha(root/'data.json')==meta['digest'],'observer')
        obs=sim.observer(PROTO['model_key'])
    env=sim.environment();start=sim.inputs(i)
    arms=[];scenes=list(grid(stage,i,b));nsteps=PROTO['ticks']
    for k,(v,t,name,params) in enumerate(scenes):
        key=f'v{int(round(v*10)):02}_t{t}_{name}'
        put(out/'live.json',dict(phase=key,at=now(),planned=len(scenes),completed=k))
        a,z,e,r=sim.run(env,start,i,v,t,n=nsteps,obs=obs if params.get('sense') else None,**params)
        if params.get("sense"):sim.verify_observer(a,z,e,obs)
        a.update(key=key,variant=name)
        if stage=='identity':
            src=sim.FRESH/f'P04-dev-PX14M-control-fresh-{i}'/f'run-v{sim.sim.speeds.index(v)}t{t}'/'rollout.npz'
            with np.load(src) as p:
                a['same_state']=bool(np.array_equal(z[:,:37],p['state'][:nsteps]))
                a['same_command']=bool(np.array_equal(z[:,37:49],p['command'][:nsteps]))
            a['source_trajectory']=sha(src)
        if stage=='surface':
            src=sim.FRESH/f'P04-dev-PX14M-control-fresh-{i}'/f'run-v{sim.sim.speeds.index(v)}t{t}'/'rollout.npz'
            with np.load(src)as p:
                diff=np.flatnonzero((z[:,37:49]!=p['command'][:len(z)]).any(1))
            a['first_change']=int(diff[0]) if len(diff) else -1
            a['clean_prefix']=not len(diff) or (a['patch_tick']>=0 and int(diff[0])>=a['patch_tick'])
        if stage!='identity' or (t==0 and name=='sham'):
            sim.save(out/(key+'.npz'),a,z,e,r)
        arms.append(a)
        print(i,key,a['success'],a['stop'],a['patch_tick'],a['max_yield_m'],a['slip_m'],flush=True)
    return dict(arms=arms,authority=stage)
def summarize(records):
    out={}
    for k,v in sorted(set((r['variant'],r['speed'])for r in records)):
        sub=[r for r in records if r['variant']==k and r['speed']==v]
        ok=[r for r in sub if not r['stop']]
        t=dict(attempts=len(sub),success=sum(a['success'] for a in sub),load_verified=sum(a['loaded_success']for a in sub),
            completion=len(ok),failures=dict(Counter(a['stop'] or ('success' if a['success'] else 'tracking') for a in sub)),
            exposure=sum(a['patch_tick']>=0 for a in sub),sink_events=sum(a['max_yield_m']>0 for a in sub),
            changed=sum(a.get('first_change',-1)>=0 for a in sub),
            early=sum(a.get('clean_prefix') is False for a in sub),decision=sum(a['consumed']>=0 for a in sub),
            mismatched_lifts=sum(a['unverified_lifts'] for a in sub),lifts=sum(a['lift_requests'] for a in sub),
            max_cone_violation_N=max(a['friction_excess_N']for a in sub))
        for col in ['rmse','slip_m','work_J','projection_fraction','vxy_rmse','z_rmse','force_rmse']:
            t['complete_med_'+col]=median(a[col]for a in ok)if ok and col in ok[0]else None
        t['peak_sink_m']=max(a['max_yield_m']for a in sub)
        out[f'{k}/{v}']=t
    return out
def run(out,row,rev):
    stage,*args=row['args']
    count=0
    if stage=='gate':
        x=[r for k in row['needs'] for r in payload(k)['arms']]
        same=sum(a['same_state']and a['same_command']for a in x)
        sham=sum(a['variant']=='sham' and a['patch_tick']>=0 for a in x)
        data=dict(pass_identity=same==144 and sham==72,same=same,sham_contacts=sham,rows=len(x))
    elif stage=='summary':
        x=[r for k in row['needs'] if k!=GATE for r in payload(k)['arms']]
        data=dict(gate=payload(GATE),actual=len(x),groups=summarize(x),formal_holdout=False)
    else:
        data=physical(out,stage,*args)
        count=len(data['arms'])
        check(count in (0,row['positions']),'denominator')
    put(out/'data.json',data)
    return dict(status='skipped' if data.get('reason') else 'measured',
                physical=count,positions=row['positions'],digest=sha(out/'data.json'))
