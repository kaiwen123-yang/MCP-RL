"""Corrector study on top of S: pre-command acceleration and causal leg residuals."""
from .common import *
from . import s,o,p,n,n2,o_sim as sim
from pathlib import Path
import numpy as np
LABEL="P14S2"
PREFIX="P04-dev-PX14S2-"
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/s2-protocol.json'
REG=PLAN.with_name('s2.json')
SPEC=read(PLAN)
SCOPE=SPEC['scope']
GPU=False
LIB=ROOT/'work/guardS2/s2_trot.so'
GATE=PREFIX+'gate'
END=PREFIX+'summary'
SW=BASE/('MCP-RL-p04-'+SPEC['S'][:12])/'work/p04'
def job(stage,i,b):return PREFIX+f'control-{stage}-{i}-{b}'
def build():
    rows={}
    for b in (2,1,3):
        for i in range(16320,16328):
            add(rows,job('sensor',i,b),'control',['sensor',i,b],21,ram=1.5,disk=1)
    add(rows,GATE,'report',['gate'],0,list(rows),ram=1,disk=1)
    for i in range(16376,16384):add(rows,job('check',i,0),'control',['check',i,0],14,[GATE],ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),observer=sha(ROOT/'scripts/p14/s2_accel.hpp'),lib=sha(LIB),S=SPEC['S'])
def verify(x):check(all(x[k]==v for k,v in binding().items()),'S2 seal')
def await_inputs(report):
    check(read(SW/s.LABEL/'boundary.json')['source']==SPEC['S'],"S owner")
    for i in range(16376,16384):check(read(n2.NW/n.job('entry',i)/'data.json')['entered'],'confirmation entry')
def priority(r):
    a=r['args'];return ((2,1,3).index(a[2]),a[1])if a[0]=='sensor'else (-1,0)
def group(r):return r['args'][0]
def admit(row,active,tasks,rows):
    if row['args'][0]=='sensor':
        i,b=row['args'][1:]
        if not (PUB/'complete'/(s.job('sensor',i,b)+'.json')).is_file():return False
    if not s.admit(row,active,tasks,rows):return False
    paths=(SW/'P14S',BASE/('MCP-RL-p04-'+SPEC['P3'][:12])/'work/p04/P14P3',BASE/('MCP-RL-p04-'+SPEC['Y'][:12])/'work/p04/P14Y')
    return len(active)+sum(len(read(d/'latest.json').get("active",[]))for d in paths if(d/'latest.json').exists())<12
def parameters(label):
    k=s.parameters('mean')
    gate,thresh,sd,old,w,pair=SPEC['modes'][label]
    k['obs'][3:5]=w,pair
    k['obs']=np.r_[k['obs'],gate,thresh,sd,old]
    return k
def grid(stage,b,tag):
    if stage=='sensor':
        for k in SPEC['modes']:
            for t in range(3):yield k,o.PROTO['speeds'][b-1],t,'hard'
    else:
        for k in ('prior',tag):
            for v in o.PROTO['speeds']:yield k,v,0,'hard'
            for f in ('grip23','grip16','firm','mild'):yield k,.9,0,f
def physical(out,stage,i,b):
    tag=None;prior={}
    if stage=='check':
        g=s.get(GATE)
        if not g['identity']:return dict(arms=[],reason='mismatched S controls')
        tag=g['selected']
    else:
        k=s.job(stage,i,b);folder,res=verified_job(k)
        check(folder==SW/k and res['source']==SPEC['S'] and res['digest']==sha(folder/'data.json'),'S job')
        prior={x['route']:x for x in read(folder/'data.json')['arms']if x['variant']=='mean'}
        check(len(prior)==3,'S baseline')
    rows=list(grid(stage,b,tag));env=sim.environment(LIB);start=sim.inputs(i);arms=[]
    for j,(policy,v,t,field)in enumerate(rows):
        name=f'{policy}_{int(10*v)}_{t}_{field}';put(out/'live.json',dict(at=now(),phase=name,completed=j,planned=len(rows)))
        a,z,e,r=sim.run(env,start,i,v,t,terrain=field,n=3600 if stage=='sensor'or field!='hard'else 6000,
              offset=.018 if (i//2)%2 else -.018,map_params=o.PROTO['media'].get(field),**parameters(policy))
        g=s.audit(a,z,e)
        a.update(variant=policy,stage=stage,key=name,corrected_Fz_rmse=float(np.sqrt(np.mean((e[:,192:196]-e[:,12:16])**2))),
              veto_fraction=float(np.mean(e[:,202]<-SPEC['modes'][policy][1])),
              min_innovation_z=float(e[:,202].min()),lagged=bool(SPEC['modes'][policy][3]))
        if prior and policy=='prior':a['identity']=a['ctrl_hash']==prior[t]['ctrl_hash'] and a['stop']==prior[t]['stop']
        f=out/(name+'.npz')
        np.savez_compressed(f,command=z[:,37:49],state=z[::5,:37],ref=r[::5],stride=5,
                events=z[:,73:88].astype('f4'),lifts=g,checks=z[:,112:128].astype('f4'),
                raw=e[:,119:123].astype('f4'),truth=e[:,12:16].astype('f4'),estimate=e[:,:12].astype('f4'),
                innovation=e[:,192:208].astype('f4'),patch=e[:,36:61].astype('f4'))
        a['trajectory_sha256']=sha(f);arms.append(a)
        print(name,a['success'],a['qualified'],a['stop'],a['unverified_lifts'],flush=True)
    return dict(arms=arms)
def choose(rows):
    d=s.table(rows)
    v=[x['identity']for x in rows if x['variant']=='prior']
    same=len(v)==72 and all(v)
    def rank(tag):
        z=d[tag+'/0.9/hard']
        return -z['success'],-z['qualified'],z['unverified_lifts']/max(1,z['lift_requests']),z['rmse']or 99
    choice=min(SPEC['pick'],key=rank)
    return dict(identity=same,exact=sum(v),selected=choice,panels=d,
           qualified=same and all(d[f'{choice}/{speed}/hard']['qualified']>=22 for speed in (.5,.9)))
def run(out,row,rev):
    stage,*args=row['args']
    nphys=0
    if stage=='gate':d=choose([a for k in row['needs']for a in s.get(k)['arms']])
    elif stage=='summary':
        test=[x for i in range(16376,16384)for x in s.get(job('check',i,0))['arms']]
        d=dict(gate=s.get(GATE),n=len(test),confirmation=s.table(test),formal=False)
    else:
        d=physical(out,stage,*args)
        nphys=len(d['arms'])
        check(nphys in (0,row['positions']),'S2 denominator')
    put(out/'data.json',d)
    return dict(positions=row['positions'],physical=nphys,status='measured' if not d.get('reason')else 'skipped',digest=sha(out/'data.json'))
