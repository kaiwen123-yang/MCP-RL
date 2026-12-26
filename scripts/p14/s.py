"""S: isolate sensor clocks, controls and physical admissibility."""
from .common import *
from . import n,n2,o,p,p2
import os,numpy as np
from statistics import median
from collections import Counter
from pathlib import Path
LABEL='P14S'
PREFIX='P04-dev-PX14S-'
PLAN=ROOT/'experiments/terrain_memory/p14/s-protocol.json'
REG=PLAN.with_name('s.json')
SCOPE=read(PLAN)['scope']
SPEC=read(PLAN)
ARMS=SPEC['development']['arms']
GPU=False
D=W/LABEL
GATE=PREFIX+'gate'
END=PREFIX+'summary'
SLIB=ROOT/'work/proprioS/s_trot.so'
SURFACES=['grip32','grip23','grip16','firm','mild','blend']
def job(phase,i,b):
    return PREFIX+f"control-{phase}-{i}-{b}"
def build():
    rows={}
    for b in (2,1,3):
        for i in range(16320,16328):
            add(rows,job("sensor",i,b),"control",["sensor",i,b],36,ram=1.5,disk=1)
    add(rows,GATE,"report",["gate"],0,list(rows),ram=1,disk=1)
    for i in range(16376,16384):
        add(rows,job('check',i,0),'control',['check',i,0],18,[GATE],ram=1.5,disk=1)
    add(rows,END,"summary",["summary"],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),observer=sha(ROOT/'scripts/p14/s_observer.hpp'),lib=sha(SLIB),
                M=sha(ROOT/'work/fast62/m_trot.so'),O=sha(ROOT/'work/terrainO/o_trot.so'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'S binding')
def await_inputs(report):
    check(report['M']==read(n.OLD)['binary'] and report['O']==read(p.OW/o.LABEL/'boundary.json')['native'],'prior library')
    check(read(p.OW/o.GATE/'data.json')['pass_identity'] and read(n2.NW/n.GATE/'data.json')['selected']=='both','O and N gates')
    for i in range(16376,16384):check(read(n2.NW/n.job('entry',i)/'data.json')['entered'],'confirmed entry')
def priority(r):
    a=r['args']
    return ((2,1,3).index(a[2]),a[1])if a[0]=='sensor'else (-1,0)
def group(r):return r['args'][0]
def admit(row,active,tasks,rows):
    paths=(n2.NW/n.LABEL,o.N2W/n2.LABEL,p.OW/o.LABEL,BASE/('MCP-RL-p04-'+SPEC['source_P2'][:12])/'work/p04/P14P2')
    other=sum(len(read(q/'latest.json').get('active',[])) for q in paths if (q/'latest.json').is_file())
    return len(active)+other<int(os.getenv('P14_CPU_WORKERS','15'))
def get(key):
    pth,z=verified_job(key)
    check(pth==W/key and z['source']==os.environ['P04_SHA'] and z['digest']==sha(pth/'data.json'),'checked S job')
    return read(pth/'data.json')
def parameters(tag,protected=False):
    gait,sense,lag,hold,skip,bias,fast,minleg,pair=ARMS[tag]
    obs=np.array([.045,.055,.1,minleg,pair,skip,bias,fast,0.],np.float64)
    return dict(controller=gait,obs=obs,sense=0 if protected else sense,lag=lag,
                hold=hold,limit=7.)
def audit(a,z,e):
    bw=149.17486248
    ids=np.flatnonzero(z[:,74]==1)
    impulses=e[:,128:168].reshape(-1,10,4)
    avg=impulses.mean(1)
    correct=0;priorok=0;off=0;late=0;both=0;views=[]
    for t in ids:
        keep=np.flatnonzero(z[t,76:80]==0)
        if len(keep)!=2 or t<3:continue
        center=e[t-2:t+1,12:16][:,keep]
        past=avg[t-3:t,keep]
        current=(center.min()>=.1*bw and center[-1].sum()>=.65*bw)
        prior=(past.min()>=.1*bw and past[-1].sum()>=.65*bw)
        correct+=int(current);priorok+=int(prior);off+=int(prior and not current)
        late+=int(current and not prior);both+=int(current and prior)
        views.append([int(t),int(keep[0]),float(center.min()),float(center[-1].sum()),float(past.min()),float(past[-1].sum()),
                      float(e[t,4+keep].sum()),int(current),int(prior)])
    check(a['actual_load_count']==correct,'lift clock')
    rr=lambda v:float(np.sqrt((v**2).mean()))if v.size else None
    actual=e[:,12:16];estimate=e[:,4:8];raw=e[1:,119:123]
    a.update(impulse_pass=priorok,previous_only=off,current_only=late,both_pass=both,
        interval_force_rmse=rr(raw-avg[:-1]),terminal_force_rmse=rr(raw-impulses[:-1,-1]),
        held_to_applied_rmse=rr(actual-impulses[:,0]),integral_force_rmse=rr(estimate[1:]-avg[:-1]),
        true_zero_impulse_present=int(((actual==0)&(avg>25.)).sum()),total_foot_ticks=int(avg.size),
        first_velocity_mae=float(np.linalg.norm(e[0,:3]-z[0,19:22])),
        true_zero_at_grant=sum(q[2]==0. for q in views),
        qualified=bool(a['loaded_success']and a['rmse']<=.10*a['speed']))
    return np.array(views).reshape(-1,9)
def tests(stage,i,b,choice=None):
    if stage=='sensor':
        for t in range(3):
            for k in ARMS:yield k,False,o.PROTO['speeds'][b-1],t,'hard',3600
    else:
        for protected in (False,True):
            for v in o.PROTO['speeds']:yield choice,protected,v,0,'hard',6000
            for k in SURFACES:yield choice,protected,.9,0,k,3600
def physical(out,stage,i,b):
    from . import o_sim as s
    choice=None
    if stage=='check':
        gate=get(GATE)
        if not gate['identity'] or not gate.get('selected'):return dict(reason='no usable S development arm',arms=[])
        choice=gate['selected']
    env=s.environment(SLIB);start=s.inputs(i)
    rows=list(tests(stage,i,b,choice));arms=[]
    for j,(tag,protected,speed,route,field,nsteps)in enumerate(rows):
        key=f'{tag}_{speed}_{route}_{field}_{int(protected)}'
        put(out/'live.json',dict(at=now(),phase=key,completed=j,planned=len(rows)))
        cfg=parameters(tag,protected)
        a,z,e,r=s.run(env,start,i,speed,route,terrain=field,n=nsteps,**cfg,
                    offset=.018 if (i//2)%2 else -.018,map_params=o.PROTO['media'].get(field))
        a.update(variant=tag if not protected else 'truth',key=key,stage=stage)
        lifts=audit(a,z,e)
        if tag=='reference':
            f=n.FRESH/f'P04-dev-PX14M-control-fresh-{i}'/f'run-v{b}t{route}'/'rollout.npz'
            with np.load(f)as v:
                a['reference_identity']=bool(np.array_equal(z[:,:37],v['state'][:nsteps]) and
                                             np.array_equal(z[:,37:49],v['command'][:nsteps]))
        f=out/(key+'.npz')
        np.savez_compressed(f,lifts=lifts,substep_Fz=e[:,128:168].astype('f4'),
            true_Fz=e[:,12:16].astype('f4'),raw_Fz=e[:,119:123].astype('f4'),estimate=e[:,:12].astype('f4'),
            state=z[::5,:37],command=z[:,37:49],ref=r[::5],ticks=z[:,73:84].astype('f4'),
            checks=z[:,112:128].astype('f4'),patch=e[:,36:61].astype('f4'))
        a['trajectory_sha256']=sha(f)
        arms.append(a)
        print(i,key,a['success'],a['loaded_success'],a['stop'],a['unverified_lifts'],a['rmse'],flush=True)
    return dict(arms=arms)
def table(rows):
    d={}
    for a in rows:
        k=f"{a['variant']}/{a['speed']}/{a['terrain']}"
        d.setdefault(k,[]).append(a)
    out={}
    for k,s in d.items():
        m=[a for a in s if a['stop']is None]
        y={n:sum(a[n]for a in s)for n in ('success','loaded_success','qualified','lift_requests','unverified_lifts',
            'impulse_pass','previous_only','current_only','both_pass','true_zero_at_grant','true_zero_impulse_present','total_foot_ticks')}
        y.update(n=len(s),full=len(m),failures=dict(Counter(a['stop']or ('passed'if a['success']else 'tracking') for a in s)))
        y.update({v:median(a[v]for a in m)if m else None for v in ('rmse','slip_m','work_J','projection_Nms','vxy_rmse','z_rmse','force_rmse','interval_force_rmse','terminal_force_rmse','contact_disagree')})
        out[k]=y
    return out
def choose(rows):
    d=table(rows)
    identities=[a['reference_identity']for a in rows if a['variant']=='reference']
    identity=len(identities)==72 and all(identities)
    def rank(tag):
        z=d[tag+'/0.9/hard']
        return -z['success'],-z['loaded_success'],z['unverified_lifts']/max(1,z['lift_requests']),z['rmse'] or 99.
    tag=min(SPEC['pick'],key=rank)
    qualified=identity and all(d[f'{tag}/{v}/hard']['qualified']>=22 and d[f'{tag}/{v}/hard']['rmse']<=.1*v for v in (.5,.9))
    return dict(identity=identity,exact=sum(identities),selected=tag,qualified=qualified,panels=d)
def run(out,row,rev):
    stage,*args=row['args']
    if stage=='gate':data=choose([a for k in row['needs']for a in get(k)['arms']]);nphys=0
    elif stage=='summary':
        records=[a for k in row['needs']if k.startswith(PREFIX+'control-check-')for a in get(k)['arms']]
        data=dict(gate=get(GATE),check=table(records),test_positions=len(records));nphys=0
    else:
        data=physical(out,stage,*args);nphys=len(data['arms'])
        check(nphys in (0,row['positions']),'incomplete S')
    put(out/'data.json',data)
    return dict(status='skipped' if data.get('reason')else 'measured',physical=nphys,positions=row['positions'],digest=sha(out/'data.json'))
