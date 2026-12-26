"""Measure causally available normal and signed tangential excitation after allocation."""
from .common import *
from . import p,p3,p4,p5,z,z2,s,o_sim as sim
from .report_round import difference
import numpy as np
LABEL='P14A2'
D=W/LABEL
PREFIX='P04-dev-PX14A2-'
PLAN=ROOT/'experiments/terrain_memory/p14/a2-protocol.json'
REG=PLAN.with_name('a2.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/probeA2/a2_trot.so'
END=PREFIX+'summary'
IDS=[*p.PARENTS,*z.PARENTS]
MODES=(0,2,3,4,5,6)
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in IDS:add(rows,job(i),'control',['probe',i],24,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),kernel=sha(LIB),P3=CFG['P3'],Z2=CFG['Z2'],
                observer=sha(sim.FITROOT/'history_2601.npz'))
def verify(t):check(all(t[k]==v for k,v in binding().items()),'A2 seal')
def await_inputs(report):
    for k in ('P3','Z2'):
        r=BASE/('MCP-RL-p04-'+CFG[k][:12])/'work/p04'/('P14'+k)
        check(read(r/'complete.json')['phase']=='complete','A2 source')
def priority(r):return [(r['args'][-1] if len(r['args'])>1 else 0)%8,r['args']]
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    peer=BASE/('MCP-RL-p04-'+CFG['S3'][:12])/'work/p04/P14S3/latest.json'
    return len(active)+len(read(peer).get('active',[]))<int(os.getenv('P14_CPU_WORKERS','15'))
def inputs(i):
    if i in p.PARENTS:
        src,_=p4.old(i)
        data=src['spec']
        return src['rows'],data['conditions'],data['route'],data['length'],src['locator_x'],sim.inputs(i)
    path,r=verified_job(z2.job(i))
    check(r['source']==CFG['Z2']and sha(path/'data.json')==r['digest'],'Z2 provenance')
    d=p5.original(z.job(i))
    return read(path/'data.json')['rows'],d['spec']['params'],d['spec']['route'],d['spec']['length'],d['x0'],p5.inputs(i)
def make(i):
    previous,conditions,route,width,x0,state=inputs(i)
    env=sim.environment(LIB);obs=sim.observer('history_2601')
    def run(h,mode):
        row,z,e,r=sim.run(env,state,i,.9,route=route,n=3000,terrain=p.FAMILIES[h],pre=mode,post=0,
                 length=width,offset=x0-(.68+1.9*.9),map_params=conditions[h],obs=obs)
        original=None
        if mode in (0,2):
            orig=next(a for a in previous if a['field']==h and a['pre']==mode and a['post']==0)
            check(all(orig[k]==row[k]for k in ('ctrl_hash','event','decision','ticks','stop','rmse','slip_m')),'A2 signed replica')
            original=orig['trajectory_sha256']
        return row,z,e,r,original
    return run
def trial(out,i,short=False):
    run=make(i);rows=[];history=[];replicas=0
    for h in range(4):
        for mode in MODES:
            name=f'c{h}a{mode}';put(out/'live.json',dict(at=now(),phase=name,completed=len(rows),planned=24))
            a,z,e,r,original=run(h,mode)
            t=a['event'];D=a['decision'];w=a['watch']
            check(t>=9 and D==t+4 and len(e)>D and a['consumed']in (-1,D) and w in (0,1),'A2 window')
            if mode==0:
                orig=z.copy();reference=e.copy()
                axis=z[t,100+3*w:102+3*w]-z[t,100+3*(3-w):102+3*(3-w)]
                axis=axis/np.linalg.norm(axis)
                co,si=z[t,3],z[t,6]
                angle=np.arctan2(2*(co*si+z[t,4]*z[t,5]),1-2*(z[t,5]**2+si**2))
                forward=np.array([np.cos(angle),np.sin(angle)])
                clock=(t,w)
            check((t,w)==clock and p.same(z,orig,t)and np.array_equal(z[t,:37],orig[t,:37]),'pre change')
            a['qualified'],a['utility']=p.loss(a)
            if original:replicas+=1
            def probe(v):
                s=v[t:t+3]
                horizontal=s[:,128+2*w:130+2*w].sum(0)/.006
                check(np.linalg.norm(horizontal)<=s[:,44+w].sum()/.006+1.e-7,'signed force projection')
                return np.r_[s[:,40+w].sum()/.006,horizontal]
            base=probe(reference);value=probe(e);delta=value-base
            direction=forward if mode==2 else axis*(1 if mode==5 else -1)
            tangential=float(delta[1:]@direction)
            control=z[t:t+3,37:49]-orig[t:t+3,37:49]
            terrain=e[t:t+3,148:160].reshape(-1,4,3)
            force=z[t:t+3,88:100].reshape(-1,4,3)
            if mode>=3:
                check(np.allclose(force,e[t:t+3,136:148].reshape(-1,4,3)+terrain,atol=1.e-10),'force adjustment')
                check(np.all(force[:,:,2]>=-1.e-8)and np.all(force[:,:,2]<=180.+1.e-8),'vertical bounds')
                check(np.all(np.linalg.norm(force[:,:,:2],axis=2)<=.436448714742928*force[:,:,2]+1.e-7),'nominal friction')
            moment=np.cross(z[t:t+3,100:112].reshape(-1,4,3)-z[t:t+3,None,:3],terrain).sum(1)
            balance=np.linalg.norm(terrain.sum(1),axis=1)
            if mode==4:check(np.max(balance)<1.e-8 and np.max(abs(moment))<1.e-8,'balanced load')
            if mode in (5,6):check(np.max(balance)<1.e-8 and np.max(abs(moment[:,2]))<1.e-8,'horizontal pair')
            target=float(delta[0]) if mode in (0,3,4)else tangential
            def body(tick):return float(np.linalg.norm(z[tick,19:22]-orig[tick,19:22]))
            a.update(key=name,variant=mode,field=h,scene=p.FAMILIES[h],replicated=bool(original),source_file=original,
              enabled_ticks=int(e[t:t+3,161].sum()),nonzero_ticks=int((e[t:t+3,163]>1.e-8).sum()),
              scale_before_servo=float(e[t:t+3,162].mean()),scale_actual=float(e[t:t+3,163].mean()),
              request_normal=float(terrain[:,w,2].mean()),request_shear=float((terrain[:,w,:2]@direction).mean()),
              stimulus_N=target,available_N=(target if a['consumed']>=0 else 0.),delta_normal_N=float(delta[0]),signed_shear_N=tangential,
              tangential_change_N=float(np.linalg.norm(delta[1:])),baseline_normal_N=float(base[0]),
              observed_normal_N=float(value[0]),any_command_change=bool(np.any(control)),delta_command_rad=float(np.abs(control).max()),
              delta_v_decision=body(D),delta_v_last_packet=body(t+3),delta_z_decision=float(z[D,2]-orig[D,2]),
              delta_sink_mm=float((e[t+2,36+w]-reference[t+2,36+w])*1000),
              max_moment_Nm=float(np.linalg.norm(moment,axis=1).max()),max_force_N=float(np.max(balance)))
            history.append(p.observe(z,e,t,D,w))
            rows.append(a)
            # New signed observations for all arms. Avoid a second full legacy trajectory.
            path=out/(name+'.npz')
            payload=dict(interval=e[t-1:D+1,36:61],world_xy=e[t-1:D+1,128:136],requests=e[t-1:D+1,136:164],
                         states=z[t-1:D+1,:37],forces=z[t-1:D+1,88:100],axis=direction,pre_commands=z[t-1:D+1,37:49])
            if not original:payload.update(state=z[::5,:37],command=z[:,37:49],events=z[:,73:88].astype('f4'),
                 ref=r[::5],stride=5,checks=z[:,112:128].astype('f4'),patch=e[:,36:61].astype('f4'))
            np.savez_compressed(path,**payload)
            a['evidence_sha256']=sha(path)
        if short:return rows
    X=np.array(history).reshape(4,6,8,52)
    check(np.array_equal(X[:,:,:4],np.broadcast_to(X[0,0,:4],X[:,:,:4].shape))and replicas==8,'old packet')
    np.savez_compressed(out/'history.npz',features=X)
    return dict(parent=i,arms=rows,physical=len(rows),replicas=replicas,history=sha(out/'history.npz'))
def report(groups):
    tables={};rows=[a for g in groups for a in g['arms']]
    for name,parents in [('P3',p.PARENTS),('Z2',z.PARENTS)]:
        def pick(mode):return sorted((a for a in rows if a['parent']in parents and a['variant']==mode),
                 key=lambda a:(a['parent'],a['field']))
        base=pick(0);check(len(base)==len(parents)*4,'A2 parent')
        table={}
        for mode in MODES:
            r=pick(mode)
            check(len(r)==len(base) and [(t['parent'],t['field'])for t in base]==[(t['parent'],t['field']) for t in r],'group')
            stim=np.array([a['available_N']for a in r]);dv=np.array([a['delta_v_decision']for a in r])
            delta=np.array([int(a['qualified'])-int(b['qualified']) for a,b in zip(r,base)])
            criteria=[np.median(stim)>=2.,np.mean(stim>=1.)>=2/3,delta[::4].sum()>=-1,np.median(dv)<=.03]
            table[str(mode)]=dict(n=len(r),strict=sum(a['qualified']for a in r),motion=sum(a['success']for a in r),
               changed=sum(a['any_command_change']for a in r),nonzero=sum(bool(a['nonzero_ticks'])for a in r),
               expired=sum(a['consumed']<0 for a in r),over_one=int((stim>=1.).sum()),sham_delta=int(delta[::4].sum()),
               velocity_median=float(np.median(dv)),gain=int((delta>0).sum()),lost=int((delta<0).sum()),
               quantiles=np.quantile(stim,[.1,.5,.9]).tolist(),mean=difference(stim.reshape(-1,4).mean(1)),
               paired=difference(delta.reshape(-1,4).mean(1)),checks=list(map(bool,criteria)),passes=bool(all(criteria)))
        tables[name]=table
    return dict(measured=tables,eligible=[mode for mode in MODES[1:]if all(q[str(mode)]['passes']for q in tables.values())],
             physics=len(rows),replicas=sum(a['replicas']for a in groups),formal=False)
def run(out,row,rev):
    if row['kind']=='summary':
        d=report([s.get(k)for k in row['needs']]);count=0
    else:
        d=trial(out,row['args'][1]);count=d['physical']
        check(count==row['positions'],'A2 count')
    put(out/'data.json',d)
    return dict(status='measured',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
