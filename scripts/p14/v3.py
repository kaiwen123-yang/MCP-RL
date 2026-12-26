"""Independent fixed-command checks at .20, .10 and .05 ms around the same J2 contact."""
from .common import *
from . import j2,c2,v2,m_speed
from .report_round import difference
import ctypes as ct
from pathlib import Path
import numpy as np
LABEL='P14V3'
D=W/LABEL
PREFIX='P04-dev-PX14V3-'
PLAN=ROOT/'experiments/terrain_memory/p14/v3-protocol.json'
REG=PLAN.with_name('v3.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/gridV3/v3_grid.so'
OLD=BASE/('MCP-RL-p04-'+CFG['V2'][:12])/'work/p04'
END=PREFIX+'summary'
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in j2.IDS:add(rows,job(i),'control',['grid',i],12,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),lib=sha(LIB),V2=CFG['V2'],boundary=sha(ROOT/'scripts/p14/v2_boundary.hpp'),world=sha(ROOT/'scripts/p14/o_world.hpp'))
def verify(d):check(all(d[k]==v for k,v in binding().items()),'V3 source')
def await_inputs(report):
    old=read(OLD/v2.LABEL/'boundary.json')
    check(old['source']==CFG['V2']and old['boundary']==report['boundary'] and CFG['J2']==old['J2'],'V2 owner')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    st=read(OLD/v2.LABEL/'latest.json')
    if len(active)+len(st.get('active',[]))>=int(os.getenv('P14_CPU_WORKERS','14')):return False
    if r['kind']=='summary':return True
    k=v2.job(r['args'][1])
    return (OLD/v2.LABEL/'accepted'/(k+'.json')).is_file()or (OLD/v2.LABEL/'complete.json').is_file()
def env():
    m,_=m_speed.plant();fn=ct.CDLL(str(LIB)).check_grid
    fn.argtypes=[ct.c_void_p]*4+[ct.c_int]*3+[ct.c_void_p]*3
    fn.restype=ct.c_int
    return m,fn
def run_grid(model,state,cmd,d,h,x0,k,begin,split):
    import mujoco as mj
    m,fn=model
    check(split in (1,2,4)and k in (0,2)and h in (2,3)and cmd.ndim==2 and cmd.shape[1]==12 and 0<begin<len(cmd),'V3 layout')
    check(np.isfinite(cmd).all()and ((cmd>=m.actuator_ctrlrange[:,0])&(cmd<=m.actuator_ctrlrange[:,1])).all(),'command bounds')
    q,j=state;world=mj.MjData(m)
    check(len(j)==mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION),'state size')
    mj.mj_setState(m,world,j,mj.mjtState.mjSTATE_INTEGRATION)
    check(np.array_equal(world.qpos,q[1:20])and np.array_equal(world.qvel,q[20:38]),'input state')
    mj.mj_forward(m,world)
    cfg=np.zeros(20,dtype='f8')
    # Reproduce the exact x0 arithmetic of o_sim.run.
    start=.68+1.9*.9+(x0-(.68+1.9*.9))
    cfg[:6]=[start,start+d['width'],*d['params'][h]]
    cfg[19]=k
    n=len(cmd);u=np.ascontiguousarray(cmd,'f8')
    z=np.zeros((n,48));y=np.zeros((n-begin,10*split,4))
    report=np.zeros(6)
    count=fn(m._address,world._address,cfg.ctypes.data,u.ctypes.data,n,begin,split,z.ctypes.data,y.ctypes.data,report.ctypes.data)
    check(0<count<=n and not report[1] and np.isfinite(z).all()and np.isfinite(y).all(),'grid solve')
    check(mj.get_mjcb_control()is None and m.opt.timestep==.0002,'solver restored')
    return z[:count],y[:max(0,count-begin)],report
def scenario(i,h,model=None):
    model=env()if model is None else model
    state,d,x0,prior=c2.source(i)
    a=prior[h];key=c2.JW/j2.job(i)/(a['key']+'.npz')
    check(sha(key)==a['trajectory_sha256'],'source motion')
    t=a['event'];target=a['watch'];begin=min(t-8,a['patch_tick']-2);n=t+60
    with np.load(key)as q:cmd=q['command'][:n]
    check(len(cmd)==n and 0<begin<=t-2,'prefix')
    rec=j2.signed(OLD,CFG['V2'],v2.job(i))
    result={};identity=None
    for k in (0,2):
        row=next(r for r in rec['arms']if r['field']==h and r['mode']==k and r['forced']==bool(k))
        f=OLD/v2.job(i)/(row['key']+'.npz')
        check(sha(f)==row['trajectory_sha256'],'V2 force data')
        with np.load(f)as raw:
            old=raw['actual'];samples=raw['substeps']
            if k:np.testing.assert_array_equal(raw['command'],cmd[:len(old)])
        for split in (1,2,4):
            trace,micro,r=run_grid(model,state,cmd,d,h,x0,k,begin,split)
            if identity is None:identity=trace[:begin+1,:37].copy()
            check(np.array_equal(identity,trace[:begin+1,:37]),'grid changes the initial state')
            if split==1:
                N=min(len(trace),len(old))
                check(N==n,'V2 closed before the verification horizon')
                np.testing.assert_array_equal(trace[:N,37:41].astype('f4'),old[:N])
                np.testing.assert_array_equal(micro.astype('f4').reshape(-1,40),samples[begin:N])
            result[k,split]=(trace,micro,r)
    return result,t,target,begin,sha(key)
def physical(out,i,fields=(2,3)):
    system=env();rows=[];metrics=[];inputs=[];n=0
    for h in fields:
        put(out/'live.json',dict(at=now(),phase=h,planned=12,completed=n))
        variants,t,w,start,source=scenario(i,h,system);inputs.append(source)
        common=min(len(v[0])-int(v[2][4]!=0)for v in variants.values())
        check(common>t,'no common sample')
        payload={}
        for (k,split),(tr,sub,r)in variants.items():
            name=f'h{h}m{k}s{split}'
            z=tr[t:common];a=variants[k,4][0][t:common]
            instantaneous=z[:,37+w];fine=a[:,37+w]
            avg=z[:,41+w];ref=a[:,41+w]
            last=sub[t-start:common-start,:,w]
            row=dict(parent=i,field=h,mode=k,refinement=split,timestep_ms=.2/split,key=name,
                old_trigger=t,first_new_tick=start,common=len(z),ended=int(r[4]),length=len(tr),matched=split==1,
                command_source=source,max_rate_residual=float(r[0]),valid=bool(r[0]<=1.e-5),
                zero=int((instantaneous<1.).sum()),flips=int(np.count_nonzero(np.diff(instantaneous<1.))),
                substep_zero=float((last<1.).mean()),peak_N=float(last.max()),impulse_Ns=float(.002*avg.sum()),
                last_sink_mm=float(z[-1,45]*1000.),last_height_mm=float(z[-1,2]*1000.),
                error_instant_N=float(np.mean(abs(instantaneous-fine))),error_mean_N=float(np.mean(abs(avg-ref))),
                error_impulse_Ns=float(abs((avg-ref).sum())*.002),
                error_depth_mm=float(abs(z[-1,45]-a[-1,45])*1000.),
                error_height_mm=float(abs(z[-1,2]-a[-1,2])*1000.),
                error_vxy=float(np.linalg.norm(z[-1,19:21]-a[-1,19:21])))
            payload[name+'_trace']=tr[start:];payload[name+'_sub']=sub.astype('f4');rows.append(row);n+=1
        path=out/f'contact{h}.npz'
        np.savez_compressed(path,**payload);metrics.append(sha(path))
    return dict(rows=rows,source=inputs,files=metrics,physical=n,parent=i)
def summarize(rows):
    tables={}
    for mode in (0,2):
        for split in (1,2,4):
            data=sorted([v for v in rows if v['mode']==mode and v['refinement']==split],key=lambda r:(r['parent'],r['field']))
            check(len(data)==96 and len({(r['parent'],r['field'])for r in data})==96,'V3 table')
            metrics={}
            for field in ('zero','flips','peak_N','impulse_Ns','last_sink_mm','error_instant_N','error_mean_N',
                      'error_impulse_Ns','error_depth_mm','error_height_mm','error_vxy','substep_zero'):
                vec=np.array([r[field] for r in data])
                metrics[field]=dict(quantiles=np.quantile(vec,[.1,.5,.9]).tolist(),mean=difference(vec.reshape(-1,2).mean(1)))
            tables[f'{mode}_{split}']=metrics
    return dict(n=len(rows),references=sum(v['matched']for v in rows),rates_valid=sum(v['valid']for v in rows),
           max_residual=max(v['max_rate_residual']for v in rows),early_ends=sum(v['ended']!=0 for v in rows),
           shortest_pair=min(v['common']for v in rows),by_condition=tables,formal=False)
def run(out,row,rev):
    if row['kind']=='summary':
        d=summarize([v for k in row['needs'] for v in j2.s.get(k)['rows']]);n=0
    else:
        d=physical(out,row['args'][1]);n=d['physical'];check(n==12,'grid coverage')
    put(out/'data.json',d)
    return dict(status='measured',physical=n,positions=row['positions'],digest=sha(out/'data.json'))
