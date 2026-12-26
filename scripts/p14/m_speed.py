"""P14 hard-ground control, native Go2, in-process MuJoCo. No external forces."""
import ctypes as ct
import time,os,json,hashlib
import numpy as np
import mujoco as mj
from .common import ROOT,BASE,read,put,sha,check
from . import j,k
raw=BASE/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12'
xml=raw/'w59-b3-a-original-e30-a01/model/G1-project-go2.xml'
library=ROOT/'work/fast62/m_trot.so'
speeds=(.2,.5,.9,1.2)
defaults=[.16,.045,.294,.048,.25,.04,.0,8.,410.,1100.,.75,.142,5.,360.,.022,60.,.43,2.]
frozen=[0.152,0.024,0.29769322207106064,0.024614516664105853,0.5848693433387082,0.07536243590019821,0.00038384253533083404,13.892930378198198,461.61376475564634,1623.1920273791798,0.6506902821536494,0.1437772566349947,6.603884703893392,287.5352484647426,0.012741005743917093,45.88982770009156,0.436448714742928,2]
labels=['swing_s','overlap_s','z','clearance','lead_velocity','capture','bias','velocity_feedback','height_kp','swing_kp','friction_loss','stance_half_width','position_feedback','angle_kp','transfer_s','stance_damping','friction_plan','load_rule']
def commands(speed,task,bend,n):
    t=np.arange(n)*.002
    def smooth(x):
        a=np.clip(x,0,1)
        return a*a*(3-2*a)
    v=.18+(speed-.18)*smooth(t/3.2)
    if task==2:v-=.60*speed*(smooth((t-5)/2.4)-smooth((t-8)/2.4))
    a=np.clip((t-3)/8,0,1)*np.pi
    heading=bend*.42*np.sin(a)**2 if task==1 else np.zeros(n)
    yaw=bend*.42*np.pi/8*np.sin(2*a) if task==1 else np.zeros(n)
    if task==3:
        # 60 s continuous motion. Alternate direction, speed and braking without stopping the clock.
        phase=np.maximum(0,t-4)
        z=phase%12
        v-=.60*speed*(smooth((z-6)/2.4)-smooth((z-9)/2.4))
        angle=np.clip((z-1)/9,0.,1.)*np.pi
        sign=bend*(-1.)**np.floor(phase/12)
        heading=sign*.42*np.sin(angle)**2
        yaw=sign*.42*np.pi/9*np.sin(2*angle)
    return np.column_stack((v,heading,yaw))
def plant():
    check(sha(xml)=='31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a','plant')
    m=mj.MjModel.from_xml_path(str(xml))
    check(m.body("trunk").id==1 and list(m.actuator_trnid[:,0])==list(range(1,13)),"model layout")
    check(m.nv==18 and m.nu==12 and m.opt.timestep==.0002 and np.all(m.geom_friction[[0,26,39,52,65],0]==.5),'model')
    check(np.all(m.actuator_gainprm[:,0]==60)and np.all(m.actuator_biasprm[:,1:3]==[-60,-5]),'actuator')
    check([m.geom(i).name for i in (26,39,52,65)]==['FL','FR','RL','RR']and m.geom(0).name=='floor','feet')
    run=ct.CDLL(str(library)).run
    run.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.POINTER(ct.c_int)]
    run.restype=ct.c_int
    return m,run

def entry(parent,b=0,t=0):
    p=j.KW/(k.PREFIX+f'control-03-{parent}-{b}-{t}')/'run-stock'
    with np.load(p/'motion.npz')as z:
        return z['physical'][0,:38].copy()

def episode(env,q0,param=frozen,speed=.9,task=0,bend=1,n=6000,initial=None,command_path=None):
    m,run=env
    d=mj.MjData(m);d.time=q0[0];d.qpos[:]=q0[1:20];d.qvel[:]=q0[20:38]
    if initial is not None:
        mj.mj_setState(m,d,initial,mj.mjtState.mjSTATE_INTEGRATION)
        check(np.array_equal(d.qpos,q0[1:20]) and np.array_equal(d.qvel,q0[20:38]) and
              not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied),'physical entry')
    mj.mj_forward(m,d)
    prm=np.ascontiguousarray(param,dtype=np.float64)
    check(prm.shape==(len(defaults),) and prm[-1]==2 and .10<prm[0]<.3 and prm[1]>0 and prm[14]>0 and np.isfinite(prm).all(),'parameters')
    log=np.zeros((n,128),np.float64);rc=ct.c_int()
    ref=commands(speed,task,bend,n) if command_path is None else np.ascontiguousarray(command_path,dtype='f8')
    check(ref.shape==(n,3)and np.isfinite(ref).all()and (ref[:,0]>=0).all()and ref[:,0].sum()>0,'path')
    tic=time.monotonic()
    used=run(m._address,d._address,ref.ctypes.data,n,prm.ctypes.data,log.ctypes.data,ct.byref(rc))
    wall=time.monotonic()-tic
    check(0<used<=n,'trajectory')
    log=log[:used]
    check(np.isfinite(log).all(),'trajectory finite')
    u=log[:,37:49]
    check(np.all(u>=m.actuator_ctrlrange[:,0])and np.all(u<=m.actuator_ctrlrange[:,1]),'input')
    check(log[:,119].max()<=1.0000001,'torque')
    target=ref[:,0].sum()*.002
    dir=np.column_stack((np.cos(ref[:,1]),np.sin(ref[:,1])))
    tar=dir*ref[:,0,None]
    ds=(np.diff(log[:,:2],axis=0,prepend=q0[None,1:3])*dir[:used]).sum(1)
    pos=q0[1:3]+np.cumsum(tar[:used]*.002,axis=0)
    cross=abs(np.sum((log[:,:2]-pos)*np.column_stack((-dir[:used,1],dir[:used,0])),axis=1))
    width=(used-1)//50*50
    if width>=50:
        r=tar[:width].reshape(-1,50,2).mean(1)
        v=np.diff(log[:,:2],axis=0)[:width].reshape(-1,50,2).sum(1)*10
        j0=32 if width>1600 else 0
        attain=float((r[j0:]*v[j0:]).sum()/(r[j0:]**2).sum())
        rmse=float(np.sqrt(((v[j0:]-r[j0:])**2).sum(1).mean()))
    else:attain=0.;rmse=9.
    final=ds[-1000:].sum()/(ref[:used][-1000:,0].sum()*.002)
    passed=rc.value==0 and used==n and ds.sum()>=.90*target and final>=.50 and cross.max()<=.25 and .90<=attain<=1.1
    a=dict(ticks=used,steps=int(log[:,127].sum()),stop=[None,'physical_fall/nonfoot','joint_range','empty_input','invalid_command','integrator_reset'][rc.value],wall_s=wall,
        success=bool(passed),progress_m=float(ds.sum()),ratio=float(ds.sum()/target),target_m=float(target),cross_m=float(cross.max()),
        final_ratio=float(final),attainment=attain,rmse=rmse,slip_m=float(log[:,117].sum()),work_J=float(log[:,118].sum()),
        min_height=float(log[:,2].min()),max_height=float(log[:,2].max()),yaw_rmse=float(np.sqrt((log[:,114]**2).mean())),
        lift_requests=int(log[:,74].sum()),speed_final=float(log[-1,19]),peak_speed=float(np.linalg.norm(log[:,19:21],axis=1).max()),
        max_util=float(log[:,119].max()),sat_ticks=int(sum(log[:,73]>0)),joint_margin=float(log[-1,120]),cmd_margin=float(log[-1,121]),
        latency_us=np.quantile(log[:,116],[.5,.95,.99,1]).tolist(),ctrl_hash=hashlib.sha256(u.tobytes()).hexdigest(),
        warnings=int(sum(d.warning.number)))
    lifts=log[log[:,74]==1]
    a.update(paired_load_ok=int((lifts[:,126]==3).sum()),contact_ticks=np.bincount(log[:,80:84].sum(1).astype(int),minlength=5).tolist())
    ticks=int(log[:,127].sum())
    a['success']=bool(a['success'] and not a['warnings'] and a['lift_requests']>0 and a['paired_load_ok']==a['lift_requests'] and ticks==n*10)
    a['projection_fraction']=a['sat_ticks']/used
    a['max_projection_Nm']=float(np.max(abs(log[:,61:73]-log[:,49:61])))
    a['steady_speed']=float(np.mean(np.sum(log[1600:,19:21]*dir[1600:used],axis=1))) if used>1600 else None
    a['rms_all']=float(np.sqrt(np.mean(np.sum((log[:,19:21]-tar[:used])**2,axis=1))))
    a['measured_liftoff_min_bw']=float(min((row[122:126][row[76:80]==0].sum()/(m.body_mass.sum()*9.81) for row in lifts),default=0))
    return a,log,ref
