"""P14-O experimental interface, same plant and objective gate as M. No environment IDs in policy."""
from .common import ROOT,BASE,check,read,sha
from . import m_speed as sim
from .n import FRESH,config
import ctypes as ct
import numpy as np,hashlib
from pathlib import Path

LIB=ROOT/'work/terrainO/o_trot.so'
FITROOT=BASE/'MCP-RL-p04-f943ba8fd6ce/work/p04/P04-dev-PX14N2-fit-observer'
ENTRYROOT=BASE/'MCP-RL-p04-503bf5d680bf/work/p04'
EVALROOT=BASE/'MCP-RL-p04-a4438584ae01/work/p04'
TERRAIN={
    'hard':(.5,10000.,0.,0.),
    'sham':(.5,10000.,0.,0.),
    'slick':(.11,10000.,0.,0.),
    'ice':(.055,10000.,0.,0.),
    'yield':(.5,55.,.018,.004),
    'weak':(.5,34.,.032,.007),
    'both':(.11,55.,.018,.004),
    'severe':(.055,34.,.032,.007)}
def inputs(parent):
    if parent in range(16320,16328):
        path=EVALROOT/('P04-dev-PX14M-control-fresh-'+str(parent))
    else:
        path=ENTRYROOT/('P04-dev-PX14N-control-entry-'+str(parent))
        t=read(path/'data.json')
        if not t['entered']:return None
        check(sha(path/'integration.npz')==t['integration'],'N state')
    with np.load(path/'integration.npz')as z:
        return z['q0'],z['state']

def observer(key):
    if not key:return None
    f=FITROOT/(key+'.npz')
    check(sha(f)==read(FITROOT/'data.json')['models'][key]['sha256'],'observer provenance')
    with np.load(f)as x:
        n=len(x['cols'])
        check(x['cols'].min()>=0 and x['cols'].max()<168 and n<=168,'columns')
        check(x['w0'].shape==(96,n)and x['w1'].shape==(64,96)and x['w2'].shape==(8,64),'layers')
        v=np.concatenate([np.array([n])]+[x[name].flatten() for name in
          ('cols','center','spread','mu','scale','w0','b0','w1','b1','w2','b2')])
        check(v.size==1+3*n+16+96*(n+1)+64*97+8*65 and np.isfinite(v).all(),'weights')
        return np.ascontiguousarray(v,np.float64)

def environment(lib=LIB):
    m,_=sim.plant()
    check(m.nsensor>=31 and m.sensor(30).name=='imu_quat' and m.sensor(28).name=='imu_gyro','IMU layout')
    f=ct.CDLL(str(lib)).rollout
    f.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,
                ct.POINTER(ct.c_int),ct.c_void_p,ct.c_void_p,ct.c_void_p]
    f.restype=ct.c_int
    f.restricted_toolkit=Path(lib).name=='p5_trot.so'
    f.toolkit=f.restricted_toolkit or Path(lib).name=='p4_trot.so'
    f.pulse=Path(lib).name=='a2_trot.so'
    f.joint=Path(lib).name in ('z_trot.so','z3_trot.so')
    f.rate=Path(lib).name=='s4_trot.so'
    f.recover=Path(lib).name=='c2_trot.so'
    f.walkway=Path(lib).name=='w2_trot.so'
    if f.walkway:f.argtypes=list(f.argtypes)+[ct.c_void_p]
    f.refined=f.walkway or Path(lib).name=='v5_trot.so'

    f.moving=f.refined or Path(lib).name=='v2_trot.so'
    f.chain=f.moving or f.recover or Path(lib).name=='j2_trot.so'
    f.history=f.chain or Path(lib).name=='s3_trot.so'
    f.adapt=Path(lib).name=='x2_trot.so'
    f.cross=f.rate or f.history or f.restricted_toolkit or f.adapt or Path(lib).name=='x_trot.so'
    f.support=Path(lib).name=='y_trot.so'
    f.correct=Path(lib).name=='s2_trot.so'
    f.inertial=f.cross or f.support or f.correct or Path(lib).name=='s_trot.so'
    return m,f

def run(env,start,parent,speed=.9,route=0,terrain='hard',controller='M',obs=None,sense=0,
        lag=0,hold=0,pre=0,post=0,wait=4,cut=12,limit=4.,arm_after=3.35,horizon=90,retain=8,
        length=1.10,offset=0.,side=0,n=3000,map_params=None,policy=None,walkway=None,material_log=None,commands=None):
    m,f=env
    check((sense==0 or obs is not None)and 0<=sense<=3 and 0<=lag<32 and 0<=hold<32,'observer mode')
    if f.pulse:check(obs is not None and sense==lag==hold==0,'pulse observation')
    check(0<=pre<=(7 if f.chain else 6 if f.pulse else 2) and 0<=post<=5 and wait>=0 and limit>0 and n>=100,'menu')
    q0,state=start
    x0=.68+1.9*speed+offset
    cond=TERRAIN[terrain] if map_params is None else map_params
    x1=x0+length if terrain!='hard' or map_params is not None else x0
    check(0<cond[0]<=(1.2 if f.walkway else .8) and cond[1]>0 and cond[2]>=0 and cond[3]>=0,'physical patch')
    cfg=np.array([x0,x1,*cond,side,sense,lag,hold,pre,post,wait,cut,limit,arm_after,horizon,retain],dtype=np.float64)
    if f.rate:
        check(sense==3 and not lag and obs is not None and obs.shape==(18,),'S4 sensor clock')
        check(obs[17] in (0,1,2,5,10)and obs[5]in (1,obs[17])and obs[7]==int(obs[17]>0),'S4 aligned tail')
    elif f.history:
        check(obs is not None and obs.ndim==1 and obs.size>=20 and sense==3 and not lag,'S3 observation mode')
        mode,threshold,count=obs[17:20]
        check(mode in (0,1,2,3,4)and count==(3 if mode>=2 else 0) and (0<=threshold<=1 or mode==1),'S3 layout')
        check(obs.size==20+int(count)*(96+(98 if mode==2 else 48*49+2*49)),'S3 head length')
        if count:check((obs[20:].reshape(3,-1)[:,48:96]>0).all(),'S3 feature scale')
    elif f.inertial:check(obs is not None and obs.shape==((19 if f.adapt else 17 if f.cross else 13 if f.support or f.correct else 9),),'inertial configuration')
    if obs is not None:
        check(obs.flags.c_contiguous and obs.dtype==np.float64 and np.isfinite(obs).all(),"observer input")
        if f.inertial:check(obs[5] in (1,2,5,10),"IMU subsampling")
        else:
            dim=int(obs[0])
            check(dim in (42,120,168)and obs.size==1+3*dim+16+96*(dim+1)+64*97+8*65,"N2 layout")
    if f.moving:
        check(wait==4 and obs[17]in (0,4) and policy is not None,'V2 clock')
        extra=np.ascontiguousarray(policy,dtype='f8')
        check(extra.ndim==1 and len(extra)>=3 and extra[0]in(0,1) and extra[1] in range(4) and extra[2] in (0,1)
              and len(extra)==3+12*n*int(extra[2]) and np.isfinite(extra).all(),'V2 mode')
        if pre or post or extra[0] or hold:
            check(f.refined and extra[1]==2 and not extra[2] and pre in (0,3,7) and post in (0,1,2)
                  and (not hold or ((hold==1 or (hold==2 and getattr(f,'t9_meta',None) is not None))
                       and pre==post==extra[0]==0)),'joint sensitivity only')
        if extra[2]:
            cmds=extra[3:].reshape(n,12)
            check(((cmds>=m.actuator_ctrlrange[:,0])&(cmds<=m.actuator_ctrlrange[:,1])).all(),'V2 replay bounds')
        cfg=np.r_[cfg,extra]
    elif f.chain:
        check(pre in (0,3,7) and post in (0,1,2) and wait==4 and not hold and obs[17]==4 and
              policy is not None and len(policy)==(2 if f.recover else 1) and policy[0] in (0,1),'J2 layout')
        if f.recover:check(policy[1] in range(8) and pre==post==policy[0]==0,'C2 factor layout')
        cfg=np.r_[cfg,policy]
    elif f.joint:
        check(obs is not None and policy is not None and sense==hold==0 and wait==4,'joint configuration')
        flat=np.asarray(policy,dtype=float)
        check(flat.ndim==1 and flat.size>=8 and int(flat[0])in range(26) and flat[0]==int(flat[0]) and
              flat.size==8+int(flat[0])*(2*104+104*32+32+32*3+3+2*218+218*32+32+32*6+6)
              and int(flat[1])in(-1,0,1,2) and int(flat[2])in range(-1,6) and int(flat[4])in (0,1,2)
              and np.isfinite(flat).all(),'policy layout')
        cfg=np.r_[cfg,flat]
    elif f.toolkit:
        check(obs is not None and policy is not None and len(policy)==5 and sense==(3 if f.restricted_toolkit else 0) and hold==0,'toolkit input')
        check(policy[1] in (0,1,4,5) and np.isfinite(policy).all(),'toolkit policy')
        cfg=np.r_[cfg,np.zeros(8),policy]
    else:check(policy is None,'non-joint kernel')
    e=np.zeros((n,256 if f.joint or f.adapt or f.history else 240 if f.cross else 224 if f.support or f.toolkit else 208 if f.correct else 192 if f.inertial or f.pulse else 128),dtype=np.float64)
    tail=[]
    if f.walkway:
        check(walkway is not None and len(walkway)==5 and np.isfinite(walkway).all(),'coating description')
        spatial,delta,scale,life,strength=walkway
        check(spatial in (0,1)and (not spatial or cond[2]==0==cond[3]) and 0.<cond[0]+delta<=1.2
              and scale>0 and min(life,strength)>=0 and (spatial or not life)and len(cfg)==21,'passive friction')
        cfg=np.ascontiguousarray(np.r_[cfg,walkway],dtype='f8')
        check(material_log is not None and material_log.dtype==np.float64 and material_log.shape==(n,32)
              and material_log.flags.c_contiguous and material_log.flags.writeable and not np.any(material_log),'log')
        tail=[material_log.ctypes.data]
    else:check(walkway is None and material_log is None,'wrong ABI')
    def wrapper(*args):
        return f(*args,cfg.ctypes.data,obs.ctypes.data if obs is not None else None,e.ctypes.data,*tail)
    p=config(controller) if isinstance(controller,str) else controller
    a,z,ref=sim.episode((m,wrapper),q0,p,speed,route,1 if parent%2 else -1,n,state,commands)
    e=e[:len(z)]
    check(np.isfinite(e).all() and e[:,59].max()<1e-10,'effective friction/telemetry')
    check(not np.any(m.geom_priority[[26,39,52,65]]) and np.all(m.geom_friction[[26,39,52,65],0]==.5),'plant not restored')
    def first(mask):return int(np.argmax(mask)) if mask.any() else -1
    load=e[:,12:16];touch=e[:,16:20]
    # Independent load/stance verification at the times the controller actually lifts.
    bw=m.body_mass.sum()*9.81
    ticks=np.flatnonzero(z[:,74])
    verified=0
    for t in ticks:
        ids=np.flatnonzero(z[t,76:80]==0)
        if len(ids)==2 and t>=2 and np.all(load[t-2:t+1,ids]>=.10*bw) and load[t,ids].sum()>=.65*bw:verified+=1
    event,decision,consumed=map(int,e[-1,26:29])
    first_patch=first(e[:,52:56].sum(1)>0)
    watch=int(e[-1,24])
    a.update(terrain=terrain,parent=parent,speed=speed,route=route,arm=controller if isinstance(controller,str) else 'custom',
        sense=sense,lag=lag,hold=hold,pre=pre,post=post,wait=wait,cut=cut,arm_after=arm_after,limit=limit,
        event=event,watch=watch,decision=decision,consumed=consumed,
        actual_load_count=verified,unverified_lifts=int(len(ticks)-verified),
        patch_tick=first_patch,patch_substeps=int(e[:,52:56].sum()),normal_Ns=float(e[:,40:44].sum()),
        tangent_Ns=float(e[:,44:48].sum()),max_yield_m=float(e[:,57].max()),dissipated_J=float(e[:,58].max()),
        mu_error=float(e[:,59].max()),friction_excess_N=float(e[:,56].max()),patch_peak_N=float(e[:,48:52].max()),
        peak_drop_m=float(np.maximum(0,.022-z[:,102:112:3]).max()),
        actual_foot_load_N=float(load.max()),projection_Nms=float(abs(z[:,49:61]-z[:,61:73]).sum()*.002),
        first_unloading=first((z[:,74]==1)&(e[:,26]>=0)),input_sha=hashlib.sha256(state.tobytes()).hexdigest(),
        timing_over_2ms=int((z[:,116]>2000).sum()),configured_n=n)
    if obs is not None:
        x=(e[:,:3]-z[:,19:22])**2
        a.update(vxy_rmse=float(np.sqrt(x[:,:2].sum(1).mean())),z_rmse=float(np.sqrt(((e[:,3]-z[:,2])**2).mean())),
          force_rmse=float(np.sqrt(((e[:,4:8]-load)**2).mean())),contact_disagree=float(np.mean((e[:,4:8]>=limit)!=touch)))
    # Stop and task completion are M criteria; true load is a separate measured endpoint.
    a["loaded_success"]=a["success"] and verified==len(ticks)
    return a,z,e,ref

def save(file,a,z,e,ref,full=False):
    pace=1 if full else 5
    # state/command indexing follows M, before each block of ten substeps.
    np.savez_compressed(file,state=z[::pace,:37],ref=ref[::pace],stride=pace,
        command=z[:,37:49],events=z[:,73:88].astype('f4'),foot_xyz=z[::pace,100:112].astype('f4'),
        checks=z[:,112:128].astype('f4'),observer=e[:,:35].astype('f4'),patch=e[:,36:61].astype('f4'),
        leg=e[:,88:112].astype('f4'),demand=z[::pace,61:73].astype('f4'),requested_torque=z[::pace,49:61].astype('f4'))
    a['trajectory_sha256']=sha(file)

def verify_observer(a,z,e,obs):
    # Independent NumPy replay from recorded state, prior issued command and simulated IMU.
    # The replay includes only the first 30 ms; it cannot change the controller's input.
    from .n_sense import sample
    k=min(len(e),16)
    if k<1:raise ValueError("empty observer replay")
    x=z[:k,:37].copy()
    x[:,3:7]=e[:k,115:119];x[:,22:25]=e[:k,112:115]
    X,_=sample(x,z[:k,37:49],e[:k,12:16],[0,1,3,8])
    n=int(obs[0]);cols=obs[1:1+n].astype(int)
    center,spread=np.split(obs[1+n:1+3*n],2)
    mu,scale=np.split(obs[1+3*n:17+3*n],2)
    h=(X[:,cols]-center)/spread
    b=17+3*n
    for d in (96,64,8):
        p=b+d*h.shape[1]
        h=h@obs[b:p].reshape(d,h.shape[1]).T+obs[p:p+d]
        if d!=8:h=np.maximum(0,h)
        b=p+d
    check(b==len(obs),'observer layout')
    v=(h*scale+mu)[np.maximum(0,np.arange(k)-a['lag'])]
    w,i,j,l=x[:,3:7].T
    yaw=np.arctan2(2*(w*l+i*j),1-2*(j*j+l*l))
    c=np.cos(yaw);s=np.sin(yaw)
    ref=np.column_stack((v[:,0]*c-v[:,1]*s,v[:,0]*s+v[:,1]*c,v[:,2:4],149.17486248*np.maximum(0,v[:,4:])))
    error=float(np.max(np.abs(ref-e[:k,:8])))
    check(error<.02,'observer CPU export mismatch')
    a['observer_parity_max']=error
