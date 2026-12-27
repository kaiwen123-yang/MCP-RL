"""K5 causal sensor analysis. All ground truth enters after predictions are produced."""
from .common import *
from . import go2_cdr as go,g2,m_speed
from pathlib import Path
import ctypes as ct,hashlib
import numpy as np

LIB=ROOT/'work/measuredK5/k5_readout.so'
OPT=np.array([.045,.055,.1,.04,.075,1.,0.,0.,0.,1.,1.45,.024,0.,5.,.33,90.,.1])
DT=2_000_000


def sample(data,phase=0):
    # Public ROS receipt time. No clock offset learned by fitting Vicon.
    def acceptable(j,v):
        ok=np.isfinite(v).all(1)
        if j==1:ok&=abs(np.linalg.norm(v[:,:4],axis=1)-1)<.05
        check(np.any(ok),'sensor missing')
        return ok
    start=max(a[np.flatnonzero(acceptable(j,v))[0]]for j,(a,v)in enumerate(data))
    end=min(a[-1]for a,v in data)
    clock=np.arange(start+phase,end,DT,dtype='i8')
    observed=[];age=[];repetitions=[];raw=[]
    for j,(t,v) in enumerate(data):
        ok=acceptable(j,v)
        p=np.flatnonzero(ok)
        check(len(p)>2,'valid sensory packet')
        h=np.searchsorted(t[p],clock,side='right')-1
        check(h.min()>=0,'no first measurement')
        idx=p[h]
        check(np.all(t[idx]<=clock),'clock')
        observed.append(v[idx]);age.append((clock-t[idx])*1.e-6)
        repetitions.append(np.r_[False,(v[idx[1:]]==v[idx[:-1]]).all(1)])
        raw.append(int((~ok).sum()))
    joint,imu,foot,gait=observed
    quat=imu[:,[3,0,1,2]]
    quat=quat/np.linalg.norm(quat,axis=1)[:,None]
    x=np.ascontiguousarray(np.c_[joint,quat,imu[:,4:10]],dtype='f8')
    check(x.shape==(len(clock),46),'packet')
    return clock,x,foot,gait[:,5:9],np.stack(age,axis=1),np.stack(repetitions,axis=1),raw


def estimate(x,mode,details=False):
    check(x.dtype==np.float64 and x.flags.c_contiguous and x.ndim==2 and x.shape[1]==46 and np.isfinite(x).all(),'packet format')
    n=len(x)
    model,_=m_speed.plant()
    apply=ct.CDLL(str(LIB)).k5_apply;apply.restype=ct.c_int
    apply.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]+4*[ct.c_void_p]
    y=np.zeros((n,48));z=np.zeros((n,32))
    code=apply(model._address,n,mode,OPT.ctypes.data,x.ctypes.data,y.ctypes.data,z.ctypes.data)
    check(code==0 and np.isfinite(y).all()and np.isfinite(z).all(),'readout '+str(code))
    check(np.all(z[:,28]==1)and np.all(z[:,29]==(mode if mode<4 else 2)),'sampling')
    check(np.array_equal(y[1:,8:11],z[1:,9:12]),'integration')
    return (y,z)if details else y


def weighted(v,w):
    z=w.sum(1)
    h=np.sum(w[:,:,None]*v,axis=1)/np.maximum(1.e-8,z)[:,None]
    if np.any(z<=1.e-8):h[z<=1.e-8]=np.median(v[z<=1.e-8],axis=1)
    return h

PRESSURE=np.array([30.75,29.50,27.75,14.25]) # previously audited L1, fixed for all other recordings


def truth(t,v,query):
    k=np.searchsorted(t,query,side='left')
    ok=(k>0)&(k<len(t))
    hi=np.clip(k,1,len(t)-1);lo=hi-1
    gap=(t[hi]-t[lo])*1e-6
    dist=np.linalg.norm(v[hi,:3]-v[lo,:3],axis=1)
    ok&=(gap>0)&(gap<=25.)&(dist<=80.)
    for idx in [lo,hi]:
        ok&=np.isfinite(v[idx]).all(1)&(np.abs(np.linalg.norm(v[idx,3:7],axis=1)-1.)<.05)
    frac=np.clip((query-t[lo])/np.maximum(1,t[hi]-t[lo]),0.,1.)
    position=(v[lo,:3]+frac[:,None]*(v[hi,:3]-v[lo,:3]))*.001
    return position,ok


def score(clock,vel,reference,window=100):
    # Vicon is used only for constructing valid evaluation windows. Never interpolate an input from the future.
    points,ok=truth(*reference,clock)
    starts=np.arange(500,len(clock)-window,window)
    ends=starts+window
    # Reject gaps anywhere in a complete interval.
    holes=np.r_[0,np.cumsum(~ok)]
    good=(holes[ends+1]-holes[starts])==0
    target=(points[ends,:2]-points[starts,:2])/(window*.002)
    outputs={}
    for name,q in vel.items():
        check(q.shape==(len(clock),3)and np.isfinite(q).all(),'estimate '+name)
        path=np.r_[np.zeros((1,2)),np.cumsum(q[:,:2],axis=0)]
        outputs[name]=(path[ends]-path[starts])/window
    return starts,good,target,outputs

MODES=['right','balance','robust','force_only','velocity_only','highpass']
KINDS=['mean','median','gait','knee','pressure']
HIGH=.002*np.exp(-.002/.020)/(1.-np.exp(-.002/.020))*2.5


def kinematic(x,foot,gait,signals):
    effort=x[:,26:36:3]
    out={}
    for anchor,w in [('pole',signals[:,11:23]),('center',signals[:,23:35])]:
        v=w.reshape(-1,4,3)
        weights=[np.ones_like(foot),None,gait,np.maximum(0.,effort-2.),foot>PRESSURE]
        for name,t in zip(KINDS,weights):
            out[anchor+'_'+name]=weighted(v,t)if t is not None else np.median(v,axis=1)
    out['zero']=np.zeros((len(x),3))
    return out


def normalized_clock(clock,x,foot,gait,phase,case):
    u=x.copy()
    if case=='effort_085':u[:,24:36]*=.85
    elif case=='effort_115':u[:,24:36]*=1.15
    elif case=='effort_delayed':u[1:,24:36]=x[:-1,24:36]
    else:check(case=='as_recorded','scenario')
    baseline=(case=='as_recorded')
    vel={};summary=[]
    for mode,name in enumerate(MODES,1):
        q,log=estimate(u,mode,True)
        v=q[:,:3].copy()
        delta=np.cumsum((log[:,9:12]-log[:,3:6])*.002,axis=0)
        raw=(q[:,3:7]>=15.)
        fz=q[:,3:7].sum(1)
        k=np.flatnonzero(np.abs(v[:,2])>1.)
        row=dict(phase_ns=phase,case=case,method=name,n=len(x),clipped_motors=int(q[:,47].sum()),
             mean_accel=q[1:,8:11].mean(0).tolist(),accel_z_mean=float(q[1:,10].mean()),
             force_sum_mean=float(fz.mean()),force_sum_p95=float(np.quantile(fz,.95)),
             kinematic_active=float(np.mean(q[:,7]>.05)),terminal_v=v[-1].tolist(),
             peak_abs_vz=float(np.max(abs(v[:,2]))),first_abs_vz_above_1_s=(float(k[0])*.002 if len(k)else None),
             max_integrated_delta=float(np.max(np.linalg.norm(delta,axis=1))),
             pressure_proxy_disagreement=float(np.mean(raw!=(foot>PRESSURE))))
        if mode==6:check(row['max_integrated_delta']<=HIGH+1.e-8,'direct high-pass bound')
        if mode in (1,4):check(row['max_integrated_delta']<1.e-9,'raw integration')
        if mode==1:
            right=q[:,3:7].copy();rawacc=q[:,8:11].copy()
            if baseline:
                vel.update(kinematic(u,foot,gait,q))
                vel['integral']=np.cumsum(rawacc,axis=0)*.002
        if mode==2:
            full=q[:,3:7].copy();balacc=q[:,8:11].copy()
        if mode in (4,6):check(np.array_equal(q[:,3:7],full),'shared balanced force input')
        if mode==4:check(np.array_equal(q[:,8:11],rawacc),'raw acceleration')
        if mode==5:
            check(np.array_equal(q[:,3:7],right),'shared right force input')
            check(np.array_equal(q[:,8:11],balacc),'shared integrated acceleration')
        if baseline and mode in (1,2):
            vel['leg_'+name]=weighted(q[:,11:23].reshape(-1,4,3),np.clip(q[:,3:7]-15.,0.,120.))
        vel[name]=v
        summary.append(row)
        del q,log
    return vel,summary


def headings(q):
    # Input xyzw. Yaw is used by a secondary metric in each sensor's own start frame.
    x,y,z,w=q.T
    return np.arctan2(2*(w*z+x*y),1-2*(z*z+y*y))


def rotate(v,yaw):
    c=np.cos(yaw);s=np.sin(yaw)
    return np.column_stack([c*v[:,0]+s*v[:,1],-s*v[:,0]+c*v[:,1]])


def outcomes(clock,x,vel,reference,win,case,phase):
    starts,ok,target,pred=score(clock,vel,reference,win)
    ends=starts+win
    check(ok.sum()>0,'no Vicon targets')
    vclock,vs=reference
    idx,dist=go.nearest(vclock,clock[starts])
    # Marker heading and IMU heading do not enter a common world frame. No fit on the output.
    ym=headings(vs[idx,3:7]);yb=headings(x[starts,36:40][:,[1,2,3,0]])
    body=rotate(target,ym)
    gt=np.linalg.norm(target,axis=1)
    pos,_=truth(*reference,clock)
    vertical=(pos[ends,2]-pos[starts,2])/(win*.002)
    report=[];traces={}
    check(len(clock)>500+win,'duration')
    for name,current in pred.items():
        speed=np.linalg.norm(current,axis=1)
        v=rotate(current,yb)
        err=speed-gt
        vec=np.linalg.norm(v-body,axis=1)
        z=np.r_[0.,np.cumsum(vel[name][:,2])]
        vertical_error=(z[ends]-z[starts])/win-vertical
        valid=err[ok]
        report.append(dict(case=case,phase_ns=phase,ticks=win,method=name,
            candidates=len(ok),valid=int(ok.sum()),invalid=int((~ok).sum()),tail_s=float(len(clock)-1-ends[-1])*.002,
            marker_mps=float(np.mean(gt[ok])),estimate_mps=float(np.mean(speed[ok])),
            rmse=float(np.mean(valid**2)**.5),mae=float(np.mean(abs(valid))),
            p95=float(np.quantile(abs(valid),.95)),bias=float(np.mean(valid)),
            max_error=float(np.max(abs(valid))),vertical_rmse=float(np.mean(vertical_error[ok]**2)**.5),
            heading_vector_rmse=float(np.mean(vec[ok]**2)**.5)))
        check(np.isfinite([valid.mean(),vec[ok].mean(),vertical_error[ok].mean()]).all(),'window')
        if case=='as_recorded' and phase==0:
            traces[name]=np.column_stack([speed[ok],v[ok],vertical_error[ok]])
    if traces:
        traces['observed']=np.column_stack([starts[ok],gt[ok],body[ok],vertical[ok]])
    return report,traces


def analyze(bag,cfg):
    reference=bag[0]
    summary=[];metrics=[];timing=[];traces={}
    for phase in cfg['phase_ns']:
        clock,x,foot,gait,age,rep,bad=sample(bag[1:],phase)
        timing.append(dict(phase_ns=phase,n=len(x),start_ns=int(clock[0]),end_ns=int(clock[-1]),
            input_rejected=bad,repeated=rep.sum(0).tolist(),age_p99_ms=np.quantile(age,.99,axis=0).tolist(),
            age_max_ms=age.max(0).tolist(),sensor_digest=hashlib.sha256(x.tobytes()).hexdigest()))
        for scenario in (cfg['scenario'] if not phase else ['as_recorded']):
            v,q=normalized_clock(clock,x,foot,gait,phase,scenario)
            summary+=q
            for n in cfg['windows_ticks']:
                records,data=outcomes(clock,x,v,reference,n,scenario,phase)
                metrics+=records
                for name,values in data.items():traces[f'w{n}_'+name]=values
            del v
    return dict(timing=timing,sensors=summary,metrics=metrics),traces
