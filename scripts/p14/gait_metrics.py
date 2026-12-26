"""Shared offline 100 Hz, two second gait windows. Same analysis grid, not the same sensors."""
import numpy as np
from .common import check
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.spatial.transform import Rotation
RATE=100
SIZE=2*RATE
def cyclic(x):
    # Demeaned knee flexion, one cycle per stride. Together with spectral
    # concentration report the dominant frequency even when activity is low.
    a=x-x.mean(0);taper=np.hanning(len(a))
    y=np.fft.rfft(a*taper[:,None],n=2048,axis=0)
    hz=np.fft.rfftfreq(2048,.01)
    spectrum=np.sum(np.abs(y)**2,axis=1)
    band=(hz>=.7)&(hz<=4.5)
    peak=np.argmax(spectrum*band)
    freq=float(hz[peak])
    shape=float(spectrum[np.abs(hz-freq)<.4].sum()/max(1.e-12,spectrum[(hz>.4)&(hz<8)].sum()))
    ph=np.angle(y[peak])/(2*np.pi)
    def error(i,j,target):return abs((ph[i]-ph[j]-target+.5)%1.-.5)
    return dict(knee_hz=freq,concentration=shape,knee_sd_rad=float(x.std(0).mean()),
        diagonal_error_cycles=float(.5*(error(0,3,0)+error(1,2,0))),
        lateral_error_cycles=float(.5*(error(0,2,.5)+error(1,3,.5))))
def support(x,u,plan):
    b=median_filter((x>u).astype('u1'),size=(3,1),mode='nearest').astype(bool)
    count=b.sum(1)
    d=b.mean(0)
    spans=[];events=0
    for leg in b.T:
        t=np.flatnonzero(leg[1:]&(~leg[:-1]))
        events+=len(t)
        spans.extend(np.diff(t)*.01)
    v=np.array(spans)
    valid=v[(v>=.18)&(v<1.5)]
    pairs=((b[:,0]&b[:,3])|(b[:,1]&b[:,2]))&(count==2)
    return dict(duty=float(d.mean()),duty_spread=float(np.ptp(d)),duty_by_leg=d.tolist(),
        planned_duty=float(plan.mean()),mismatch=float(np.mean(b!=plan)),unloaded_planned=float(np.mean(plan&(~b))),
        zero=float(np.mean(count==0)),single=float(np.mean(count==1)),diagonal_only=float(pairs.mean()),
        estimated_strides=events,short_intervals=int(np.sum(v<.18)),other_intervals=int(len(v)-len(valid)),
        load_hz=float(1./np.median(valid))if len(valid)else None,
        intervals_cv=float(valid.std()/valid.mean())if len(valid)>=4 else None)
def measure(xy,z,q,joints,dq,gyro,loads,plan,levels):
    # Quaternion input convention xyzw. Calculate angles only within each window.
    check(len(xy)==SIZE and plan.shape==loads.shape==(SIZE,4) and joints.shape==dq.shape==(SIZE,12),'window')
    angles=Rotation.from_quat(q).as_euler('xyz')
    yaw=np.unwrap(angles[:,2]);xy=gaussian_filter1d(xy,4,axis=0,mode='nearest')
    vel=np.diff(xy,axis=0)*RATE
    look=np.stack([np.cos(yaw[:-1]),np.sin(yaw[:-1])],axis=1)
    speed=np.linalg.norm(vel,axis=1)
    angle=np.gradient(gaussian_filter1d(yaw,4,mode='nearest'))*RATE
    x=dict(speed=float(speed.mean()),forward=float(np.sum(look*vel,axis=1).mean()),
       lateral=float(np.abs(look[:,0]*vel[:,1]-look[:,1]*vel[:,0]).mean()),
       turn=float(np.abs(angle).mean()),yaw_rate=float(np.mean(angle)),delta_speed=float(speed[-40:].mean()-speed[:40].mean()),
       z_std_mm=float(np.std(z)*1.e3),roll_sd_deg=float(np.std(angles[:,0])*180./np.pi),
       pitch_sd_deg=float(np.std(angles[:,1])*180./np.pi),tilt_sd_deg=float(np.linalg.norm(angles[:,:2].std(0))*180./np.pi),
       rp_rate_rms=float(np.mean(np.sum(gyro[:,:2]**2,axis=1))**.5),joint_speed_rms=float(np.mean(dq**2)**.5),
       joint_speed_p99=float(np.quantile(np.abs(dq),.99)),knee_mean=float(joints[:,2::3].mean()),
       knee_span=float(np.ptp(joints[:,2::3],axis=0).mean()))
    x.update(cyclic(joints[:,2::3]))
    x.update(support(loads,levels[1],plan))
    x['duty_lo']=support(loads,levels[0],plan)['duty']
    x['duty_hi']=support(loads,levels[2],plan)['duty']
    x['moving']=x['speed']>=.12
    x['periodic']=bool(x['concentration']>=.4 and x['knee_sd_rad']>=.05)
    x['forward_straight']=bool(x['turn']<.25 and x['forward']>.8*x['speed'])
    x['speed_group']=['still','slow','walk','brisk','fast','higher'][np.searchsorted([.12,.35,.65,.825,1.05],x['speed'],side='right')]
    return x
def sim_window(state,forces,events,begin):
    sl=slice(begin,begin+SIZE)
    q=state[sl];plan=events[sl,3:7]==0
    check(len(q)==SIZE and np.max(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1))<1.e-5,'sim quaternion')
    a=measure(q[:,:2],q[:,2],q[:,[4,5,6,3]],q[:,7:19],q[:,25:37],q[:,22:25],forces[sl],plan,[10.,15.,20.])
    a['projected_fraction_sampled']=float((events[sl,0]>0).mean())
    return a
