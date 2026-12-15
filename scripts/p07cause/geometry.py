"""Logged, yaw-aligned sagittal balance. No time stepping. Position in m, torques in Nm."""
from collect import HERE, MASS, SCALE, model, LEGS
from p03.e11_signal import TH
import numpy as np
import json, concurrent.futures

def body_x(j):
    # Foot centre in horizontal body coordinates at zero pitch.
    hip = np.array([.1934,.1934,-.1934,-.1934])
    b = j[...,1]
    bc = b+j[...,2]
    return hip - .213*(np.sin(b)+np.sin(bc))-.002*np.cos(bc)

def padmean(y):
    return np.mean(y.reshape(-1,10,*y.shape[1:]),axis=1)

def metrics(r,q,v,f,tau,u,act,k,cmd,omega,q0,v0):
    e=r['end']; b=r['go']; a=r['stop']
    q,v,f,tau,k=[x[:10*e].astype(float) for x in (q,v,f,tau,k)]
    u=u[:e].astype(float);act=act[:e].astype(float)
    C=k[:,:3]; V=k[:,3:6]; H=k[:,6:9]; c0=k[:,9:12]
    foot=k[:,12:].reshape(-1,4,3)
    w,x,y,z=q[:,3:7].T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    cs,sn=np.cos(yaw),np.sin(yaw)
    def sag(Y):return Y[...,0]*cs+Y[...,1]*sn
    def lat(Y):return -Y[...,0]*sn+Y[...,1]*cs
    def fore(Y):return Y[...,0]*cs[:,None]+Y[...,1]*sn[:,None]
    pitch=np.degrees(np.arcsin(np.clip(2*(w*y-x*z),-1,1)))
    roll=np.degrees(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
    pos=fore(foot-C[:,None,:])
    offset=sag(C-q[:,:3])
    comrel=sag(c0-C)
    xact=body_x(q[:,7:].reshape(-1,4,3))
    xn=body_x(u.reshape(-1,4,3))
    opt=np.repeat(xn,10,axis=0)
    geo=pos+offset[:,None]-xact
    err=xact-opt
    # Sum vertical-only moment, planar ground reaction term and downforce moment.
    # An endpoint estimate, excludes horizontal pressure effects and other contacts.
    vstep=np.diff(V,axis=0,prepend=V[:1])
    hstep=np.diff(H,axis=0,prepend=H[:1])
    force=f.sum(1)
    moment_z=-(pos*f).sum(1)
    moment_dx=-MASS*C[:,2]*sag(vstep)/.002
    moment_load=8*comrel
    dHy=lat(hstep)/.002
    head=np.repeat(np.cumsum(.02*omega[:e]),10)
    com_vcmd=np.cos(head)*V[:,0]+np.sin(head)*V[:,1]
    vf=fore(foot-q[:,None,:3])
    assert np.max(abs(opt+err+geo-offset[:,None]-pos))<1.e-7
    # Motor limits are from the frozen XML. Torque and kinematics differ by one native substep.
    tr=tau.reshape(-1,4,3)
    td=u.reshape(-1,4,3)
    ar=act.reshape(-1,4,3)
    qj=q[:,7:].reshape(-1,4,3)
    dq=v[:,6:].reshape(-1,4,3)
    s = dict(pitch=pitch,roll=roll,z=q[:,2],com_z=C[:,2],com_xbase=offset,
             com_v= com_vcmd,com_vbody=sag(V),com_side=lat(V),vbody=sag(v[:,:3]),
             mismatch=abs(sag(V)-sag(v[:,:3])),ang=lat(H),mZ=moment_z,mDX=moment_dx,
             mL=moment_load,dHy=dHy,force=force,power=(abs(tau*v[:,6:])).sum(1))
    # Project vertical foot reaction onto signed thigh DOFs in the frozen Go2 model.
    sa,ca=np.sin(qj[:,:,0]),np.cos(qj[:,:,0]); h=qj[:,:,1];hc=h+qj[:,:,2]
    z0=-.213*(np.cos(h)+np.cos(hc))+.002*np.sin(hc)
    x0=xact-np.array([.1934,.1934,-.1934,-.1934])
    proj=np.column_stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)])
    jvert=proj[:,0,None]*z0+x0*(proj[:,1,None]*sa-proj[:,2,None]*ca)
    tvert=jvert*f
    # Gravity is not removed from the actuator readings. Isolate just the Fz term.
    s.update(fVerticalT=tvert[:,:2].mean(1), rVerticalT=tvert[:,2:].mean(1),
             fVerticalAbs=abs(tvert[:,:2]).mean(1), fVLever=(jvert[:,:2]*f[:,:2]).sum(1),
             fTorResidual=(tr[:,:2,1]+tvert[:,:2]).mean(1),
             fN_dx=((foot[:,:2,0]-C[:,None,0])*f[:,:2]).sum(1),
             fN_dy=((foot[:,:2,1]-C[:,None,1])*f[:,:2]).sum(1))
    # Force-weighted stance geometry per group, with distinct unweighted command statistics.
    for side,I in [('f',slice(0,2)),('r',slice(2,4))]:
        ff=f[:,I]
        s[side+'N']=ff.sum(1)
        for name,value in [('pos',pos),('xbase',vf),('goal',opt),('tracking',err),('orientation',geo),('actual',xact),
                           ('com',np.broadcast_to(-offset[:,None],f.shape))]:
            s[side+'N_'+name]=(ff*value[:,I]).sum(1)
        s[side+'_target']=opt[:,I].mean(1)
        s[side+'_x']=xact[:,I].mean(1)
        s[side+'_reach']=vf[:,I].mean(1)
        s[side+'_clear']=(foot[:,I,2]-.022).min(1)
        s[side+'_power']=np.abs(tr[:,I]*dq[:,I]).sum((1,2))
        for l,leg in enumerate(['abd','thigh','knee']):
            s[side+'tau_'+leg]=tr[:,I,l].mean(1)
            s[side+'absTau_'+leg]=abs(tr[:,I,l]).mean(1)
            s[side+'q_'+leg]=qj[:,I,l].mean(1)
            s[side+'qd_'+leg]=dq[:,I,l].mean(1)
            s[side+'p_'+leg]=60*(np.repeat(td[:,I,l],10,axis=0)-qj[:,I,l]).mean(1)
            s[side+'d_'+leg]=-5*dq[:,I,l].mean(1)
    out={k:padmean(y) for k,y in s.items()}
    for side,I in [('f',slice(0,2)),('r',slice(2,4))]:
        for l,leg in enumerate(['abd','thigh','knee']):
            out[side+'u_'+leg]=td[:,I,l].mean(1)
            out[side+'ppo_'+leg]=ar[:,I,l].mean(1)
    out.update(t=np.arange(1,e+1)*20-b*20)
    # Only use load onsets with a strong preceding unload and persistent subsequent load.
    touch=[]
    for i,leg in enumerate(LEGS):
        footforce=f[:,i]
        mask=footforce>=TH
        edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype('i1'))).reshape(-1,2)
        last=-1000
        for start,finish in edges:
            if finish-start<11 or start<60 or start-last<40: continue
            low=footforce[start-40:start]<1
            if not (low[:-2]&low[1:-1]&low[2:]).any():continue
            last=start
            j=start//10
            touch.append(dict(leg=leg,at=int((start+1-10*b)*2),length=int((finish-start)*2),
                 td_com_x=float(C[start,0]),td_com_y=float(C[start,1]),td_yaw=float(yaw[start]),
                 collision_x=float(pos[start,i]),legq=float(qj[start,i,1]),legk=float(qj[start,i,2]),roll=float(roll[start]),
                 vx=float(com_vcmd[start]),swing_u_x=float(xn[j-2:j,i].mean()),
                 ppo_thigh=float(ar[j-5:j,i,1].mean()),ppo_knee=float(ar[j-5:j,i,2].mean()),
                 pos=float(pos[start,i]),xbase=float(vf[start,i]),goal=float(opt[start,i]),
                 target_pre=float(xn[j-5:j,i].mean()),goal_at_60=float(xn[j-3,i]),
                 actual=float(xact[start,i]),com=float(offset[start]),pitch=float(pitch[start]),
                 knee_pre=float(td[j-5:j,i,2].mean()),thigh_pre=float(td[j-5:j,i,1].mean()),
                 tq_thigh=float(tr[start-50:start,i,1].mean()),tq_knee=float(tr[start-50:start,i,2].mean()),
                 xworld=float(foot[start,i,0]),yworld=float(foot[start,i,1]),peak_N=float(footforce[start:finish].max())))
    r['touch']=sorted(touch,key=lambda d:d['at'])
    r['case']=f"{r['seed']}-{r['panel']}-{r['world']}"
    r['decision0']=act[0].tolist()
    r['pitch0']=float(pitch[0])
    return r,out

def work(f):
    d=dict(np.load(f));rs=json.loads(str(d['meta']))
    result=[];arr=[]
    for i,r in enumerate(rs):
        if r['kind']=='other':continue
        row,out=metrics(r,*(d[key][i]for key in ['q','v','f','tau','ctrl','actor','kin','cmd','omega','q0','v0']))
        result.append(row)
        z=np.full((600,len(out)),np.nan,dtype='f8')
        z[:row['end']]=np.column_stack(list(out.values()))
        arr.append(z)
    np.savez(HERE/('g'+f.name),keys=list(out),x=arr)
    (HERE/('g'+f.stem+'.json')).write_text(json.dumps(result,allow_nan=False))
    return f.name,len(result)
if __name__=='__main__':
    files=sorted(HERE.glob('791?-*.npz'))
    assert len(files)==18
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(work,files):print(result,flush=True)
