"""Independent check of foot vertical Jacobians, foot positions and actuator identity."""
from collect import *
from geometry import body_x

def verify(f):
    d=dict(np.load(f)); meta=json.loads(str(d['meta']))
    m,geom,pin=model()
    sim=mj.MjData(m)
    J=np.empty((3,m.nv))
    jacerr=0.; fkerr=0.; n=0
    for i,row in enumerate(meta):
        if row['kind']=='other':continue
        for t in [10*row['go']+149, 10*row['go']+1105, 10*row['go']+1839, 10*(row['end']-5)]:
            q=d['q'][i,t].astype(float)
            sim.qpos[:]=q;sim.qvel[:]=d['v'][i,t].astype(float)
            mj.mj_normalizeQuat(m,sim.qpos)
            mj.mj_kinematics(m,sim);mj.mj_comPos(m,sim)
            w,x,y,z=sim.qpos[3:7]
            joints=sim.qpos[7:].reshape(4,3)
            h=joints[:,1];hc=h+joints[:,2]
            z0=-.213*(np.cos(h)+np.cos(hc))+.002*np.sin(hc)
            sa,ca=np.sin(joints[:,0]),np.cos(joints[:,0])
            x0=body_x(joints)-np.array([.1934,.1934,-.1934,-.1934])
            jz=2*(x*z-w*y)*z0+x0*(2*(y*z+w*x)*sa-(1-2*(x*x+y*y))*ca)
            for j,g in enumerate(geom):
                id=m.geom_bodyid[g]
                mj.mj_jacBody(m,sim,J,None,id)
                jacerr=max(jacerr,abs(J[2,7+3*j]-jz[j]))
                loc=sim.xmat[1].reshape(3,3).T@(sim.xpos[id]-sim.xpos[1])
                fkerr=max(fkerr,abs(loc[0]-body_x(joints)[j]))
                n+=1
    assert jacerr < 1e-7 and fkerr < 1e-7
    return n,jacerr,fkerr
if __name__=='__main__':
    z=np.array([verify(f)for f in sorted(HERE.glob('791?-*.npz'))])
    print(z[:,0].sum(), z[:,1:].max(0))
