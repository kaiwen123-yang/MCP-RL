"""B03 passive foundation coupons. Compression positive. SI throughout.

Each column is a series spring, Kelvin retardation elements and optional
rate-independent hardening cap. The free surface evolves at zero stress.
No history identifiers enter the constitutive update.
"""
import math
import numpy as np
from numba import njit

AREA = .001
HEIGHT = .05
RADIUS = .022
NATIVE = .0002


@njit
def energy(p,c,q,r,k,H,J,L):
    return .5*(p*p/k+H*c*c+(q*q/J if J>0 else 0.)+(r*r/L if L>0 else 0.))


@njit
def run_column(initial,law,dt,cmd,stress,area,z_shift,force):
    """Implicit equilibrium with exact Kelvin update on each constant stress hold.
    Stress input is Pa. Displacement input is depth below the original plane, m.
    Internal state at the start has zero traction. Release is traction free.
    """
    k,Y,H,J,L,t1,t2 = law
    c,q,r=initial[0],initial[1],initial[2]
    p=0.
    a=math.exp(-dt/t1)
    b=math.exp(-dt/t2)
    j1=J*(1.-a)
    j2=L*(1.-b)
    modulus=1./(1./k+j1+j2)
    U0=energy(p,c,q,r,k,H,J,L)
    maxeps=c+q+r
    minloss=0.
    work=0.
    viscous=0.
    plastic=0.
    algorithmic=0.
    for i in range(len(cmd)):
        if stress:
            P=cmd[i]
            dc=max(0.,(P-Y)/H-c) if H>0 else 0.
        else:
            trial=modulus*((cmd[i]-z_shift)/HEIGHT-c-a*q-b*r)
            dc=max(0.,(trial-Y-H*c)/(modulus+H)) if H>0 else 0.
            P=max(0.,trial-modulus*dc)
        Q=a*q+j1*P
        R=b*r+j2*P
        # The pressure does work on strain increments. At detachment P=0.
        eps=P/k+c+dc+Q+R
        work+=P*(eps-(p/k+c+q+r))
        v1=(P-.5*(Q+q)/J)*(Q-q) if J>0 else 0.
        v2=(P-.5*(R+r)/L)*(R-r) if L>0 else 0.
        minloss=min(minloss,v1,v2)
        viscous+=v1+v2
        plastic+=Y*dc
        # Endpoint work overcounts the exact elastic and hardening increments.
        # Keep this discretization term separate from physical dissipation.
        algorithmic+=.5*((P-p)**2/k+H*dc*dc)
        maxeps=max(maxeps,eps)
        p=P
        c=c+dc
        q=Q
        r=R
        force[i]+=area*P
    # Instantaneous release to zero traction with no extra aging.
    algorithmic+=.5*p*p/k
    dU=energy(0.,c,q,r,k,H,J,L)-U0
    closure=work-dU-viscous-plastic-algorithmic
    return (c,q,r,maxeps,minloss,work,dU,viscous,plastic,algorithmic,closure)


@njit
def pressure_history(fz,mode,scale,law):
    """Exact source samples, duration-stretched or repeated with a free gap."""
    n=len(fz)
    steps=n if mode!=2 else 2*n+500
    dt=NATIVE*(3. if mode==1 else 1.)
    cmd=np.zeros(steps)
    for i in range(n):
        cmd[i]=scale*fz[i]/AREA
        if mode==2:
            cmd[i+n+500]=cmd[i]
    result=run_column(np.zeros(3),law,dt,cmd,True,AREA,0.,np.zeros(steps))
    return np.array(result)


@njit
def sample(initial,law,dt,commands,radial,shifts):
    """Independent virtual copies for all candidates. Axisymmetric annular integration.
    A full circular plate uses one exactly integrated uniform patch.
    """
    nrow=initial.shape[0]
    na,nt=commands.shape
    forces=np.zeros((nrow,na,200))
    result=np.zeros((nrow,na,16))
    for u in range(nrow):
        for a in range(na):
            F=np.zeros(nt)
            nr=radial[a]
            area=AREA/nr
            acc=result[u,a]
            for j in range(nr):
                sag=0.
                if nr!=1:
                    r2=AREA/math.pi*(j+.5)/nr
                    sag=RADIUS-math.sqrt(RADIUS**2-r2)
                out=run_column(initial[u],law,dt,commands[a],False,area,shifts[u,a]+sag,F)
                acc[4]=max(acc[4],out[3])
                acc[5]=min(acc[5],out[4])
                for k in range(6):
                    acc[6+k]+=out[5+k]*area*HEIGHT
                acc[12]=max(acc[12],abs(out[10]))
            nbest=0
            count=0
            for i in range(nt):
                count=count+1 if F[i]>=1. else 0
                nbest=max(nbest,count)
                acc[0]+=F[i]*dt
                acc[1]=max(acc[1],F[i])
                forces[u,a,i//(nt//200)]+=F[i]/(nt//200)
                g=math.sin(math.pi*(i+1)/nt)**2
                acc[13]+=(F[i]-60.*g)**2/nt
                acc[14]+=(F[i]-100.*g)**2/nt
                if F[i]>1.e-5 and acc[15]==0.:
                    acc[15]=dt*(i+1)
            acc[2]=max(0,nbest-1)*dt
            acc[3]=np.max(forces[u,a])
            acc[13]=math.sqrt(acc[13])
            acc[14]=math.sqrt(acc[14])
    return result,forces


@njit
def force_queries(initial,law,dt):
    n=round(.16/dt)
    out=np.zeros((len(initial),2,9))
    for i in range(len(initial)):
        for j in range(2):
            cmd=np.empty(n)
            for t in range(n):
                cmd[t]=(60.+40.*j)*math.sin(math.pi*(t+1)/n)**2/AREA
            y=run_column(initial[i],law,dt,cmd,True,AREA,0.,np.zeros(n))
            out[i,j,0]=HEIGHT*(y[3]-initial[i].sum())
            out[i,j,1]=HEIGHT*(y[0]+y[1]+y[2])
            out[i,j,2]=y[4]
            for k in range(6):
                out[i,j,3+k]=y[5+k]*AREA*HEIGHT
    return out


@njit
def fabric_increment(x,y,dx,dy,force,dt,length,lifetime):
    """Dimensionless orientation of sliding contacts, norm bounded by one.
    Only advance in response to the actual displacement and compression.
    """
    ds=math.sqrt(dx*dx+dy*dy)
    rate=force/(100.*length)
    w=ds*rate+dt/lifetime
    a=math.exp(-w)
    h=rate*(-math.expm1(-w))/w
    return a*x+h*dx,a*y+h*dy


@njit
def shear(fz,dxy,ages,length,lifetime,refine):
    """Passive directional friction under a prescribed load and belt motion.
    The pressure-clock and tangential speed magnitudes are shared by both signs.
    """
    # Preload: mirror x and y together. The third case has normal force only.
    # Vary this directional coupling through zero. No vertical force coupling.
    out=np.zeros((len(ages),3,3,2,10))
    dt=NATIVE/refine
    n=round(.16/dt)
    for h in range(3):
        sign=(1.,-1.,0.)[h]
        x=0.
        y=0.
        wp=np.zeros(3)
        for i in range(len(fz)):
            for rep in range(refine):
                sx=dxy[i,0]*sign/refine
                sy=dxy[i,1]*sign/refine
                ds=math.sqrt(sx*sx+sy*sy)
                mx,my=fabric_increment(x,y,.5*sx,.5*sy,fz[i],.5*dt,length,lifetime)
                if ds>0.:
                    for idx in range(3):
                        coupling=(-.25,0.,.25)[idx]
                        mu=.5*(1.+coupling*(mx*sx+my*sy)/ds)
                        wp[idx]+=mu*fz[i]*math.tanh(ds/dt/.01)*ds
                x,y=fabric_increment(mx,my,.5*sx,.5*sy,fz[i],.5*dt,length,lifetime)
        for j in range(len(ages)):
            for c in range(3):
                beta=(-.25,0.,.25)[c]
                for a in range(2):
                    direction=1.-2.*a
                    X=x*math.exp(-ages[j]/lifetime)
                    Y=y*math.exp(-ages[j]/lifetime)
                    u=out[j,c,h,a]
                    u[0]=X
                    u[1]=Y
                    u[6]=wp[c]
                    for i in range(n):
                        g=math.sin(math.pi*(i+.5)/n)**2
                        dx=direction*.008*(2.*g/n)
                        load=100.*g
                        xm,ym=fabric_increment(X,Y,.5*dx,0.,load,.5*dt,length,lifetime)
                        mu=.5*(1.+beta*direction*xm)
                        resistance=mu*load*math.tanh(abs(dx)/dt/.01)
                        u[2]+=resistance*abs(dx)
                        u[3]=max(u[3],resistance)
                        u[4]+=load*dt
                        u[5]=max(u[5],math.sqrt(xm*xm+ym*ym))
                        u[7]+=(-direction*resistance)*dx
                        u[8]+=abs(dx)
                        u[9]=min(u[9],resistance*abs(dx))
                        X,Y=fabric_increment(xm,ym,.5*dx,0.,load,.5*dt,length,lifetime)
    return out
