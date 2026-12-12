"""B05 one-dimensional serial cap and passive delayed compression, SI units.

Positive compression. Volumetric columns have fixed area and no lateral flux.
The second permanent set is an optional one-sided viscous hardening mechanism.
The two free retardations recover. Neither permanent set relaxes at zero pressure.
"""
import math
from numba import njit
import numpy as np

DT=.0002
AREA=.001
DEPTH=.05
TIMES=np.array([.4,.9,1.8,4.,8.,16.5])
# E, Y, H, J1, J2, tau1, tau2, yield_v, hardening_v, time_v.
SINGLE=(3e6,6e4,1.2e6,1.e-6,.5e-6,2.,16.)
LAWS={
    "cap_geometry_only":(3e6,6e4,1.2e6,0.,0.,.5,4.,0.,0.,1.),
    "cap_fast":(*SINGLE[:5],.5,4.,0.,0.,1.),
    "cap_slow":(*SINGLE,0.,0.,1.),
    "dual_a":(*SINGLE,4.5e4,1.2e6,.20),
    "dual_b":(*SINGLE,4.5e4,1.2e6,.65),
    "dual_c":(*SINGLE,4.5e4,1.2e6,2.0),
    "dual_transfer":(2.7e6,5.5e4,1.35e6,.9e-6,.6e-6,1.6,14.,5.0e4,1.5e6,.40),
}
FIELDS=["peak_strain","min_loss_density_Pa","endpoint_work_J","delta_storage_J",
        "viscous_loss_J","plastic_loss_J","endpoint_bias_J","balance_error_J"]


@njit
def stored(c,h,q,r,H,Hv,J,L):
    return .5*(H*c*c+Hv*h*h+(q*q/J if J>0 else 0.)+(r*r/L if L>0 else 0.))


@njit
def propagate(start,law,dt,cmd,pressure,offset):
    """Independent histories. Pressure inputs are N, displacement inputs metres.
    Return terminal state after unloading, measured response, and work balance.
    """
    K,Y,H,J,L,t,u,Yv,Hv,v=law
    c,h,q,r=start
    a=math.exp(-dt/t)
    b=math.exp(-dt/u)
    j=(1.-a)*J
    k=(1.-b)*L
    C=1./K+j+k
    B=-math.expm1(-dt/v)/Hv if Hv>0 else 0.
    energy0=stored(c,h,q,r,H,Hv,J,L)
    p=0.
    strain=c+h+q+r
    maxstrain=strain
    work=0.
    visc=0.
    irreversible=0.
    bias=0.
    low=0.
    y=np.empty(len(cmd))
    for i in range(len(cmd)):
        f=Y+H*c
        s=Yv+Hv*h if Hv>0 else 1.e30
        if pressure:
            P=cmd[i]/AREA
        else:
            # Solve e-e_free=C*P+(P-f)_+/H+B*(P-s)_+ exactly on its
            # successive linear intervals. No reaction in free space.
            w=(cmd[i]-offset)/DEPTH-c-h-a*q-b*r
            D=C
            P=max(0.,w/D)
            if f<=s:
                if P>f:
                    w+=f/H
                    D+=1./H
                    P=w/D
                if P>s:
                    P=(w+B*s)/(D+B)
            else:
                if P>s:
                    w+=s*B
                    D+=B
                    P=w/D
                if P>f:
                    P=(w+f/H)/(D+1./H)
        dc=max(0.,(P-f)/H)
        dh=B*max(0.,P-s)
        Q=a*q+j*P
        R=b*r+k*P
        e=P/K+c+dc+h+dh+Q+R
        y[i]=e*DEPTH if pressure else P*AREA
        maxstrain=max(maxstrain,e)
        work+=P*(e-strain)
        v1=(P-.5*(Q+q)/J)*(Q-q) if J>0 else 0.
        v2=(P-.5*(R+r)/L)*(R-r) if L>0 else 0.
        v3=(P-Yv-Hv*(h+.5*dh))*dh
        visc+=v1+v2+v3
        low=min(low,v1,v2,v3)
        irreversible+=Y*dc+Yv*dh
        bias+=.5*((P-p)**2/K+H*dc*dc)
        p=P
        strain=e
        c+=dc
        h+=dh
        q=Q
        r=R
    bias+=.5*p*p/K
    delta=stored(c,h,q,r,H,Hv,J,L)-energy0
    m=AREA*DEPTH
    return np.array([c,h,q,r]),y,np.array([maxstrain,low,m*work,m*delta,m*visc,
        m*irreversible,m*bias,m*(work-delta-visc-irreversible-bias)])


@njit
def permanent(pressures,law):
    """Free-height preparation search only. Query cost and actions are absent."""
    K,Y,H,J,L,t,u,Yv,Hv,v=law
    B=-math.expm1(-DT/v)/Hv if Hv>0 else 0.
    result=np.zeros(len(pressures))
    for i in range(len(pressures)):
        h=0.
        peak=0.
        for p in pressures[i]:
            P=p/AREA
            peak=max(peak,P)
            h+=B*max(0.,P-Yv-Hv*h)
        result[i]=h+max(0.,peak-Y)/H
    return result


def age(x,law,delay):
    return x*np.array([1.,1.,math.exp(-delay/law[5]),math.exp(-delay/law[6])])


def energy_valid(metrics):
    return bool(np.isfinite(metrics).all() and metrics[...,0].max()<.35
                and metrics[...,1].min()>=-1.e-7 and metrics[...,4:7].min()>=-1.e-9
                and np.max(abs(metrics[...,7]))<1.e-9)
