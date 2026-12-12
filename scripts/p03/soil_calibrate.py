"""Independent, synthetic apparatus calibration from pressure and free depth only."""
import numpy as np
from scipy.optimize import least_squares
from .soil_core import DEPTH,DT,propagate,age,energy_valid


def plate(law,force,duration,wait):
    # A single constant-stress interval gives the exact plateau and release.
    x,z,book=propagate(np.zeros(4),law,duration,np.array([force]),True,0.)
    if not energy_valid(book):
        raise ArithmeticError("plate work")
    return float(z[-1]),float(age(x,law,wait).sum()*DEPTH)


def fit(law):
    """Known constitutive family. No RR histories or probe targets enter the fit."""
    viscous=law[3]>0
    dual=law[8]>0
    F=np.array([20.,35.,45.,50.,55.,60.,65.,70.,80.,90.,105.,110.])
    D=np.array([.002,.04,.10,.24,.5,1.,2.4])
    f,d=np.meshgrid(F,D)
    f=f.ravel(); d=d.ravel()
    O=np.array([plate(law,a,b,0.) for a,b in zip(f,d)])/DEPTH
    # Observed pressure in kPa, plate depth divided by layer thickness.
    E=float(np.median(f/(O[:,0]-O[:,1])))
    ages=np.array([0.,.04,.1,.2,.4,.8,1.5,3.,6.,12.,20.,32.])
    recovery=np.array([plate(law,20.,1.2,w)[1] for w in ages])/DEPTH
    sv=[]
    if viscous:
        def creep(x):
            J,L,t,u=x
            return (J*(1.-np.exp(-1.2/t))*np.exp(-ages/t)+
                    L*(1.-np.exp(-1.2/u))*np.exp(-ages/u))*.020
        ans=least_squares(lambda x:1.e6*(creep(x)-recovery),[.8,.45,1.25,9.],
            bounds=([.01,.01,.1,3.],[5.,5.,2.9,40.]),xtol=1.e-12,ftol=1.e-12,gtol=1.e-12)
        if not ans.success:
            raise ArithmeticError("retardation inverse")
        J,L,t,u=ans.x
        sv.append(np.linalg.svd(ans.jac,compute_uv=False).tolist())
    else:
        J,L,t,u=0.,0.,1.,10.
    permanent=O[:,1]-f*.001*(J*(1.-np.exp(-d/t))+L*(1.-np.exp(-d/u)))
    def residual(x):
        c=np.maximum(f-x[0],0.)/x[1]
        if dual:
            c=c+np.maximum(f-x[2],0.)/x[3]*(1.-np.exp(-d/x[4]))
        return (c-permanent)*1.e6
    initial=[57.,1.e3,43.,1.e3,.55] if dual else [57.,1.e3]
    n=len(initial)
    r=least_squares(residual,initial,bounds=([23.,200.,23.,200.,.02][:n],
       [95.,5000.,95.,5000.,8.][:n]),xtol=1.e-12,ftol=1.e-12,gtol=1.e-12)
    if not r.success:
        raise ArithmeticError("cap inverse")
    sv.append(np.linalg.svd(r.jac,compute_uv=False).tolist())
    v=list(r.x) if dual else [*r.x,0.,0.,1.]
    recovered=np.array([E*1e3,v[0]*1e3,v[1]*1e3,J*1e-6,L*1e-6,t,u,v[2]*1e3,v[3]*1e3,v[4]])
    # Four pressures and four durations absent from either fitting panel.
    test=np.array([[a,b,c,*plate(law,a,b,c),*plate(recovered,a,b,c)]
          for a in (25.,58.,75.,102.) for b in (.02,.15,.3,.78) for c in (.0,.4,1.8)])
    delta=test[:,3:5]-test[:,5:7]
    ranked=bool(all(s[-1]>1.e-10*s[0] for s in sv))
    return dict(inverse_parameters=recovered.tolist(),active_jacobian_singular_values=sv,
        active_full_rank=ranked,unobserved_time_constants=not viscous,
        held_max_abs_um=1.e6*float(abs(delta).max()),held_rms_um=1.e6*float(np.sqrt(np.mean(delta**2))),
        trained_plateau_samples=len(f),low_pressure_recovery=len(ages),held_samples=len(test),
        fit_eligible=bool(ranked and abs(delta).max()<=1.e-5),
        scope="Known family, noiseless synthetic pressure and depth, no physical samples or independent solver.",
        plateau_F_N_hold_s_loaded_and_free_strain=np.c_[f,d,O].tolist(),
        low_pressure_age_s_free_strain=np.c_[ages,recovery].tolist(),
        held_F_N_hold_s_wait_s_depth_m_free_m_fit_depth_m_fit_free_m=test.tolist())


def held_native(calib,data):
    law=np.array(calib["inverse_parameters"])
    errors=[]
    for i,n in enumerate(data["lengths"]):
        for j in np.flatnonzero(data["prepared"][i]):
            p=data["force_N"][i,j,:n]
            state,_,book=propagate(np.zeros(4),law,DT,p,True,0.)
            if not energy_valid(book):
                raise ArithmeticError("held pressure history")
            errors.append(abs(state-data["state"][i,j]))
    return dict(held_prefixes=len(errors),max_component_mismatch=float(np.max(errors)),
        component_rmse=np.sqrt(np.mean(np.square(errors),axis=0)).tolist())
