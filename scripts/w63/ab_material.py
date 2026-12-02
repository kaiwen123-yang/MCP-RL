"""Positive Maxwell spectra with disjoint observer state and one versioned normal execution law."""
import hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear

from tm02.s1_contact import StanceReferenceInfeasible
from w62.material.belief import SpectrumPrior, THICKNESS, SOLE, SCALE, patch, replay
from w62.material.revisit_data import footprint,soft_mask

WEIGHTS=Path('/root/autodl-tmp/MCP-RL-w61-material/work/w61/material/weights.pt')


class FootLaw:
    def __init__(self,c,tau,z,area,dt,cal):
        self.c,self.area,self.z=c,np.asarray(area),np.asarray(z)
        self.dt=dt
        alpha=tau/(tau+dt);self.weights=c[1:]*alpha
        self.stiffness=float(c[0]+sum(self.weights))
        self.free=self.z@self.weights/self.stiffness if len(self.area) else np.array([])
        self.lower=float(min(self.free,default=0.))*THICKNESS
        self.upper=.02*THICKNESS
        self.minimum=0.
        self.maximum=self.forward(self.upper)[0]
        self.tolerance=1.e-8*SCALE*self.area.sum()+32*np.finfo(float).eps*max(1.,self.maximum)
        self.uncertainty_N=cal

    def forward(self,d):
        e=d/THICKNESS
        return float(self.area@np.maximum(0.,self.stiffness*(e-self.free))*SCALE),float(abs(e))
    def tangent(self,d):
        return float(self.area[self.free<d/THICKNESS].sum()*self.stiffness*SCALE/THICKNESS)
    def inverse(self,load,role='target'):
        if load < -self.tolerance or load>self.maximum+self.tolerance or not np.isfinite(load):
            raise StanceReferenceInfeasible(dict(reason='w63_normal_domain_'+role,requested_force_N=float(load),
                               minimum=self.minimum,maximum=self.maximum,delta_domain_m=[self.lower,self.upper]))
        if load<=self.tolerance:
            return self.lower,-load
        from scipy.optimize import brentq
        if load>=self.maximum-self.tolerance:
            return self.upper,self.maximum-load
        d=brentq(lambda x:self.forward(x)[0]-load,self.lower,self.upper,xtol=1e-13)
        return d,self.forward(d)[0]-load
    def free_height(self):
        return -float(self.area@self.free*THICKNESS/self.area.sum()) if self.area.sum() else 0.
    def domain(self):
        return (self.minimum,self.maximum)


class Spectrum:
    def __init__(self,c,tau):
        self.c,self.tau=np.asarray(c),np.asarray(tau)
        matrix=np.diag(1/self.tau)@(np.tile(self.c[1:]/self.c.sum(),(len(tau),1))-np.eye(len(tau)))
        self.eig,self.evec=np.linalg.eig(matrix);self.inv=np.linalg.inv(self.evec)
        self.cells={}

    def released(self,z,dt):
        return np.real(self.evec@(np.exp(self.eig*max(0.,dt))*(self.inv@z)))

    def history(self,key,clock):
        old=self.cells.get(key)
        return np.zeros_like(self.tau) if old is None else self.released(old[0],clock-old[1])


def fit_spectrum(prior,rows,theta,leg=None):
    baseline=prior.normal_spectrum(.6*np.tanh(theta[:3]))
    # Fit only the permitted causal support. A minimum-norm ridge uses the frozen learned
    # positive spectrum to identify the poorly excited directions.
    subset=[]
    for r in rows[3::4]:
        mask=np.asarray(r['soft']).copy()
        if leg is not None: mask[np.arange(4)!=leg]=False
        if not mask.any() and not subset: continue
        subset.append(dict(r,dt=.008,soft=mask))
    if not subset:
        return baseline,None,dict(fit_bearing_samples=0,energy_before_J=0.,energy_after_J=0.)
    first=next((i for i,r in enumerate(subset) if np.any(r['soft']&(r['fz']>1.))),None)
    if first is None:
        return baseline,None,dict(fit_bearing_samples=0,energy_before_J=0.,energy_after_J=0.)
    # Preserve the earlier measured geometry for state history; no query label enters fitting.
    stop=min(len(subset),first+45);split=min(stop,first+max(1,2*(stop-first)//3))
    fitrows=subset[:split]
    _,X,_,bank=replay(baseline,prior.tau,fitrows)
    mask=np.array([r['soft'] for r in fitrows]);obs=np.array([r['fz'] for r in fitrows])
    design=X[mask]*baseline
    ridge=2.*np.exp(.5*np.tanh(theta[3:]).mean())
    pos=lsq_linear(np.vstack([design,ridge*np.eye(len(baseline))]),
         np.r_[obs[mask],ridge*np.ones(len(baseline))],bounds=(.01,np.inf),method='bvls').x
    c=baseline*pos
    # Compare energy of the *same* mapped state as parameters switch at a publication.
    def energy(coeff,states):
        return sum(.5*(coeff[0]*s.e**2+coeff[1:]@(s.e-s.z)**2)*1e6*.025*THICKNESS*.02**2 for s in states.cells.values())
    remapped=replay(c,prior.tau,fitrows)[3]
    estimate=replay(c,prior.tau,subset[:stop])[0]
    target=np.array([r['fz'] for r in subset[split:stop]])
    m=np.array([r['soft'] for r in subset[split:stop]],bool)
    band=float(np.quantile(np.abs(estimate[split:stop]-target)[m],.95)) if len(m) and m.any() else None
    return c,band,dict(fit_bearing_samples=int((mask&(obs>1.)).sum()),parameter_ratio=pos.tolist(),
                        energy_before_J=energy(baseline,bank),energy_after_same_state_J=energy(c,bank),
                        energy_after_J=energy(c,remapped),remap='replay acquired support with the new spectrum',
                        energy_scope='normal spectrum fit-window diagnostic at stored cell sample times',
                        absolute_support_indices=[first,split,stop],
                        calibration_rmse_N=float(np.sqrt(np.mean((estimate[split:stop]-target)[m]**2))) if len(m) and m.any() else None,
                        interval_calibration='within-support CDF; independent-trajectory coverage reported separately')


class CausalMaterialBelief:
    def __init__(self,banks,visibility,bands,meta,time=0.):
        self.banks,self.visibility,self.bands,self.meta=banks,visibility,bands,meta
        self.time=time;self.target=None;self.n_observed=0
        rmse=[r['calibration_rmse_N'] for r in meta if r.get('calibration_rmse_N') is not None]
        self.calibration_rmse_N=float(np.mean(rmse)) if rmse else None
        digest=hashlib.sha256(b''.join(b.c.tobytes() for b in banks)).hexdigest()[:16]
        self.version='w63-positive-spectrum-v1-'+visibility+'-'+digest
    @classmethod
    def from_support(cls,rows,visibility='shared',theta=None,target=None):
        prior=SpectrumPrior(WEIGHTS,6111)
        theta=np.zeros(6) if theta is None else np.asarray(theta,float)
        if visibility not in ('shared','private','private_per_foot','reset','age_only'):
            raise ValueError(visibility)
        private=visibility in ('private','private_per_foot')
        pars=[fit_spectrum(prior,rows,theta,leg if private else None) if visibility not in ('reset','age_only')
              else (prior.normal_spectrum(.6*np.tanh(theta[:3])),None,dict(online_fit=False))
              for leg in range(4 if private else 1)]
        result=cls([Spectrum(c,prior.tau) for c,_,_ in pars],visibility,[p[1] for p in pars],[p[2] for p in pars])
        result.target=target
        for row in rows:
            result.observe(row)
        return result

    def bank(self,leg):
        return self.banks[leg if len(self.banks)>1 else 0]

    def state(self,leg,key,t):
        b=self.bank(leg)
        if self.visibility=='age_only' and self.target is not None and self.target['release_s'] is not None:
            # Nominal constant initial strain, common public geometry and release time only.
            xy=(np.asarray(key)+.5)*.02
            r=np.asarray(self.target['rectangles'])
            if np.any(np.all((xy>=r[:,:2])&(xy<=r[:,2:]),axis=1)):
                return b.released(np.full_like(b.tau,.0004/THICKNESS),t-self.target['release_s'])
        if self.visibility in ('age_only','reset'): return np.zeros_like(b.tau)
        return b.history(key,t)

    def observe(self,row):
        t=float(row.get('time',self.time));dt=float(row['dt'])
        if self.visibility not in ('reset','age_only'):
            xyz=np.column_stack([row['xy'],row['bottom']]);owners=footprint(xyz)
            for key,(leg,area) in owners.items():
                b=self.bank(leg);z=b.history(key,t)
                alpha=b.tau/(b.tau+dt);weights=b.c[1:]*alpha
                free=weights@z/(b.c[0]+sum(weights));e=-xyz[leg,2]/THICKNESS
                if e>free:
                    b.cells[key]=(alpha*z+(1-alpha)*e,t+dt)
        self.time=t+dt;self.n_observed+=1

    def foot(self,leg,items,dt,at=None):
        t=self.time if at is None else at
        bank=self.bank(leg)
        return FootLaw(bank.c,bank.tau,[self.state(leg,k,t) for k,a in items],[a for k,a in items],
                       dt,self.bands[leg if len(self.banks)>1 else 0])
    def publish(self,xyz,dt):
        owned=footprint(xyz);per=[[] for _ in range(4)]
        for k,(leg,a) in owned.items(): per[leg].append((k,a))
        return [self.foot(i,per[i],dt) if s else None for i,s in enumerate(soft_mask(xyz[:,:2]))]
    def response(self,xy,depth_m,dt,foot,*,at=None):
        f=self.foot(foot,list(patch(np.asarray(xy))),dt,at)
        return dict(force_N=f.forward(depth_m)[0],residual_m=-f.free_height(),tangent_N_m=f.tangent(depth_m),
                    domain_N=f.domain(),uncertainty_N=f.uncertainty_N,version=self.version)


class ProviderControl:
    """Use one branch-private provider for inverse, horizon, current caps and WBC rows."""
    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        provider=getattr(self,'w63_provider',None)
        if provider is None:
            return super().update(t,data,mission,contact,grf,soft,material_info,replan)
        from w62_common import CommonForceControl, force_interval
        if abs(material_info['material_observer'].time-t)>1e-9:
            raise ValueError('Observed and control clock differ')
        self.w62_boundary=material_info['force_boundary_bottom'].copy()
        if t>provider.time+1e-10:
            # The boundary/force available now is the most recently completed observation.
            provider.observe(dict(time=provider.time,dt=t-provider.time,xy=self.w62_boundary[:,:2],
                                  bottom=self.w62_boundary[:,2],soft=soft,fz=grf[:,2]))
        runner=getattr(self,'w63_runner',None)
        if runner is not None and runner.fixed_has_source:
            provider.target=runner.w.registry.public(runner.fixed)
        self.w62_feet=provider.publish(self.w62_boundary,self.cfg['wbc']['dt_s'])
        self.w62_upper=force_interval(self.w62_feet)
        try:
            return super(CommonForceControl,self).update(t,data,mission,contact,grf,soft,material_info,replan)
        finally:
            del self.w62_feet
    def horizon_force_limits(self,foot_plan):
        provider=getattr(self,'w63_provider',None)
        if provider is None:return super().horizon_force_limits(foot_plan)
        from w62_common import force_interval
        memo={self.w62_boundary.tobytes():self.w62_upper};caps=[self.w62_upper]
        for f in foot_plan[1:]:
            b=f.copy();b[:,2]-=self.radius
            key=b.tobytes()
            if key not in memo:
                memo[key]=force_interval(provider.publish(b,self.cfg['wbc']['dt_s']))
            caps.append(memo[key])
        return np.asarray(caps)

