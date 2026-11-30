"""Published-state force interval and inverse for the same owned world-column footprint."""
import numpy as np
from scipy.optimize import brentq

from tm02.s1_contact import StanceReferenceInfeasible
from tm02.s1_material_prediction import owned_columns


class FootForce:
    def __init__(self, ground, owned, dt):
        self.ground, self.dt = ground, dt
        self.ids, self.area = owned
        self.e, self.q = ground.e[self.ids], ground.q[self.ids]
        self.fixed = np.ones(len(self.ids), bool)
        self.probes = {}
        self.lower = self.upper = 0.
        self.minimum = self.maximum = 0.
        if not len(self.ids):
            self.tolerance = 0.
            return
        self.free = ground.law.step(self.e,self.q,np.zeros(len(self.ids)),dt,~self.fixed)[0][:,0]
        self.lower = float((-ground.h*self.free).min())
        self.upper = float(ground.h*.02)
        if self.lower > self.upper:
            self.fail('published_free_boundary_outside_strain_domain',None)
        self.minimum = self.forward(self.lower)[0]
        if self.forward(self.upper)[1] > .02:
            # The existing material domain applies to every active principal component.
            self.upper = brentq(lambda d:self.forward(d)[1]-.02,self.lower,self.upper,xtol=1e-15)
            self.upper = np.nextafter(self.upper, self.lower)
        self.maximum = self.forward(self.upper)[0]
        # Original native stress-equation tolerance (MPa) converted over owned area to N.
        self.tolerance = float(1e-8*1e6*ground.gamma*self.area.sum()+
                               32*np.finfo(float).eps*max(1.,abs(self.maximum)))
        if not (np.isfinite([self.minimum,self.maximum]).all() and
                self.minimum <= self.tolerance and self.maximum >= self.minimum-self.tolerance):
            self.fail('published_force_endpoints_inconsistent',None)

    def forward(self, delta):
        if delta not in self.probes:
            g=self.ground
            b=-delta/g.h
            strain,_,stress,_=g.law.step(self.e,self.q,np.full(len(self.ids), b),self.dt,self.fixed)
            contact=b<=self.free
            pressure=np.where(contact,np.maximum(-stress[:,0],0.),0.)
            if hasattr(g,'w59_reload_contact'):
                i,gain=g.w59_reload_contact
                pressure=np.where(self.ids==i,gain*pressure,pressure)
            f=float(self.area@pressure*1e6*g.gamma)
            peak=float(np.max(np.abs(strain[contact]),initial=0.))
            self.probes[delta]=(f,peak)
        return self.probes[delta]

    def fail(self, reason, load):
        raise StanceReferenceInfeasible(dict(reason=reason,requested_force_N=load,
            force_lower_N=self.minimum,force_upper_N=self.maximum,
            lower_delta_m=self.lower,upper_delta_m=self.upper,owned_area_m2=float(self.area.sum()),
            owned_ids=self.ids.tolist(),published_e=self.e.tolist(),published_q=self.q.tolist(),dt_s=self.dt))

    def inverse(self, load, role):
        if not np.isfinite(load) or load < 0:
            self.fail(role+'_invalid_normal_request',float(load))
        if abs(load-self.minimum) <= self.tolerance:
            return self.lower, self.minimum-load
        if abs(load-self.maximum) <= self.tolerance:
            return self.upper, self.maximum-load
        if not self.minimum < load < self.maximum:
            self.fail('reference_material_infeasible' if role=='target' else 'observed_force_outside_belief',float(load))
        delta=brentq(lambda d:self.forward(d)[0]-load,self.lower,self.upper,xtol=1e-13,rtol=1e-13)
        actual,strain=self.forward(delta)
        if strain > .02:
            self.fail(role+'_principal_strain_outside_material_domain',float(load))
        return delta,actual-load


def published_feet(observer, xyz, dt):
    """Rigid feet have no material bound. Unknown soft cells start with nominal virgin c and zero z."""
    ground=observer.ground
    soft=[ground.soft(xy[:2]) for xy in xyz]
    if not any(soft):
        return [None]*4
    # Geometry creation and prediction never update the published observer. All four
    # feet take part in the exact original lowest-sole ownership rule.
    branch=ground.clone()
    owners=owned_columns(branch,xyz,np.argsort(xyz[:,2],kind='stable'))
    return [FootForce(branch,owners[i],dt) if soft[i] else None for i in range(4)]
