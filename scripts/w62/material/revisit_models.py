"""Six support-only material maps. Trial force probes read a snapshot without changing any history."""
import numpy as np
from scipy.optimize import lsq_linear

from tm02.w61_material import MaterialResponse
from tm02.w61_material_columns import FamilyColumns,ColumnHistory
from w61.material.forefoot import Embedding,FrozenPANN
from w61.joint.heads import MaterialHead
from w62.material.belief import SpectrumPrior,WorldBelief,fit,patch,SCALE,THICKNESS
from w62.material.robot_compare import fit_family,WEIGHTS
from w62.material.revisit_data import soft_mask,footprint,KEY,DT


class TensorColumns:
    """Causal area ownership and the existing two-principal-strain constitutive solver."""
    def __init__(self,law,full_family=False):
        self.law=law;self.family=full_family
        self.keys={}
        self.e=np.zeros((0,2));self.q=np.zeros((0,len(law.response.tau),2)) if full_family else np.zeros((0,2))

    def unpack(self,keys):
        e=np.zeros((len(keys),2));q=np.zeros((len(keys),*self.q.shape[1:]))
        i=np.array([self.keys.get(k,-1) for k in keys],dtype=int); ok=i>=0
        e[ok]=self.e[i[ok]];q[ok]=self.q[i[ok]]
        return e,q

    def material(self,e,q,bottom,areas,dt):
        if self.family:
            updated,force,_=self.law.contact(ColumnHistory(e,q),bottom,areas,dt)
            return updated.strain,updated.branch_strain,force
        free,freeq,_,_=self.law.step(e,q,np.zeros(len(e)),dt,np.zeros(len(e),bool))
        fixed=(areas>0)&(bottom/THICKNESS<=free[:,0])
        ids=np.flatnonzero(fixed)
        force=np.zeros(len(e))
        if len(ids):
            load,loadq,stress,_=self.law.step(e[ids],q[ids],bottom[ids]/THICKNESS,dt,np.ones(len(ids),bool))
            positive=stress[:,0]<0
            active=ids[positive]
            free[active]=load[positive];freeq[active]=loadq[positive]
            force[active]=-SCALE*areas[active]*stress[positive,0]
        return free,freeq,force

    def value(self,xyz,dt,depth=None):
        owned=footprint(xyz);force=np.zeros(4);peak=np.full(4,np.nan);cell=0.
        if not owned:return force,cell,peak
        keys=list(owned);legs=np.array([owned[k][0] for k in keys]);areas=np.array([owned[k][1] for k in keys])
        e,q=self.unpack(keys)
        bottom=xyz[legs,2] if depth is None else -np.asarray(depth)[legs]
        ef,_,local=self.material(e,q,bottom,areas,dt)
        force=np.bincount(legs,weights=local,minlength=4)
        for leg in set(legs):
            peak[leg]=np.max(np.abs(ef[(legs==leg)&(local>0)]),initial=0.)
        if KEY in owned:cell=float(local[keys.index(KEY)])
        return force,cell,peak

    def free_target(self,dt):
        if KEY not in self.keys:return 0.
        ix=self.keys[KEY]
        if self.family:
            hist=ColumnHistory(self.e[ix:ix+1],self.q[ix:ix+1])
            free=self.law.step(hist,np.zeros(1),dt,np.zeros(1,bool))[0].strain
        else:free=self.law.step(self.e[ix:ix+1],self.q[ix:ix+1],np.zeros(1),dt,np.zeros(1,bool))[0]
        return float(-THICKNESS*free[0,0])

    def advance(self,xyz,dt):
        m=footprint(xyz)
        new=[k for k in m if k not in self.keys]
        n=len(self.keys)
        if new:
            self.keys.update({k:n+i for i,k in enumerate(new)})
            self.e=np.concatenate((self.e,np.zeros((len(new),2))))
            self.q=np.concatenate((self.q,np.zeros((len(new),*self.q.shape[1:]))))
        n=len(self.keys)
        if not n:return np.zeros(4)
        b=np.zeros(n);a=np.zeros(n)
        idx=np.array([self.keys[k] for k in m],int);legs=np.array([m[k][0] for k in m],int)
        if len(idx):
            b[idx]=xyz[legs,2];a[idx]=[v[1] for v in m.values()]
        self.e,self.q,local=self.material(self.e,self.q,b,a,dt)
        return np.bincount(legs,weights=local[idx],minlength=4)


class SpectrumField:
    def __init__(self,c,tau,visibility='shared'):
        self.c=np.array(c);self.tau=np.array(tau);self.visibility=visibility
        self.banks=[WorldBelief(c,tau) for _ in range(4 if visibility=='private' else 1)]

    def bank(self,leg):
        return self.banks[leg] if self.visibility=='private' else self.banks[0]

    def value(self,xyz,dt,depth=None):
        force=np.zeros(4);cell=0.;peak=np.full(4,np.nan);owned=footprint(xyz)
        for leg in np.flatnonzero(soft_mask(xyz[:,:2])):
            dep=-xyz[leg,2] if depth is None else depth[leg];bank=self.bank(leg)
            out=bank.response(xyz[leg,:2],dep,dt,leg)
            force[leg]=out["force_N"];peak[leg]=abs(dep/THICKNESS) if force[leg]>0 else 0.
            if KEY in owned and owned[KEY][0]==leg:
                alpha=self.tau/(self.tau+dt);s=bank.cells.get(KEY)
                z=bank.released(s.z,bank.time-s.time) if s is not None else np.zeros_like(alpha)
                pressure=SCALE*((self.c[0]+self.c[1:]@alpha)*dep/THICKNESS-(self.c[1:]*alpha)@z)
                cell=owned[KEY][1]*max(0.,pressure)
        return force,float(cell),peak

    def free_target(self,dt):
        bank=self.bank(3);s=bank.cells.get(KEY)
        if s is None:return 0.
        z=bank.released(s.z,bank.time+dt-s.time)
        return THICKNESS*float(self.c[1:]@z/self.c.sum())

    def advance(self,xyz,dt):
        soft=soft_mask(xyz[:,:2]);row=dict(soft=soft,xy=xyz[:,:2],bottom=xyz[:,2],dt=dt)
        if self.visibility=='shared':return self.banks[0].observe(row)[0]
        if self.visibility=='reset':
            force=self.value(xyz,dt)[0];self.banks[0].time+=dt
            return force
        force=np.zeros(4)
        for leg,bank in enumerate(self.banks):
            m=np.zeros(4,dtype=bool);m[leg]=soft[leg]
            force[leg]=bank.observe(dict(row,soft=m))[0][leg]
        return force


class FootKV:
    def __init__(self,params):
        self.params=np.asarray(params);self.prev=None

    def value(self,xyz,dt,depth=None):
        d=-xyz[:,2] if depth is None else np.asarray(depth)
        rate=(d-self.prev)/dt if self.prev is not None else np.zeros(4)
        f=np.where((d>0)&soft_mask(xyz[:,:2]),np.maximum(self.params[0]*d+self.params[1]*rate,0.),0.)
        return f,None,np.where(soft_mask(xyz[:,:2]),np.maximum(d,0.)/THICKNESS,np.nan)

    def free_target(self,dt):return None

    def advance(self,xyz,dt):
        f=self.value(xyz,dt)[0];self.prev=-xyz[:,2].copy();return f


def identify(method,rows):
    if method=='ordinary_KV':
        d=-np.asarray([r['bottom'] for r in rows]);v=np.diff(d,axis=0,prepend=d[:1])/DT
        x=np.stack((np.maximum(d,0.),v),-1);soft=np.asarray([r['soft'] for r in rows]);f=np.asarray([r['fz'] for r in rows])
        use=soft&(d>0)
        coeff=lsq_linear(x[use],f[use],bounds=(0,np.inf),method='bvls').x
        return FootKV(coeff),dict(coefficients=coeff.tolist(),identification='bounded least squares on 30 common frames')
    if method=='frozen_PANN':
        return TensorColumns(FrozenPANN().law),dict(identification='frozen native PANN, no parameter update')
    if method in ('embedding','conditional_lowrank'):
        network=(Embedding if method=='embedding' else MaterialHead)(WEIGHTS,6111)
        c=fit_family(network,rows)
        law=FamilyColumns(MaterialResponse(network.coefficients(c),network.tau,network.strain_scale))
        return TensorColumns(law,True),dict(code=c.tolist(),weights_id=network.name,identification='2 common Gauss-Newton steps')
    prior=SpectrumPrior(WEIGHTS,6111)
    bank,meta=fit(prior,rows,'spectrum_nnls' if method=='spectrum_nnls' else 'response',steps=2)
    return SpectrumField(bank.c,bank.tau),dict(meta,identification='2 original spectrum updates',tau_s=bank.tau.tolist())

