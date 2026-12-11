"""Foot-scale constitutive screening and independent posterior admission."""
from .resident import PLAN,DATA,read
from .tmp import redistribute, ROVER
from .material_fit import evaluate
import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np

def gauge(width,z,force):
    from scipy.optimize import least_squares
    width,z,force=map(np.asarray,(width,z,force))
    if len(np.unique(width))<3 or min(width)<=0 or min(z)<=0 or min(force)<=0: raise ValueError('plate support')
    def residual(x): return (x[0]/width+x[1])*z**x[2]*np.pi*width**2-force
    fit=least_squares(residual,[1e3,1e6,1.],bounds=([-np.inf,0,.1],[np.inf,np.inf,3.]))
    kc,kp,n=fit.x
    if not fit.success or np.min(kc/np.array([.010,.022])+kp)<=0:raise ValueError('invalid foot coefficient')
    return dict(kc=kc,kphi=kp,n=n,rmse_N=float(np.mean(fit.fun**2)**.5))

class Bed:
    """Small-strain cyclic alternative. Separate compaction and transported mass."""
    def __init__(self,p,shape):
        self.p=p
        self.mass=np.full(shape,p['rho']*p['depth_m']*.02**2)
        self.initial=self.mass.copy()
        self.set=np.zeros(shape)
        self.slip=np.zeros(shape+(2,))
        self.previous=np.zeros(shape)
        self.rising=np.zeros(shape,dtype=bool)
        self.cycle_peak=np.zeros(shape)

    def step(self,z,delta,b,dt):
        p=self.p
        k=p['kc']/b+p['kphi']
        if np.any(k<=0) or dt<=0:raise ValueError('invalid constitutive width or clock')
        uplift=(self.mass-self.initial)/(p['rho']*.02**2)
        elastic=np.maximum(0,z+uplift-self.set)
        pz=k*elastic**p['n']
        active=pz>0
        # Signed shear spring and Coulomb return. Reversal first releases stored energy.
        trial=self.slip+delta
        norm=np.linalg.norm(trial,axis=-1)
        limit=p['c_pa']+pz*np.tan(np.deg2rad(p['phi_deg']))
        shear=-limit[...,None]*trial/np.maximum(p['ks_m'],norm)[...,None]
        shear[~active]=0.
        self.slip=np.where(active[...,None],trial*np.minimum(1.,p['ks_m']/np.maximum(1.e-15,norm))[...,None],0.)
        self.cycle_peak=np.maximum(self.cycle_peak,elastic)
        unload=(elastic<self.previous)&self.rising&(self.cycle_peak>0)
        self.rising=np.where(elastic==self.previous,self.rising,elastic>self.previous)
        # One plastic correction at the turning point. Later equal-depth cycles approach a plateau.
        plastic=np.where(unload,p['compact']*self.cycle_peak*np.exp(-self.set/p['scale_m']),0.)
        self.set+=plastic
        self.cycle_peak=np.where(unload|~active,0.,self.cycle_peak)
        self.cycle_peak=np.where((elastic<=self.previous)&~unload,0.,self.cycle_peak)
        self.previous=elastic
        moved=p['transport']*plastic*p['rho']*.02**2
        self.mass=redistribute(self.mass,moved)
        return pz,shear

def cycles():
    # Manufactured regression constants have no evidential role in M2.
    p=dict(kc=200,kphi=2.e6,n=1.1,c_pa=0.,phi_deg=30.,ks_m=.005,rho=2200.,depth_m=.088,
           compact=.16,scale_m=.006,transport=.15)
    bed=Bed(p,(7,7)); hist=[]; loops=[]; reversal=[]
    for _ in range(5):
        depth=np.r_[np.linspace(0,.012,101),np.linspace(.012,0,101)[1:]]
        force=[]
        for i,d in enumerate(depth):
            z=np.zeros((7,7)); z[3,3]=d
            u=np.zeros((7,7,2)); u[3,3,0]=.0002 if i<100 else -.0002
            f,t=bed.step(z,u,.016,.0002)
            force.append(f[3,3]);reversal.append(t[3,3,0])
        loops.append(float(np.trapz(force,depth)))
        hist.append(float(bed.set[3,3]))
    inc=np.diff([0,*hist])
    mass=abs(bed.mass.sum()/bed.initial.sum()-1)
    return dict(ok=True,passed=bool(min(loops)>=0 and min(inc)>0 and max(np.diff(inc))<=0 and
                mass<1e-12 and min(reversal)<0<max(reversal)),m2=False,residual_m=hist,
                normal_loss_J_m2=loops,mass_error=mass,scope='manufactured cycle, no calibrated terrain')

def register():
    cfg=read(PLAN/'calibration.json')
    valid=[]
    for name,x in cfg['soils'].items():
        if not x.get('source_sha256') or not x.get('observations'):continue
        path=PLAN/x['observations']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=x['source_sha256']:raise ValueError('material evidence')
        with np.load(path,allow_pickle=False) as a:
            fit=gauge(a['radius_m'],a['depth_m'],a['normal_N'])
            valid.append(dict(name=name,**fit))
    return dict(ok=True,passed=len(valid)==3,identified=valid,reason='independent foot-scale preparations required' if len(valid)!=3 else None,
                invalid_vehicle_width_mm=-1000*ROVER.kc/ROVER.kphi)

def posterior():
    items=[]
    for name,x in read(PLAN/'calibration.json')['soils'].items():
        q=PLAN/x['bank']
        if hashlib.sha256(q.read_bytes()).hexdigest()!=x['bank_sha256']:raise ValueError('sealed holdout')
        with np.load(q,allow_pickle=False) as a:
            items.append(evaluate(a,'negative_shear'))
    return dict(ok=True,passed=len(items)==3 and all(x['metric_passed'] for x in items),held=items)

if __name__=='__main__':
    print(json.dumps({'cycles':cycles,'register':register,'posterior':posterior}[sys.argv[1]](),allow_nan=False))
