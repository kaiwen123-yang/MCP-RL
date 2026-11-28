"""Batch-preserving optimizations of the frozen world-column and support-reference calls."""
import math
import numpy as np
from scipy.optimize import brentq
from tm02.s1_contact import StanceReferenceInfeasible
from tm02.reference import IntegrationFailure
from tm02.s1_material_prediction import owned_columns
from s1_w60_cpu_observer import grow_cells

WEIGHT=np.array([1.,2.])

def footprint(ground,xy,create=True):
    if not ground.interior(xy):
        return [],[]
    cell=ground.cell
    x,y=map(float,xy[:2])
    half=float(ground.half)
    lx,hx,ly,hy=x-half,x+half,y-half,y+half
    firstx,lastx=math.floor(lx/cell),math.floor(hx/cell)
    firsty,lasty=math.floor(ly/cell),math.floor(hy/cell)
    ys=[(iy,max(0.,min(hy,(iy+1)*cell)-max(ly,iy*cell))) for iy in range(firsty,lasty+1)]
    keys=[];areas=[]
    for ix in range(firstx,lastx+1):
        dx=max(0.,min(hx,(ix+1)*cell)-max(lx,ix*cell))
        for iy,dy in ys:
            area=dx*dy
            if area and (create or (ix,iy) in ground.ids):
                keys.append((ix,iy));areas.append(area)
    fresh=[key for key in keys if key not in ground.ids]
    if fresh:
        grow_cells(ground,fresh)
        if ground.prediction_steps is not None:
            ground.prediction_last=np.r_[ground.prediction_last,np.full(len(fresh),len(ground.prediction_steps))]
    cells=[ground.ids[key] for key in keys]
    ground.advance_prediction_query(cells)
    return cells,areas


def reference_step(law,eprev,qprev,normal,dt,displacement):
    n=len(normal)
    if n==0:
        return eprev.copy(),qprev.copy(),np.empty((0,2)),np.empty(0)
    all_free=not displacement.any()
    zero_free=all_free and not normal.any()
    fixed=not all_free and displacement.all()
    # Compare the actual material coefficients and signed input bytes. All rows
    # still perform the same synchronized Newton and line-search iterations.
    material=(law.ce.tobytes(),law.co.tobytes(),law.ct.tobytes(),law.v.tobytes(),
              law.mixed_map.tobytes(),law.free_map.tobytes(),law.a,law.o)
    key=(material,n,dt,qprev.tobytes(),normal.tobytes()) if zero_free else None
    earlier=getattr(law,'_w61_free_result',None)
    if key is not None and earlier is not None and earlier[0]==key:
        return tuple(a.copy() for a in earlier[1])
    common=getattr(law,'_w61_maps',None)
    if common is None:
        common={};law._w61_maps=common
    mode='free' if all_free else ('fixed' if fixed else 'mixed')
    cached=common.get(mode)
    if mode!='mixed' and cached is not None and cached[:2]==(material,n):
        maps,derivative=cached[2:]
    else:
        maps=np.where(displacement[:,None,None],law.mixed_map,law.free_map)
        derivative=np.einsum('ij,njk->nik',law.co,maps-np.eye(2))
        if mode!='mixed':common[mode]=(material,n,maps,derivative)
    if not fixed:
        origin_free=np.linalg.solve(law.ct,np.vstack((normal,np.zeros(n)))).T
    if not all_free:
        origin_fixed=np.column_stack((normal,-law.ct[1,0]/law.ct[1,1]*normal))
    if all_free:
        # The original np.where returns a fresh C-contiguous array, also for n=1.
        origin=np.ascontiguousarray(origin_free)
    elif fixed:
        origin=origin_fixed
    else:
        origin=np.where(displacement[:,None],origin_fixed,origin_free)
    def evaluate(q):
        e=origin+np.einsum('nij,nj->ni',maps,q)
        s=(e-q)@law.co.T
        g=(1-law.o)*np.exp(-np.sum(s*s*WEIGHT,axis=1)/law.a**2)
        visc=(q-qprev)@law.v.T/dt
        return (g+law.o)[:,None]*visc-s,e,s,g,visc
    q=qprev.copy()
    r,e,s,g,visc=evaluate(q)
    for iteration in range(31):
        err=np.max(np.abs(r),axis=1)
        if np.max(err)<=1e-8:
            values=(e,q,e@law.ce.T+(e-q)@law.co.T,err)
            if key is not None:law._w61_free_result=(key,tuple(a.copy() for a in values))
            return values
        if iteration==30 or not np.all(np.isfinite(r)):
            raise IntegrationFailure(-1,np.max(err),iteration)
        df=-2*g[:,None]*np.einsum('ni,nij->nj',s*WEIGHT,derivative)/law.a**2
        jac=(g+law.o)[:,None,None]*law.v[None]/dt+visc[:,:,None]*df[:,None,:]-derivative
        change=np.linalg.solve(jac,-r[...,None])[...,0]
        alpha=np.ones(n);merit=np.sum(r*r,axis=1)
        for backtrack in range(16):
            candidate=q+alpha[:,None]*change
            r,e,s,g,visc=evaluate(candidate)
            reject=(np.sum(r*r,axis=1)>(1-1e-4*alpha)*merit)&(err>1e-8)
            if not np.any(reject):break
            alpha[reject]*=.5
        q=candidate


def support_reference(ground,feet,leg,target,measured,dt):
    branch=ground.clone()
    ids,area=owned_columns(branch,feet,np.argsort(feet[:,2],kind='stable'))[leg]
    e,q=branch.e[ids],branch.q[ids]
    fixed=np.ones(len(ids),bool)
    free=None
    trials={}
    def inverse(load):
        nonlocal free
        if load<0 or not np.isfinite(load):
            raise StanceReferenceInfeasible(dict(reason='invalid_normal_request',requested_force_N=float(load)))
        if not len(ids):
            if load>0:raise StanceReferenceInfeasible(dict(reason='positive_load_without_owned_area',requested_force_N=float(load)))
            return 0.,0.
        if free is None:free=branch.law.step(e,q,np.zeros(len(ids)),dt,~fixed)[0][:,0]
        lower=float((-branch.h*free).min())
        if load==0:return lower,0.
        def trial(delta):
            encoded=np.float64(delta).tobytes()
            if encoded not in trials:
                boundary=-delta/branch.h
                ee,_,stress,_=branch.law.step(e,q,np.full(len(ids),boundary),dt,fixed)
                active=boundary<=free
                pressure=np.where(active,np.maximum(-stress[:,0],0),0.)
                if hasattr(branch,'w59_reload_contact'):
                    index,gain=branch.w59_reload_contact
                    pressure=np.where(ids==index,gain*pressure,pressure)
                trials[encoded]=ee,active,np.dot(area,pressure)*1e6*branch.gamma
            return trials[encoded]
        def residual(delta):return float(trial(delta)[2]-load)
        upper=branch.h*.02
        if residual(upper)<0:
            raise StanceReferenceInfeasible(dict(reason='requested_load_exceeds_material_domain',requested_force_N=float(load),dt_s=dt))
        delta=brentq(residual,lower,upper,xtol=1e-13,rtol=1e-13)
        ee,active,_=trial(delta)
        if np.any(np.abs(ee[active])>.02):
            raise StanceReferenceInfeasible(dict(reason='principal_strain_outside_material_domain',requested_force_N=float(load)))
        return delta,residual(delta)
    d1,r1=inverse(target);d0,r0=inverse(measured)
    details={}
    if hasattr(ground,'w59_reload_contact'):
        i,g=ground.w59_reload_contact
        details=dict(published_reload_column=int(i),published_positive_contact_gain=float(g))
    return d0-d1,dict(**details,measured_N=measured,target_N=target,measured_delta_m=d0,target_delta_m=d1,
                      measured_residual_N=r0,target_residual_N=r1,owned_area_m2=float(area.sum()))


def install():
    from tm02.s1_contact import Ground
    from tm02.s1_material import ReferenceColumns
    import s1_w56_f_r58_backend as controller
    Ground.footprint=footprint
    ReferenceColumns.step=reference_step
    controller.normal_reference=support_reference
