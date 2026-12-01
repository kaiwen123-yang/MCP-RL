"""Check actual fixed-parameter normal-spectrum work identities on the measured W62 paths."""
import numpy as np
from w62.material.belief import SpectrumPrior,WorldBelief,patch
from w62.material.robot_compare import WEIGHTS
from w62.material.revisit_data import STORE,SPEC,DT,soft_mask,read,write


def stored(c,e,z):
    return float(.5*c[0]*e**2+.5*c[1:]@((e-z)**2))


def run(path):
    source=read(path/'source.json');fit=read(path/'world_response.json')['fit']
    c=np.asarray(fit['coefficients_MPa']);tau=np.asarray(fit['tau_s'])
    prior=SpectrumPrior(WEIGHTS,6111).normal_spectrum(np.zeros(3))
    bank=WorldBelief(c,tau)
    obs=np.load(path/'observations.npz');xyz=obs['xyz'];soft=soft_mask(xyz[:,:,:2])
    counts=0;losses=[];numerical=[];residual=[];free_changes=[]
    fit_storage=[]
    for i,r in enumerate(xyz):
        before={}
        for leg in np.flatnonzero(soft[i]):
            for key,_ in patch(r[leg,:2]):
                s=bank.cells.get(key)
                if s is None:z=np.zeros_like(tau);e=0.
                else:
                    gap=bank.time-s.time;z=bank.released(s.z,gap)
                    e=s.e if gap<=1.e-12 else float(c[1:]@z/c.sum())
                    if gap>1.e-12 and i>=source['support_frames']:
                        # Includes instantaneous unloading and continuous zero-traction relaxation.
                        free_changes.append(stored(c,e,z)-stored(c,s.e,s.z))
                before[key]=(e,z)
        t=bank.time
        bank.observe(dict(soft=soft[i],xy=r[:,:2],bottom=r[:,2],dt=DT))
        if i+1==source['support_frames']:
            for s in bank.cells.values():
                gap=bank.time-s.time;z=bank.released(s.z,gap);e=s.e if gap<=1e-12 else float(c[1:]@z/c.sum())
                fit_storage.append(stored(c,e,z)-stored(prior,e,z))
        if i<source['support_frames']:continue
        for key,(e0,z0) in before.items():
            s=bank.cells.get(key)
            if s is None or s.time<t+DT-1.e-12:continue
            e1,z1=s.e,s.z;dz=z1-z0;de=e1-e0
            sigma=c[0]*e1+c[1:]@(e1-z1)
            physical=float((c[1:]*tau)@(dz**2)/DT)
            implicit=float(.5*c[0]*de**2+.5*c[1:]@((de-dz)**2))
            balance=sigma*de-(stored(c,e1,z1)-stored(c,e0,z0))-physical-implicit
            losses.append(physical);numerical.append(implicit);residual.append(abs(float(balance)));counts+=1
    return dict(case=source['window'],fixed_coefficients_MPa=c.tolist(),positive_relaxation_times_s=tau.tolist(),
        observable_normal_sensitivity_singular_values=fit['response_singular_values'],loaded_cell_updates=counts,
        analytical_viscous_loss_min_MPa=float(np.min(losses)),analytical_viscous_loss_negative_count=sum(v<0 for v in losses),
        backward_euler_increment_loss_min_MPa=float(np.min(numerical)),max_abs_fixed_c_work_balance_residual_MPa=float(max(residual)),
        free_continuations=len(free_changes),max_free_stored_energy_increase_MPa=float(max(free_changes,default=0)),
        prior_to_fitted_same_inferred_state_delta_at_support_end_MPa_per_cell=dict(count=len(fit_storage),
            min=float(min(fit_storage)),max=float(max(fit_storage))),
        interpretation='Constitutive energy densities for individual modeled columns, not battery energy or summed robot work. The coefficient comparison holds the same e,z fixed and does not assert dissipation across parameter jumps.')


if __name__=='__main__':
    for w in SPEC['windows']:
        path=STORE/w['id'];v=run(path);write(path/'fixed-c-energy.json',v)
        print(w['id'],v['loaded_cell_updates'],v['max_abs_fixed_c_work_balance_residual_MPa'],flush=True)

