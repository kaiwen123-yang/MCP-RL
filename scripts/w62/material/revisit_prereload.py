"""At the last published 8-ms frame before a scored RR reload, project measured sole velocity."""
import numpy as np
from w61.material.forefoot import Embedding,FrozenPANN
from w61.joint.heads import MaterialHead
from tm02.w61_material import MaterialResponse
from tm02.w61_material_columns import FamilyColumns
from w62.material.robot_compare import WEIGHTS
from w62.material.revisit_data import STORE,SPEC,DT,KEY,footprint,soft_mask,read,write
from w62.material.revisit_models import FootKV,SpectrumField,TensorColumns


def restore(name,meta,vis):
    if name=='ordinary_KV':return FootKV(meta['coefficients'])
    if name=='frozen_PANN':return TensorColumns(FrozenPANN().law)
    if name in ('embedding','conditional_lowrank'):
        model=(Embedding if name=='embedding' else MaterialHead)(WEIGHTS,6111)
        return TensorColumns(FamilyColumns(MaterialResponse(model.coefficients(np.asarray(meta['code'])),model.tau,model.strain_scale)),True)
    return SpectrumField(meta['coefficients_MPa'],meta['tau_s'],vis)


def estimate(path,tag):
    baseline=read(path/(tag+'.json'));src=read(path/'source.json');pairs=src['pairs']
    if not pairs:return []
    observations=np.load(path/'observations.npz')
    t,xyz,vel,f=(observations[k] for k in ('t','xyz','velocity','Fz'))
    model=restore(baseline['method'],baseline['fit'],baseline['visibility'])
    arrival={}
    for pair in pairs:
        arrival.setdefault(int(np.searchsorted(t,pair['target_s']-1e-8)),[]).append(pair)
    out=[]
    for i in range(max(arrival)+1):
        for pair in arrival.get(i,[]):
            last=i-1;age=pair['target_s']-t[last];exact_xyz=np.asarray(pair['reload_measurement']['sole'])
            exact_check=model.value(exact_xyz,age)[0][3]
            recorded=next(r['predicted_RR_N'] for r in baseline['pairs'] if r['RR_id']==pair['target_id'])
            if abs(exact_check-recorded)>1e-5:raise ValueError('Frozen event replay differs from original estimator')
            pose=xyz[last]+vel[last]*age
            gridpose=xyz[last]+vel[last]*DT
            pre,cell,_=model.value(pose,age);pregrid,_,_=model.value(gridpose,DT)
            owner=footprint(pose).get(KEY)
            mask=bool(soft_mask(pose[:,:2])[3]);gmask=bool(soft_mask(gridpose[:,:2])[3])
            out.append(dict(RR_id=pair['target_id'],last_observed_clock_s=float(t[last]),last_observed_RR_Fz_N=float(f[last,3]),
                time_to_actual_arrival_s=float(age),predicted_RR_N_at_actual_clock=float(pre[3]) if mask else None,
                predicted_target_cell_N_at_actual_clock=float(cell) if cell is not None and mask else None,
                prior_only_forecast_owned_area_at_actual_clock_mm2=1e6*owner[1] if owner is not None and owner[0]==3 else 0.,
                predicted_RR_N_fixed_next_8ms=float(pregrid[3]) if gmask else None,observed_RR_N_fixed_next_8ms=float(f[i,3]),
                fixed_grid_clock_s=float(t[i]),predicted_free_cell_mm_fixed_next_8ms=None if model.free_target(DT) is None else 1000*model.free_target(DT),
                measured_RR_N_at_actual_clock=pair['reload_measurement']['measured_Fz_N'][3],
                last_observed_RR_bottom_m=float(xyz[last,3,2]),last_observed_RR_velocity_m_s=vel[last,3].tolist(),
                geometric_prediction_at_actual_clock=mask,geometric_prediction_fixed_clock=gmask))
        model.advance(xyz[i],DT)
    return out


if __name__=='__main__':
    for source in SPEC['windows']:
        path=STORE/source['id']
        observations={}
        for tag in [*SPEC['methods'],'world_response-private','world_response-reset']:
            observations[tag]=estimate(path,tag)
        write(path/'prereload.json',observations)
        print(source['id'],len(observations['world_response']),flush=True)

