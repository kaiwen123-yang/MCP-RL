"""Report fit-only normal-response excitation and the measured-force persistence comparison."""
import time

import numpy as np
from w61.material.forefoot import Embedding
from w61.joint.heads import MaterialHead
from w62.material.belief import SpectrumPrior,replay
from w62.material.robot_compare import WEIGHTS
from w62.material.revisit_data import STORE,SPEC,DT,soft_mask,read,write
from w62.material.revisit_score import summary


def measure(path):
    start=time.monotonic();o=np.load(path/'observations.npz');tr=o['xyz'];fz=o['Fz'];soft=soft_mask(tr[:,:,:2])
    first=np.flatnonzero(soft.any(1))[0];ix=np.arange(first,first+30)
    rows=[dict(xy=tr[i,:,:2],bottom=tr[i,:,2],soft=soft[i],fz=fz[i],dt=DT) for i in ix]
    active=soft[ix];estimates={}
    p=SpectrumPrior(WEIGHTS,6111)
    for method in SPEC['methods']:
        fitted=read(path/(method+'.json'))['fit']
        if method=='frozen_PANN':
            estimates[method]=dict(fitted_dimensions=0,condition='frozen neural law');continue
        if method=='ordinary_KV':
            d=-tr[ix,:,2];v=np.diff(d,axis=0,prepend=d[:1])/DT
            J=np.stack([np.maximum(d,0.),v],-1)[active&(d>0)]
        elif method=='spectrum_nnls':
            _,design,_,_=replay(fitted['coefficients_MPa'],np.asarray(fitted['tau_s']),rows)
            J=design[active]
        else:
            code=np.asarray(fitted['code'])
            if method=='world_response':
                def force(c):return replay(p.normal_spectrum(c),p.tau,rows)[0]
            else:
                model=(Embedding if method=='embedding' else MaterialHead)(WEIGHTS,6111)
                def force(c):return model.predict(c,rows)
            J=np.stack([((force(code+.008*e)-force(code-.008*e))/.016)[active] for e in np.eye(3)],axis=1)
        norms=np.linalg.norm(J,axis=0);normalized=J[:,norms>0]/norms[norms>0]
        singular=np.linalg.svd(normalized,compute_uv=False)
        estimates[method]=dict(fitted_dimensions=int(J.shape[1]),observed_force_coordinates=int(J.shape[0]),
              nonzero_column_count=int((norms>0).sum()),numeric_rank=int(np.linalg.matrix_rank(normalized)),
              unit_column_singular_values=singular.tolist(),smallest_to_largest=float(singular[-1]/singular[0]) if singular[0]>0 else None)
    di=np.load(path/'diagnostics.npz');probe=di['probe_rows']
    mask=soft[probe]&(fz[probe]>1.)
    pred=np.load(path/'world_response-prediction.npz')['forecast_Fz']
    common=mask&np.isfinite(pred)
    earlier=fz[probe-1]
    return dict(support_frames=30,calibration_excluded=True,query_excluded=True,local_estimator_sensitivity=estimates,
         separate_diagnostic_cpu_wall_s=time.monotonic()-start,prior_Fz_persistence_on_actual_bearing_N=summary(earlier[mask],fz[probe][mask]),
         prior_Fz_persistence_on_common_forecast_bearing_N=summary(earlier[common],fz[probe][common]),
         interpretation="Unit-column local force-response Jacobian or final conditional design for NNLS, computed on the original support and frozen fit without another update; numerical rank and singular spread do not establish physical modulus identification.")


if __name__=='__main__':
    for item in SPEC['windows']:
        p=STORE/item['id'];d=measure(p);write(p/'support-information.json',d)
        print(item['id'],d['prior_Fz_persistence_on_common_forecast_bearing_N']['RMSE'],flush=True)

