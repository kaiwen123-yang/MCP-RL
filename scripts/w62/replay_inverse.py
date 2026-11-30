"""Reconstruct the five final M1 publications from the saved 5 kHz robot measurements on D57."""
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from s1_w57_material import W57MaterialObserver
from tm02.s1_contact import Ground
from w62_material_force import published_feet

RAW=Path('/root/autodl-tmp/MCP-RL-w61-learning/work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01/final-originals')
RESULT=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control/replay-inverse'


def digest(p):
    with p.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def run(run_id,entry):
    error=entry['errors'][0]
    raw=RAW/run_id
    source=json.loads((raw/'cpu-implementation.json').read_text())
    binary=Path(source['binary'])
    if digest(binary)!=source['sha256']:
        raise ValueError('W61 recorded native image mismatch')
    old=Path(source['registered_build']).parent/'physics.py'
    if digest(old)!=source['physics_sha256']:
        raise ValueError('W61 recorded footprint/inverse mismatch')
    impl=importlib.util.spec_from_file_location('w61_saved_physics',old)
    module=importlib.util.module_from_spec(impl);impl.loader.exec_module(module)
    Ground.footprint=module.footprint
    params=json.loads((ROOT/'experiments/tm02/r2-multihistory.json').read_text())['reference_material']['parameters']
    obs=W57MaterialObserver(params,ROOT/'work/assets/B_random1000--ideal-potentials.npz',mode='M1')
    lib=ctypes.CDLL(str(binary))
    lib.w61_column_workers.argtypes=[ctypes.c_int];lib.w61_column_workers(1)
    for name in ('w60_step','w60_recovery','w60_packet','w57_packet'):
        prev=getattr(obs.native if name=='w57_packet' else obs.ground.law.lib,name)
        fn=getattr(lib,name);fn.argtypes=prev.argtypes;fn.restype=prev.restype
    obs.native=obs.ground.law.lib=lib
    count=0
    for p in sorted(raw.glob('material-[0-9]*.npz')):
        with np.load(p) as stream:
            rows=stream['foot']
        for row in rows:
            feet=row[6:18].reshape(4,3)
            velocity=row[18:30].reshape(4,3)
            forces=row[30:42].reshape(4,3)
            # The native correction applies only on owned soft-area columns. Those
            # forces are exactly the non-native-foot GRF component saved here.
            obs.completed(row[0],row[1],feet,velocity,forces[:,2])
            count+=1
            if count%10==0: obs.observe(row[1],feet,velocity)
    boundary=np.asarray(error['boundary'])
    if not np.array_equal(obs.published_bottom,boundary) or abs(obs.time-error['consume_s'])>1e-9:
        raise ValueError('Last completed measurement and saved failing publication differ')
    foot=published_feet(obs,boundary,.002)[error['leg']]
    target,measured=error['target_N'],error['measured_N']
    result=dict(run=run_id,source=str(raw),inputs=source,publication_s=obs.time,processed_5khz_measurements=count,
        mirror_physics_steps=0,leg=error['leg'],footprint=boundary.tolist(),owned_ids=foot.ids.tolist(),
        owned_world_keys=[[int(np.floor(v/obs.ground.cell)) for v in obs.ground.xy[i]] for i in foot.ids],
        areas_m2=foot.area.tolist(),estimated_e=foot.e.tolist(),estimated_q=foot.q.tolist(),
        start_m=foot.lower,end_m=foot.upper,lower_N=foot.minimum,upper_N=foot.maximum,
        force_noise_tolerance_N=foot.tolerance,target_N=target,measured_N=measured,
        target_endpoint_residuals_N=[foot.minimum-target,foot.maximum-target],
        measured_endpoint_residuals_N=[foot.minimum-measured,foot.maximum-measured],
        last_measured_force_from_foot_file_N=forces[error['leg'],2],
        input_comparison_to_saved_error_N=forces[error['leg'],2]-measured)
    try:
        delta,info=module.support_reference(obs.ground,boundary,error['leg'],target,measured,.002)
        result['original_inverse']=dict(delta_m=delta,**info)
    except Exception as exc:
        result['original_inverse']=dict(type=type(exc).__name__,detail=getattr(exc,'detail',str(exc)))
    for name,load in [('target',target),('measured',measured)]:
        try:
            delta,residual=foot.inverse(load,name)
            result[name+'_w62']=dict(delta_m=delta,residual_N=residual)
        except Exception as exc:
            result[name+'_w62']=dict(type=type(exc).__name__,detail=getattr(exc,'detail',str(exc)))
    RESULT.mkdir(parents=True,exist_ok=True)
    (RESULT/(run_id+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(run_id,result['original_inverse'],result['target_endpoint_residuals_N'],flush=True)


if __name__=='__main__':
    errors=json.loads((ROOT/'docs/research/20261130-w61-review/inverse_error_details.json').read_text())
    for entry in sorted(errors,key=lambda e:e['errors'][0]['consume_s']):
        run(entry['run'],entry)
