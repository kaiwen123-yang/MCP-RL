"""Determine whether an extant decision replay can substitute for the lost failed wrench matrix."""
from pathlib import Path
import numpy as np
from w63.next.execution_certificates import JOBS,OUT,read,sha,save

def candidate_check(p):
    actual=np.load(p/'trajectory.npz')['control']
    stop=read(p/'result.json')['query_end_s']
    decisions=list(p.glob('candidate-model/event-*/candidate-*/trajectory.npz'))
    covering=[]
    for f in decisions:
        z=np.load(f)['control']
        if not len(z) or not z[0,0]<=stop<=z[-1,0]:continue
        start=int(np.argmin(abs(actual[:,0]-z[0,0])))
        a=actual[start:];b=z[:len(a)]
        assert np.max(abs(a[:,0]-b[:,0]))<2.e-6
        blocks={}
        for name,cols in [('base_pose',slice(1,8)),('joint_position',slice(8,20)),('velocity',slice(20,38)),
                      ('issued_command',slice(38,50)),('GRF',slice(74,86)),('support_and_material_masks',slice(98,110))]:
            d=abs(a[:,cols]-b[:,cols])
            changed=np.flatnonzero(np.any(d!=0,axis=1))
            blocks[name]=dict(first_different_s=round(float(a[changed[0],0]),6) if len(changed) else None,
                             peak_abs=float(np.max(d)),at_last_successful_tick_inf=float(np.max(d[-1])))
        drift=[]
        for path in [p,f.parent]:
            z=np.load(sorted((path/'w55-f').glob('drift-*.npz'))[-1])
            idx=int(np.argmin(abs(z['time']-stop)))
            assert abs(z['time'][idx]-stop)<1.e-8
            drift.append(z['COM_corrected'][idx])
        covering.append(dict(candidate=f.parent.relative_to(p).as_posix(),sha256=sha(f),comparison_ticks=len(a),
              common_start_s=round(float(a[0,0]),6),input_blocks=blocks,
              clock_matched_drift_COM_difference_inf=float(np.max(abs(drift[0]-drift[1]))),
              equivalent=bool(np.array_equal(a[:,:110],b[:,:110]) and np.array_equal(drift[0],drift[1]))))
    return dict(saved_candidate_trajectories=len(decisions),covering=covering)

def main():
    records={}
    for name in ['rv3-value-m630804-s63092-A/loaded-0','p2-ac-m630804-s63092-A/A0C0','p2-ac-m630804-s63092-A/A1C0']:
        p=JOBS/name;d=p/'w55-f';r=read(p/'result.json')
        assert 'bounded wrench allocation: maximum iterations reached' in r['error']
        files={kind:sorted(d.glob(kind+'-*.npz'))[-1] for kind in ['control','drift','w62-horizons']}
        times={k:float(np.load(v)['time'][-1]) for k,v in files.items()}
        candidates=candidate_check(p)
        native_files=[f for f in p.rglob('*') if f.is_file() and 'candidate-model' not in f.parts]
        matrices=[str(f.relative_to(p)) for f in native_files if 'allocat' in f.name or 'failed-' in f.name]
        records[name]=dict(native_files_scanned=len(native_files),failure_clock_s=r['query_end_s'],query_relative_s=r['query_end_s']-r['query_start_s'],
            result_sha256=sha(p/'result.json'),last_control_outputs_s=times,hashes={k:sha(f) for k,f in files.items()},
            failed_allocation_files=matrices,**candidates)
    save(OUT/'repair-wbc-allocation.json',dict(records=records,admissible_R2=False,new_matrix_solves=0,new_model_steps=0,
        reason='No failed allocation matrix among archived native files. Both fixed forecasts covering 21.242 s diverge from the actual state at 21.128 s. The surviving same-clock drift is a derivative measurement, not the missing G, wrench, load limits or transfer weights. Neither candidate can replace the failed input.'))
if __name__=='__main__':main()
