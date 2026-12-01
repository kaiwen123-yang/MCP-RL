"""Replay six fixed material identities and score robot loads and reference-only diagnostics."""
import argparse
from pathlib import Path
import resource
import time

import numpy as np

from tm02.reference import IntegrationFailure
from w62.material.belief import SCALE,SOLE,patch
from w62.material.revisit_data import STORE,SPEC,KEY,DT,PHYS,CAP,DELTA,soft_mask,footprint,read,write,checksum
from w62.material.revisit_models import identify,SpectrumField


def summary(x,y):
    a,b=np.asarray(x),np.asarray(y)
    valid=np.isfinite(a)&np.isfinite(b)
    if not np.any(valid):return dict(requested=int(a.size),count=0,RMSE=None,bias=None,MAE=None)
    e=a[valid]-b[valid]
    return dict(requested=int(a.size),count=int(valid.sum()),RMSE=float(np.sqrt(np.mean(e**2))),
                bias=float(np.mean(e)),MAE=float(np.mean(np.abs(e))),observed_mean=float(np.mean(b[valid])),
                predicted_mean=float(np.mean(a[valid])))


def recovery_landmarks(source,t,diag,free,method):
    recovered=[]
    for span in source['FR_release_spans']:
        for off in (.016,.064,.256,1.024):
            j=int(np.searchsorted(t,span['from_s']+off-1e-8))
            r=dict(release_id=span['release_id'],source_id=span['source_id'],offset_s=off,next_load_s=span['to_s'])
            if j>=len(t) or t[j]>=span['to_s']-1e-9:r['status']='beyond_actual_clear_interval'
            elif not np.isfinite(diag['target_loaded'][j]) or diag['target_loaded'][j]!=0:r['status']='no_unloaded_reference_snapshot'
            elif not np.isfinite(free[j]):r['status']='no_model_world_recovery' if method=='ordinary_KV' else 'missing_model_state'
            else:
                r.update(status='scored',time_s=float(t[j]),actual_gap_from_release_s=float(t[j]-span['from_s']),
                         actual_zero_load_residual_mm=1000*float(diag['target_free_depth'][j]),model_residual_mm=1000*float(free[j]),
                         label_sigma11_MPa=float(diag['target_raw_sigma11_MPa'][j]))
            recovered.append(r)
    return recovered


def run(path,method,visibility="shared"):
    source=read(path/'source.json');obs=np.load(path/'observations.npz');diag=np.load(path/'diagnostics.npz')
    t=obs['t'];xyz=obs['xyz'];vel=obs['velocity'];measured=obs['Fz'];soft=soft_mask(xyz[:,:,:2])
    ns=source['support_frames'];first=int(np.flatnonzero(np.any(soft[:ns],axis=1))[0])
    start=time.monotonic();cpu=time.process_time()
    rows=[dict(soft=soft[i],xy=xyz[i,:,:2],bottom=xyz[i,:,2],fz=measured[i],dt=DT) for i in range(first,first+30)]
    if method=='world_response' and visibility!='shared':
        fit_record=read(path/(method+'.json'))
        fit_meta=fit_record['fit']
        field=SpectrumField(fit_meta['coefficients_MPa'],fit_meta['tau_s'],visibility)
    else:field,fit_meta=identify(method,rows)
    fit_wall=time.monotonic()-start
    probes=diag['probe_rows'];index={v:j for j,v in enumerate(probes)}
    predictions=np.full((len(t),4),np.nan);free=np.full(len(t),np.nan)
    next_prediction=np.full((len(probes),4),np.nan);forecast_mask=np.zeros((len(probes),4),bool)
    tangent=np.full_like(next_prediction,np.nan);cap=np.full_like(next_prediction,np.nan);peak=np.full_like(next_prediction,np.nan)
    # Exact original target arrivals are evaluated before the next 8ms measurement is assimilated.
    arrivals={}
    for p in source['pairs']:
        event_t=p['target_s'];j=int(np.searchsorted(t,event_t-1.e-8))
        arrivals.setdefault(j,[]).append(p)
    matched=[]
    failure=None
    for i,(clock,pos) in enumerate(zip(t,xyz)):
        try:
            for p in arrivals.get(i,[]):
                measured_e=p['reload_measurement'];eventp=np.asarray(measured_e['sole']);age=p['target_s']-t[i-1]
                if not 0<age<=DT+1e-7:raise ValueError('Reload clock disagrees with causal preceding frame')
                estimate,cell,_=field.value(eventp,age)
                before=field.free_target(age);truth=p['reload_event'];meas=float(measured_e['measured_Fz_N'][3])
                owned=footprint(eventp);real_area=truth['area_m2'];model_area=owned[KEY][1] if KEY in owned and owned[KEY][0]==3 else 0.
                matched.append(dict(source_id=p['source_id'],release_id=p['release_id'],RR_id=p['target_id'],source_s=p['source_s'],
                        release_s=p['release_s'],RR_s=p['target_s'],gap_s=p['gap_s'],overlap_mm2=1e6*p['overlap_m2'],matched=p['matched'],
                        causal_previous_s=float(t[i-1]),elapsed_s=float(age),measured_source_FR_N=p['source_measurement']['measured_Fz_N'][1],
                        measured_RR_N=meas,predicted_RR_N=float(estimate[3]),measured_apparent_whole_sole_pressure_kPa=meas/SOLE/1000,
                        real_cell_normal_N=truth['normal_N'],predicted_cell_normal_N=cell,real_owned_area_mm2=1e6*real_area,
                        kinematic_owned_area_mm2=1e6*model_area,diagnostic_compressive_sigma11_MPa=truth['normal_N']/(SCALE*real_area),
                        model_compressive_sigma11_MPa=cell/(SCALE*model_area) if cell is not None and model_area>0 else None,
                        actual_preload_residual_mm=-50.*truth['preload_free_e'][0],
                        predicted_preload_residual_mm=None if before is None else 1000.*before))
            if i in index:
                j=index[i]
                forecast_pos=xyz[i-1]+DT*vel[i-1]
                forecast_mask[j]=soft_mask(forecast_pos[:,:2])
                nf=field.value(forecast_pos,DT)[0]
                next_prediction[j,forecast_mask[j]]=nf[forecast_mask[j]]
                depth=-pos[:,2];eligible=soft[i]&(depth>=DELTA)&(depth<=CAP-DELTA)
                lo,_,pl=field.value(pos,DT,depth-DELTA);hi,_,ph=field.value(pos,DT,depth+DELTA)
                eligible&=(np.maximum(pl,ph)<=.020000000001)
                tangent[j,eligible]=(hi[eligible]-lo[eligible])/(2*DELTA)
                upper,_,principal=field.value(pos,DT,np.full(4,CAP))
                peak[j]=principal
                valid=soft[i]&(principal<=.020000000001)
                cap[j,valid]=upper[valid]
            if i>=ns:
                surface=field.free_target(DT)
                if surface is not None:free[i]=surface
            predictions[i]=field.advance(pos,DT)
        except (IntegrationFailure,FloatingPointError,ArithmeticError) as exc:
            failure=dict(frame=i,physical_s=float(clock),error=type(exc).__name__,detail=str(exc))
            break
    query=np.arange(len(t))[:,None]>=ns
    selected=query&soft; bearing=selected&(measured>1.)
    calibration=np.arange(len(t))[:,None]
    calibration=soft&(calibration>=first+30)&(calibration<first+45)
    cal_error=np.abs((predictions-measured)[calibration]);validcal=cal_error[np.isfinite(cal_error)]
    radius=float(np.quantile(validcal,.95)) if len(validcal) else None
    def band(mask):
        available=mask&np.isfinite(predictions)
        return dict(requested=int(mask.sum()),scored=int(available.sum()),empirical_coverage=None if not available.any() or radius is None else
                    float(np.mean(np.abs(predictions-measured)[available]<=radius)))
    ch=soft[probes];loaded=ch&(measured[probes]>1.);valid=loaded&np.isfinite(cap)
    recovered=recovery_landmarks(source,t,diag,free,method)
    for r in matched:
        sel=(t>=r['RR_s']-1e-8)&(t<r['RR_s']+.040-1e-8)
        r['RR_first_40ms']=summary(predictions[sel,3],measured[sel,3]);r['bearing_samples_40ms']=int(np.sum(measured[sel,3]>1))
    ref_ok=np.isfinite(diag['ref_cap_N'])&(diag['ref_max_principal']<=.020000000001)
    gt=diag['ref_tangent_N_per_m'];tanmask=loaded&np.isfinite(gt)
    recover_score=[r for r in recovered if r['status']=='scored']
    result=dict(window=source['window'],method=method,visibility=visibility,
        budget=dict(fit_start_s=float(t[first]-DT),fit_frames=30,calibration_frames=15,support_frames=ns,query_frames=len(t)-ns,
            fit_bearing_samples=int(np.sum(soft[first:first+30]&(measured[first:first+30]>1.))),calibration_soft_samples=int(calibration.sum())),
        fit=fit_meta,conditioned_force_all_soft_N=summary(predictions[selected],measured[selected]),
        conditioned_force_bearing_N=summary(predictions[bearing],measured[bearing]),force_abs95_calibration_N=radius,
        force_empirical_band_all=band(selected),force_empirical_band_bearing=band(bearing),
        causal_8ms_force_bearing_N=summary(next_prediction[loaded],measured[probes][loaded]),
        predicted_soft_missed_actual_soft=int(np.sum(ch&~forecast_mask)),predicted_soft_actual_rigid=int(np.sum(forecast_mask&~ch)),
        probe_grid_frames=len(probes),tangent_reference_bearing_N_per_m=summary(tangent[tanmask],gt[tanmask]),
        tangent_reference_available=int(tanmask.sum()),probe_actual_bearing=int(loaded.sum()),
        domain_cap_vs_reference_N=summary(cap[loaded&ref_ok],diag['ref_cap_N'][loaded&ref_ok]),
        reference_principal_invalid_bearing=int(np.sum(loaded&~ref_ok)),model_principal_invalid_bearing=int(np.sum(loaded&(peak>.020000000001))),
        empirical_domain_cap=dict(requested=int(loaded.sum()),scored=int(valid.sum()),
            actual_within_cap=int(np.sum(valid&(measured[probes]<=cap))),coverage=float(np.mean(measured[probes][valid]<=cap[valid])) if valid.any() else None,
            mean_headroom_N=float(np.mean(cap[valid]-measured[probes][valid])) if valid.any() else None,
            measured_over_cap_max_N=float(np.max(np.maximum(measured[probes][valid]-cap[valid],0))) if valid.any() else None),
        recovery_free_surface_mm=summary([r['model_residual_mm'] for r in recover_score],[r['actual_zero_load_residual_mm'] for r in recover_score]),
        recovery_offsets=recovered,pairs=matched,original_pair_count=source['history']['released_pairs'],source_opportunities=source['history']['source_opportunities'],
        original_matches=source['history']['matches'],physical_costs_shared_for_pair=source['qualifiers'],model_failure=failure,
        input_file_sha256=source['legal_observation_sha256'],wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,fit_wall_s=fit_wall,
        peak_process_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,new_physics=0)
    tag=method if visibility=='shared' else method+'-'+visibility
    np.savez_compressed(path/(tag+'-prediction.npz'),conditioned_Fz=predictions,forecast_Fz=next_prediction,
        predicted_soft=forecast_mask,free_target_depth_m=free,tangent_N_per_m=tangent,normal_cap_N=cap,cap_peak_strain=peak)
    write(path/(tag+'.json'),result)
    print(source['window']['id'],tag,result['conditioned_force_bearing_N']['RMSE'],result['empirical_domain_cap']['coverage'],
          len(matched),failure,'wall',round(result['wall_s'],2),flush=True)
    return result


def main(args):
    for item in SPEC['windows']:
        if args.window and item['id'] not in args.window:continue
        path=STORE/item['id']
        for method in SPEC['methods']:
            if args.method and method not in args.method:continue
            for visibility in (('shared','private','reset') if method=='world_response' else ('shared',)):
                tag=method if visibility=='shared' else method+'-'+visibility
                if not (path/(tag+'.json')).is_file():run(path,method,visibility)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--window',action='append')
    parser.add_argument('--method',action='append')
    main(parser.parse_args())

