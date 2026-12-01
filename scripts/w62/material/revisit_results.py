"""Report six-window, material-balanced force, recovery, derivative and interaction evidence."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from w62.material.revisit_data import ROOT,STORE,SPEC,KEY,DT,PHYS,read,write,checksum
from w62.material.robot_compare import WEIGHTS
from w61.material.forefoot import WEIGHTS as PANN_WEIGHTS

REL=Path("results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12")
OUT=ROOT/REL/"w62/material"
TAGS=SPEC["methods"]+["world_response-private","world_response-reset"]
FIELDS={
 "conditioned_soft_force_RMSE_N":("conditioned_force_all_soft_N","RMSE",True),
 "conditioned_bearing_force_RMSE_N":("conditioned_force_bearing_N","RMSE",True),
 "conditioned_bearing_force_bias_N":("conditioned_force_bearing_N","bias",False),
 "prospective_eight_ms_bearing_RMSE_N":("causal_8ms_force_bearing_N","RMSE",True),
 "empirical_bearing_error_band_coverage":("force_empirical_band_bearing","empirical_coverage",False),
 "bearing_tangent_RMSE_N_per_m":("tangent_reference_bearing_N_per_m","RMSE",True),
 "bearing_cap_RMSE_N":("domain_cap_vs_reference_N","RMSE",True),
 "normal_force_cap_empirical_coverage":("empirical_domain_cap","coverage",False),
 "normal_force_cap_mean_headroom_N":("empirical_domain_cap","mean_headroom_N",False),
 "zero_traction_cell_residual_RMSE_mm":("recovery_free_surface_mm","RMSE",True),
}


def source(commit,path):
    raw=subprocess.check_output(["git","-C",str(ROOT),"show",commit+":"+str(path)])
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def group(records):
    mats=sorted({r["window"]["material"] for r in records})
    rows={}; groups={}
    for material in mats:
        selected=[r for r in records if r["window"]["material"]==material]
        data={}
        for display,(block,key,squared) in FIELDS.items():
            vals=[r[block][key] for r in selected if r[block][key] is not None]
            data[display]=float(np.sqrt(np.mean(np.square(vals))) if squared else np.mean(vals)) if vals else None
        data['paths']=[r['window']['id'] for r in selected];groups[str(material)]=data
    for display,(_,_,squared) in FIELDS.items():
        vals=[v[display] for v in groups.values() if v[display] is not None]
        rows[display]=float(np.sqrt(np.mean(np.square(vals))) if squared else np.mean(vals)) if vals else None
    rows['materials_with_RR_pairs']=sum(any(r['pairs'] for r in records if r['window']['material']==m) for m in mats)
    return dict(materials=mats,windows=len(records),equal_material_then_equal_window=rows,by_material=groups)


def factorial():
    path=REL/"w62/motion/component-interactions.json";matrix,digest=source(SPEC['source_main'],path)
    cases={}
    for case,actual in matrix['A_by_C'].items():
        if actual['status']!='four_complete_windows':
            cases[case]=actual
            continue
        observed=[]
        for name in actual['cells_00_10_01_11']:
            p=REL/"w62/motion/observations"/(name+'.json')
            d,obs_sha=source(SPEC['source_main'],p);r=d['result']
            gap=r['registered_method']['gap']
            h=d['paired_scores_same_physical_window'].get(gap)
            if h is None:
                original=Path(d['originals'])/'query/result.json'
                h=read(original)['history']
                hist_ref=dict(path=str(original),sha256=checksum(original))
            else:hist_ref=dict(path=str(p),sha256=obs_sha)
            observed.append(dict(case_id=name,source=str(p),source_sha256=obs_sha,original_scoring_source=hist_ref,physical_query_steps=r['query_steps'],
                    arm=r['registered_method'],status=r['reason'],returned=r['route_returned'],progress_m=r['progress_m'],
                    home_error_m=r['home_error_m'],absolute_work_J=r['absolute_work_J'],slip_m=r['slip_m'],
                    peak_Fz_N=r['max_vertical_force_N'],force_tracking_MAE_N=r['force_tracking_MAE_N'],
                    source_opportunities=h['source_opportunities'],released_pairs=h['released_pairs'],target_matches=h['matches']))
        effects={}
        for metric in ('progress_m','home_error_m','absolute_work_J','slip_m','peak_Fz_N','force_tracking_MAE_N','target_matches'):
            p0,p1,c0,c1=[r[metric] for r in observed]
            effects[metric]=dict(adapted_minus_frozen_at_CPU_QP=p1-p0,adapted_minus_frozen_at_hybrid=c1-c0,
                                 interaction_11_minus_10_minus_01_plus_00=c1-p1-c0+p0)
        cases[case]=dict(cells=observed,real_changes=effects,original_matrix_interaction=actual['cellwise_11_minus_10_minus_01_plus_00'])
    return dict(source=str(path),source_commit=SPEC['source_main'],source_sha256=digest,cases=cases,
        meaning="Actual complete robot windows with the shared X force provider, two planner strategies and two planner-visible A spectra. The frozen A factor is the zero-code nominal spectrum in this factorial. The six backward replays on fixed B0 actions are separate.")


def main():
    by_tag={k:[] for k in TAGS};windows=[];recovery=[];rr_table=[];energy=[];excitation=[]
    for trial in SPEC['windows']:
        path=STORE/trial['id'];src=read(path/'source.json');pre=read(path/'prereload.json')
        local={}
        for tag in TAGS:
            r=read(path/(tag+'.json'));by_tag[tag].append(r);local[tag]=r
        windows.append(dict(identity=trial,real_outcome=src['qualifiers'],target_counts=src['history'],
            fitted_on_development_family='W61 coupon family, weights seed 6111',source_digest=src['query_result_sha256'],
            actual_support_frames=src['support_frames'],actual_query_frames=src['query_frames'],
            measurements=dict(mask_mismatches=src['geometric_strip_mask_disagreements'],
                measured_soft_Fz_vs_material_reaction_roundoff_N=src['soft_ground_force_vs_measured_max_roundoff_N'],physical_vs_observation_clock_maximum_s=src['clock_max_error_s']),
            methods={tag:dict(fit=r['fit'],budget=r['budget'],fit_wall_s=r['fit_wall_s'],
                replay_cpu_s=r['cpu_s'],model_failure=r['model_failure'],calibration_halfwidth_N=r['force_abs95_calibration_N'],
                **{name:r[b][k] for name,(b,k,_) in FIELDS.items()},
                actual_bearing_samples=r['conditioned_force_bearing_N']['count'],
                prospective_requested=r['causal_8ms_force_bearing_N']['requested'],prospective_observed=r['causal_8ms_force_bearing_N']['count'],
                change_to_soft_forecast_misses=r['predicted_soft_missed_actual_soft'],forecast_soft_but_hard=r['predicted_soft_actual_rigid'],
                probed_actual_bearing=r['probe_actual_bearing'],valid_tangent_bearing=r['tangent_reference_bearing_N_per_m']['count'],
                valid_reference_cap=r['domain_cap_vs_reference_N']['requested'],valid_model_cap=r['empirical_domain_cap']['scored'],
                model_invalid_principal=r['model_principal_invalid_bearing'],
                zero_load_reference_count=sum(o['status'] in ('scored','no_model_world_recovery','missing_model_state') for o in r['recovery_offsets']),
                zero_load_prediction_count=r['recovery_free_surface_mm']['count']) for tag,r in local.items()}))
        energy.append(read(path/'fixed-c-energy.json'))
        local_info=read(path/'support-information.json')
        measured=np.load(path/'observations.npz');indices=np.load(path/'diagnostics.npz')['probe_rows']
        predicted_pose=measured['xyz'][indices-1]+DT*measured['velocity'][indices-1]
        from w62.material.revisit_data import CAP,soft_mask
        forecast_foots=soft_mask(predicted_pose[:,:,:2])
        excitation.append(dict(window=trial,**local_info,
             projected_soft_feet_above_normal_compression_limit=int(np.sum(forecast_foots&(-predicted_pose[:,:,2]>CAP))),
             maximum_projected_soft_compression_m=float(np.max(-predicted_pose[:,:,2][forecast_foots]))))
        for pair in src['pairs']:
            id=pair['target_id'];ref=next(z for z in local['world_response']['pairs'] if z['RR_id']==id)
            row={k:ref[k] for k in ('source_id','release_id','RR_id','source_s','release_s','RR_s','gap_s','matched','overlap_mm2',
                'causal_previous_s','elapsed_s','measured_source_FR_N','measured_RR_N','measured_apparent_whole_sole_pressure_kPa','real_cell_normal_N',
                'real_owned_area_mm2','kinematic_owned_area_mm2','diagnostic_compressive_sigma11_MPa','actual_preload_residual_mm')}
            row.update(window=trial['id'],cohort=trial['cohort'],case=trial['case'],material=trial['material'],original_gap_regime=trial['gap'],
                target_key=KEY,source_foot='FR',target_foot='RR',equivalent_square_sole_area_m2=.001,half_width_m=np.sqrt(.001)/2,methods={})
            for tag,r in local.items():
                model=next(z for z in r['pairs'] if z['RR_id']==id)
                early=next(z for z in pre[tag] if z['RR_id']==id)
                row['methods'][tag]=dict(conditioned_on_observed_sole_RR_N=model['predicted_RR_N'],
                    error_given_measured_boundary_N=model['predicted_RR_N']-ref['measured_RR_N'],
                    predicted_single_target_cell_N=model['predicted_cell_normal_N'],target_cell_constitutive_sigma11_compression_MPa=model['model_compressive_sigma11_MPa'],
                    free_surface_before_reload_mm=model['predicted_preload_residual_mm'],true_preload_mm=ref['actual_preload_residual_mm'],
                    conditioned_first_40ms_N=model['RR_first_40ms'],last_observation_only=early)
            rr_table.append(row)
        for row in local['world_response']['recovery_offsets']:
            key=(row['release_id'],row['offset_s'])
            recovery.append(dict(window=trial['id'],material=trial['material'],case=trial['case'],
                **{k:v for k,v in row.items() if k!='model_residual_mm'},
                predicted_mm={tag:next((o.get('model_residual_mm') for o in r['recovery_offsets'] if (o['release_id'],o['offset_s'])==key),None)
                              for tag,r in local.items()}))
    seps={}
    for cohort in sorted({q['cohort'] for q in SPEC['windows']}|{'all'}):
        seps[cohort]={name:group([r for r in trials if cohort=='all' or r['window']['cohort']==cohort]) for name,trials in by_tag.items()}
    measured_rr={}
    for tag in TAGS:
        rows=[];by_material={}
        for r in rr_table:
            f=r['methods'][tag];pre=f['last_observation_only'];prediction=pre['predicted_RR_N_at_actual_clock']
            grid=pre['predicted_RR_N_fixed_next_8ms']
            rows.append(dict(material=r['material'],material_window=r['window'],event_id=r['RR_id'],
                exact_force_abs_error_N=abs(f['error_given_measured_boundary_N']),
                pre_observation_CV_exact_arrival_abs_error_N=abs(prediction-r['measured_RR_N']) if prediction is not None else None,
                pre_observation_CV_fixed_8ms_abs_error_N=abs(grid-pre['observed_RR_N_fixed_next_8ms']) if grid is not None else None,
                pre_observation_force_hold_at_actual_arrival_abs_error_N=abs(pre['last_observed_RR_Fz_N']-r['measured_RR_N']),
                pre_observation_force_hold_fixed_8ms_abs_error_N=abs(pre['last_observed_RR_Fz_N']-pre['observed_RR_N_fixed_next_8ms']),
                pre_load_residual_abs_error_mm=abs(f['free_surface_before_reload_mm']-r['actual_preload_residual_mm']) if f['free_surface_before_reload_mm'] is not None else None,
                single_cell_load_abs_error_N=abs(f['predicted_single_target_cell_N']-r['real_cell_normal_N']) if f['predicted_single_target_cell_N'] is not None else None))
        metrics=[k for k in rows[0] if '_error_' in k]
        for material in sorted({src['material'] for src in SPEC['windows']}):
            subset=[z for z in rows if z['material']==material]
            by_material[str(material)]=dict(event_count=len(subset),**{m:float(np.mean([z[m] for z in subset if z[m] is not None])) if any(z[m] is not None for z in subset) else None for m in metrics})
        measured_rr[tag]=dict(event_count=len(rows),by_material=by_material,
             equal_material_MAE={m:float(np.mean([z[m] for z in by_material.values() if z[m] is not None])) if any(z[m] is not None for z in by_material.values()) else None for m in metrics})
    release_src={}
    pub=ROOT.parent/'MCP-RL-w62-publish'/REL/'w62'
    for trial in SPEC['windows']:
        if trial['id'].startswith('Fv4'):
            p=pub/'joint/delivery'/f"w62-f16-v4-development-development-6281-0{trial['id'][-1]}.json";d=read(p)
        else:
            p=pub/'motion/observations'/f"w62-motion-67bc295f1b-b-library-{trial['case'].lower()}-shared-heldout.json";d=read(p)['delivery']
        release_src[trial['id']]=dict(source=str(p.relative_to(pub)),receipt_sha256=checksum(p),status=d['status'],
            assets=[{k:a[k] for k in ('name','size','digest','url')} for a in d['assets']])
    old=REL/'w62/material/robot-force-comparison.json'
    _,oldsha=source(SPEC['source_main'],old)
    family_release,_=source(SPEC['source_main'],REL/'w61/material/w61-material-family-v1/release.json')
    immutable=dict(A1_generative_weights_sha256=checksum(WEIGHTS),native_frozen_PANN_weights_sha256=checksum(PANN_WEIGHTS),
         native_frozen_PANN_kernel_sha256=checksum(ROOT/'work/w56-r60/columns.so'),family_weights_prior_release=family_release,
         original_18row_development=str(old),original_18row_sha256=oldsha,fixed_code_files={n:checksum(ROOT/n) for n in [
            'scripts/w62/material/robot_compare.py','scripts/w62/material/belief.py','scripts/w61/joint/heads.py',
            'scripts/w61/material/forefoot.py','src/tm02/w61_material_columns.py','src/tm02/s1_material.py']})
    baseline_by_material={}
    for material in sorted({s['window']['material'] for s in excitation}):
        rows=[s for s in excitation if s['window']['material']==material]
        errors=[s['prior_Fz_persistence_on_common_forecast_bearing_N']['RMSE'] for s in rows]
        baseline_by_material[str(material)]=float(np.sqrt(np.mean(np.square(errors))))
    naive=dict(per_material_RMSE_N=baseline_by_material,equal_material_RMSE_N=float(np.sqrt(np.mean(np.square(list(baseline_by_material.values()))))))
    coverage=dict(physical_windows=len(windows),distinct_materials=len({r['material'] for r in SPEC['windows']}),
        source_opportunities=sum(x['target_counts']['source_opportunities'] for x in windows),
        registered_targets=len(windows),positive_FR_RR_pairs=len(rr_table),matched_targets=sum(bool(x['target_counts']['matches']) for x in windows),
        completed_routes=sum(bool(x['real_outcome']['route_returned']) for x in windows),fixed_controller_query_s=sum(x['actual_query_frames']*DT for x in windows),
        fixed_controller_support_s=sum(x['actual_support_frames']*DT for x in windows),
        original_0_2ms_query_steps=sum(x['real_outcome']['query_steps'] for x in windows),
        original_0_2ms_support_steps=round(sum(x['actual_support_frames']*DT for x in windows)/PHYS),
        six_method_replays=6*len(windows),within_method_intervention_replays=2*len(windows),all_model_failures=sum(bool(r['model_failure']) for v in by_tag.values() for r in v),
        release_landmark_status_counts=dict(Counter(r['status'] for r in recovery)),new_physical_steps=0,new_training_updates=0)
    result=dict(identity=SPEC['id'],status='completed',protocol_sha256=checksum(ROOT/'experiments/terrain_memory/w62/material/a1-revisit.json'),
        shared_inputs=immutable,original_data_receipts=release_src,coverage=coverage,
        fit_only_excitation=excitation,prospective_last_measured_Fz_baseline=naive,
        fixed_controller_windows=windows,material_balanced_estimates=seps,per_registered_reload=rr_table,
        reload_force_and_residual_summary=measured_rr,FR_free_surface_observations=recovery,fixed_c_storage=energy,
        A_by_C_actual_closed_loop=factorial(),
        permissions=dict(force='Per-foot vertical force is the separate 5kHz post-MuJoCo sensed-force recorder. It includes the unique material reaction on a soft foot. Query force is held out from every constitutive estimator.',
           residual='Release windows use the original world-cell FR release and next load. Matched unloaded depth is the simulator-only column e11 times -0.05m. Exact pre-RR target uses the original load event preload_free_e before loading.',
           stress='Whole-foot apparent mean uses measured RR force divided by the nominal 0.001m2 square sole. Single-cell raw normal constitutive stress divides its diagnostic contact force by owned area and measured gamma scale 0.025. Neither is a deployment observation of internal or three-dimensional stress.',
           tangent='Reference tangent/cap are read-only 8ms constitutive responses from prior diagnostic e/q and true specimen parameters. They do not measure a new live perturbation. The scalar normal models cannot certify lateral eigenstrains.',
           cap='Empirical one-sided normal-load coverage at the prescribed normal compression 1mm under the original principal-strain limit where available. A broad covering interval can be physically uninformative. This replay leaves the production 2ms X force provider fixed.',
           timing='Same-boundary reconstruction uses measured current sole position before comparing its force. Constant-velocity estimates use only the preceding completed measurement. Exact arrival horizon is retrospectively identified by the native event; the next-8ms grid horizon is fixed in advance.',
           causal_history='Private has a separate causally updated cell history for each leg. Reset has an empty history at every prediction. All use the identical fitted c for a given trial.',
           cost='One real fixed-controller outcome per window for every replay method. The separately frozen A+C factorial is the actual changing-controller comparison. Mechanical work is reported in joules with its route outcome.'))
    write(OUT/'registered-revisit.json',result)
    print(coverage)
    print('balanced force',[(k,round(v['equal_material_then_equal_window']['conditioned_bearing_force_RMSE_N'],4)) for k,v in seps['all'].items()])
    print('balanced RR',[(k,measured_rr[k]['equal_material_MAE']['exact_force_abs_error_N']) for k in TAGS])


if __name__=='__main__':
    main()

