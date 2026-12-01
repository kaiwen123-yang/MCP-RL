"""Put actual foot geometry, common fitted error bands and strictly prior forecasts on each RR record."""
import csv
import json

import mujoco
import numpy as np

from w62.material.revisit_results import OUT,STORE,TAGS,read,write,checksum
from w62.material.revisit_data import soft_mask,DT
from w62.motion.world import RAW,RESULTS


def main():
    primary=read(OUT/'registered-revisit.json')
    geometry={}
    for case in ('A','B'):
        name=f'w59-b3-{case.lower()}-original-e30-a01'
        xml=RAW/name/'model/G1-project-go2.xml'
        actual=mujoco.MjModel.from_xml_path(str(xml))
        definition=read(RESULTS/'w59/episodes'/(name+'-resolved.json'))
        names=definition['model']['foot_geom_names']
        geometry[case]=dict(xml=str(xml),sha256=checksum(xml),feet={leg:dict(type=int(actual.geom_type[actual.geom(leg).id]),
            sphere_radius_m=float(actual.geom_size[actual.geom(leg).id,0])) for leg in names})
    windows={w['identity']['id']:w for w in primary['fixed_controller_windows']}
    groups={name:[] for name in TAGS};coverage={}
    for key,w in windows.items():
        p=STORE/key;obs=np.load(p/'observations.npz');fz=obs['Fz'];m=soft_mask(obs['xyz'][:,:,:2])
        actual=m&(fz>1)&(np.arange(len(fz))[:,None]>=w['actual_support_frames'])
        radius=w['methods']['world_response']['calibration_halfwidth_N']
        per={}
        for tag in TAGS:
            predicted=np.load(p/(tag+'-prediction.npz'))['conditioned_Fz'];eligible=actual&np.isfinite(predicted)
            hit=int(np.sum(np.abs(predicted[eligible]-fz[eligible])<=radius))
            per[tag]=dict(scored=int(eligible.sum()),inside=hit,empirical_coverage=hit/int(eligible.sum()))
            groups[tag].append((w['identity']['material'],per[tag]['empirical_coverage']))
        coverage[key]=dict(material=w['identity']['material'],case=w['identity']['case'],support_only_common_halfwidth_N=radius,methods=per)
    table=[]
    for row in primary['per_registered_reload']:
        k=row['window'];w=windows[k];m=row['methods']
        s=m['world_response'];p=m['world_response-private'];reset=m['world_response-reset']
        before=s['last_observation_only'];bprivate=p['last_observation_only'];bz=reset['last_observation_only']
        table.append(dict(source=k,material=row['material'],case=row['case'],registered_gap=row['original_gap_regime'],
            original_match=row['matched'],source_foot='FR',target_foot='RR',source_event=row['source_id'],
            release_event=row['release_id'],reload_event=row['RR_id'],gap_s=row['gap_s'],overlap_mm2=row['overlap_mm2'],
            physical_foot_sphere_radius_mm=1000*geometry[row['case']]['feet']['RR']['sphere_radius_m'],
            material_square_sole_area_mm2=row['equivalent_square_sole_area_m2']*1e6,material_sole_half_width_mm=row['half_width_m']*1000,
            same_support_calibration_halfwidth_N=coverage[k]['support_only_common_halfwidth_N'],
            true_whole_RR_Fz_N=row['measured_RR_N'],true_target_cell_Fz_N=row['real_cell_normal_N'],
            shared_whole_RR_prediction_N=s['conditioned_on_observed_sole_RR_N'],
            private_whole_RR_prediction_N=p['conditioned_on_observed_sole_RR_N'],reset_whole_RR_prediction_N=reset['conditioned_on_observed_sole_RR_N'],
            shared_absolute_error_N=abs(s['error_given_measured_boundary_N']),
            private_absolute_error_N=abs(p['error_given_measured_boundary_N']),reset_absolute_error_N=abs(reset['error_given_measured_boundary_N']),
            previous_observation_ms_before_reload=1000*before['time_to_actual_arrival_s'],last_measured_whole_RR_Fz_N=before['last_observed_RR_Fz_N'],
            entirely_prior_shared_at_actual_clock_N=before['predicted_RR_N_at_actual_clock'],
            entirely_prior_private_at_actual_clock_N=bprivate['predicted_RR_N_at_actual_clock'],entirely_prior_reset_at_actual_clock_N=bz['predicted_RR_N_at_actual_clock'],
            entirely_prior_shared_next_8ms_N=before['predicted_RR_N_fixed_next_8ms'],entirely_prior_private_next_8ms_N=bprivate['predicted_RR_N_fixed_next_8ms'],
            entirely_prior_reset_next_8ms_N=bz['predicted_RR_N_fixed_next_8ms'],true_whole_RR_next_8ms_N=before['observed_RR_N_fixed_next_8ms']))
    with (OUT/'registered-reload-controls.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    equal={}
    for tag,items in groups.items():
        equal[tag]=float(np.mean([np.mean([v for a,v in items if a==m]) for m in sorted({a for a,_ in items})]))
    write(OUT/'registered-reload-basis.json',dict(physical_model_geometry=geometry,per_window_same_halfwidth=coverage,
            equally_weighted_four_material_coverage_with_the_same_error_radius=equal,
            companion_csv='registered-reload-controls.csv',
            original_signed_condition_and_future_data='registered-reload-events.csv',
            source_report_sha256=checksum(OUT/'registered-revisit.json'),formal_used=0,new_physical_steps=0,
            scope="Each window uses the shared world model's 15-frame support-calibration absolute-error 95th percentile for all estimators in this common tolerance comparison. Model-specific calibrated bands remain in the original report. Sole radius is the actual robot sphere geometry; material cell integration uses a square sole."))


if __name__=='__main__':
    main()

