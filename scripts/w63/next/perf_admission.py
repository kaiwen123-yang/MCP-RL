"""Reduce existing A-stage evidence only, without running a simulator or solver."""
import hashlib
import json
from pathlib import Path
from statistics import median
from sys import argv


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,obj):
    path.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')


def admission(root):
    profile=root.parent/'reorientation/matched-E30.json'
    m1,tm,wait=[read(root/f'r5-{s}.json') for s in ('gpu','tm02','wait')]
    old=read(profile)['measured_profile']
    wall=old['elapsed_task_wall_s']
    data={}
    for stage,rows,worlds in [('observer.observe',m1['widths'],m1['original_and_reset_CPU']),
                               ('material.plant_step',tm['scenarios'],tm['per_packet'])]:
        time=old['stages'][stage]['wall_seconds']
        natural=[z for z in rows if z.get('order',z.get('pattern'))=='natural']
        speeds={str(r['width']):r.get('cpu_over_gpu',r.get('CPU_over_GPU_s')) for r in natural}
        data[stage]=dict(original_inclusive_s=time,packets=len(worlds),
            natural_CPU_over_GPU_by_width=speeds,
            minimum_component_speedup_for_1p2x_if_everything_else_identical=time/(time-wall+wall/1.2),
            illustrative_only_if_entire_component_matched_width1=wall/(wall-time+time/speeds['1']),
            exact_unreset_comparisons=sum(r.get('unchanged_world_comparisons',r.get('reorder_or_neighbor_exact',0)) for r in rows))
    return dict(stage='A R5',profile_sha256=digest(profile),profile_wall_s=wall,
        candidate_threshold=1.2,measured_end_to_end_speedup=None,components=data,
        interpretation='Profile times are inclusive and are considered one at a time. Ratios assume that all omitted work has zero extra cost. No extrapolation of batched throughput to a single live world.',
        wait_identical=wait['counts']['reusable_candidates'],candidate_count=wait['counts']['candidates'],
        qualification='The original E30 has no candidate forks. A measured ten-boundary packet cannot supply ten future closed-loop contacts. M1 width 1 regressed. No matched whole-route speedup is established.',
        B4_admitted=False,new_E30=0,
        input_hashes={n:digest(root/n) for n in ('r5-wait.json','r5-gpu.json','r5-tm02.json')})


def resolution(root):
    native=Path('docs/research/20261210-s1-native/rv3-native.json')
    ref={q['id']:q for q in read(native)['pairs'] if q['mode']==0}
    rows=read(root/'r3-contact.json')['parents']
    speed=lambda r:r['hit']['loaded']['normal_speed_at_hit_mm_s']
    cut=median(map(speed,rows))
    def summarize(group):
        peak=[q['deltas']['20']['absolute']['abs_peak_N'] for q in group]
        residual=[ref[q['parent']]['pre_contact'][0]['residual_um'] for q in group]
        return dict(n=len(group),material_ids=[q['material'] for q in group],
              normal_speed_mm_s=list(map(speed,group)),median_peak_N=median(peak),
              median_true_precontact_residual_um=median(residual),
              median_abs_timing_error_ms=median(abs(q['forecast']['time_error_ms']) for q in group),
              median_abs_prediction_error_mm=median(q['forecast']['xy_error_mm'] for q in group),
              median_peak_by_fresh_shift_ms={k:median(q['shift_sensitivity_ms'][k]['abs_peak_N'] for q in group)
                  for k in group[0]['shift_sensitivity_ms']},
              force_difference_exceeds_twice_per_channel_bound_N={str(b):sum(x>2*b for x in peak) for b in (1,2,5,10)},
              height_difference_exceeds_twice_per_channel_bound_um={str(b):sum(x>2*b for x in residual) for b in (1,5,10,20)})
    return dict(stage='A R3',sources=[digest(native),digest(root/'r3-contact.json')],
        interpretation='At the recorded event, independent bounded errors of at most b on each channel can shift the difference by 2b. Counts denote a nonzero difference under that imposed perturbation. They are not sensitivity, specificity, calibrated noise or sensor performance.',
        limits='The paired signal and true unloaded surface are simulator outputs. Speed split is descriptive and confounded with material. No held-out or measured sensor calibration. The fresh-channel shift is applied to the same stored samples, not a changed controller.',
        loaded_speed_cut_mm_s=cut,all=summarize(rows),slower=summarize([q for q in rows if speed(q)<=cut]),
        faster=summarize([q for q in rows if speed(q)>cut]),
        C_admitted=False,reason='Shared, private and reset made identical decoder choices at all 38 prior observations. No address-specific executable advantage or independent sensor validation.',
        new_branches=0,new_updates=0)


if __name__=='__main__':
    folder=Path(argv[1])
    write(folder/'r5-gate.json',admission(folder))
    write(folder/'r3-resolution.json',resolution(folder))
