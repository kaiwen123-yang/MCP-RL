"""Freeze the W63 footprint evidence and resolutions on the development specimens only."""
from pathlib import Path
import sys
import numpy as np
from w63.ab_jobs import DEV,SEEDS,p1id
from w63.ab_native import native_prefix,native_query
from w62.motion.world import read,save
from w62.material.revisit_data import soft_mask

STORE=Path('work/w63/jobs')


def jobs(root):
    deps=[p1id(m,s,c) for m in DEV for s in SEEDS for c in ('A','B')]
    return [dict(id='b-registration-basis',lane='B',deps=deps,slots=1,scratch_gib=.05,
                 argv=[sys.executable,'-m','w63.ab_basis'])]


def main():
    samples=[]
    peak_noise=0.;noise_n=0;rel=[];areas=[];lag=[];gaps=[];prefixes=[];paired_protection=[]
    for mat in DEV:
        for seed in SEEDS:
            for case in ('A','B'):
                job=p1id(mat,seed,case);base=STORE/job
                reg=read(base/'support/registration.json')
                prefix_5khz=native_prefix(base/'support',reg)
                prefixes.append(dict(native_5khz=prefix_5khz,material=mat,case=case,seed=seed,source_missing=reg['source_missing'],
                    source=reg['observed_footprint'],clock=reg['native_fork_point_s'],support=reg['parent_support_sha256']))
                for mf,af in zip(sorted((base/'support').glob('material-*.npz')),
                                 sorted((base/'support').glob('actuation-*.npz')),strict=True):
                    with np.load(mf) as m,np.load(af) as a:
                        r=m['foot'];xyz=r[:,6:18].reshape(-1,4,3);fz=a['signal'][:,27:37:3]
                        airborne=soft_mask(xyz[:,:,:2])&(xyz[:,:,2]>.003)
                        peak_noise=max(peak_noise,float(np.max(np.abs(fz[airborne]),initial=0.)))
                        noise_n+=int(airborne.sum())
                for item in read(base/'receipt.json')['queries']:
                    r=read(Path(item['result']));h=r['history'];events=r['events'];pub=r.get('registered_target')
                    check=native_query(Path(item['result']).parent,r,prefix_5khz)
                    t0=None if pub is None else pub['t_reg'];end=check.get('release_s')
                    issued=[e for e in events if e['event']=='option_issued']
                    committed=[e for e in events if e['event']=='support_commit']
                    changed=[e for e in issued if e['option']!=0 or any(e['bias_m'])]
                    protected=bool(t0 is not None and end is not None and any(t0<=e['t']<end for e in changed))
                    if t0 is not None and end is not None:rel.append(end-t0)
                    if committed and t0 is not None:lag.append(committed[0]['t']-t0)
                    if item['id'].startswith('dynamic-') and not r['source_missing']:
                        areas.append(check.get('maximum_loaded_overlap_fraction',0.))
                    if h['achieved_gap_s'] is not None:gaps.append(h['achieved_gap_s'])
                    samples.append(dict(native_5khz=check,job=job,branch=item['id'],query_steps=r['query_steps'],source_missing=r['source_missing'],
                        reason=r['reason'],protected_before_release=protected,option_commits=len(committed),
                        changed_before_maturity=bool(changed and pub is not None and (end is None or changed[0]['t']<end+2.)),
                        max_overlap_fraction=h['max_overlap_fraction'],longest_loaded_s=h['max_loaded_s'],
                        sustained=bool(h['sustained']),route_returned=r.get('route_returned'),gap_s=h['achieved_gap_s']))
                rows=[read(base/arm/'result.json') for arm in ('dynamic-natural','dynamic-protect')]
                if any(r['source_missing'] or not r['query_steps'] or r['history']['release_s'] is None for r in rows):
                    continue
                native_ends=[v['native_5khz'].get('release_s') for v in samples if v['job']==job and v['branch'].startswith('dynamic-')]
                if any(v is None for v in native_ends):continue
                end=min(native_ends)
                qualified=[v['native_5khz'].get('native_source_qualified_by_s') for v in samples
                           if v['job']==job and v['branch'].startswith('dynamic-')]
                if len(qualified)!=2 or any(v is None for v in qualified):continue
                start=max(qualified)
                values=[]
                for arm in ('dynamic-natural','dynamic-protect'):
                    with np.load(base/arm/'trajectory.npz') as z:q=z['control']
                    use=(q[:,0]>=start-1.e-8)&(q[:,0]<end-1.e-8)
                    values.append(q[use,:62])
                n=min(len(q) for q in values)
                if n and np.max(np.abs(values[0][:n,0]-values[1][:n,0]))<2e-6:
                    cmd=float(np.max(abs(values[0][:n,38:50]-values[1][:n,38:50])))
                    torque=float(np.max(abs(values[0][:n,50:62]-values[1][:n,50:62])))
                    issued=any(r['job']==job and r['branch']=='dynamic-protect' and r['protected_before_release'] for r in samples)
                    paired_protection.append(dict(job=job,prefix=reg['parent_support_sha256'],common_ticks=n,
                        max_applied_input_difference_rad=cmd,max_actual_torque_difference_Nm=torque,
                        native_40ms_after_old_fork_s=start,old_fork_met_40ms=prefix_5khz.get('meets_native_40ms'),
                        measurable=bool(issued and cmd>1e-9 and torque>1e-8)))
    live=any(s['measurable'] for s in paired_protection)
    contact=any(s['native_5khz'].get('later_source_and_reload_measured') for s in samples)
    save(STORE/'b-registration-basis/receipt.json',dict(id='b-registration-basis',physics_steps=0,
         input_physical_query_denominator=len(samples),source_prefixes=prefixes,queries=samples,
         measured_airborne_vertical_force_max_N=peak_noise,airborne_5kHz_samples=noise_n,
         force_threshold_N=1.,source_and_reload_minimum_time_s=.04,overlap_sole_fraction=.2,control_sample_s=.002,native_measurement_s=.0002,
         source_original_rule='20 neighboring 500 Hz readings; retain original P1 identity',
         formal_rule='continuous native 5 kHz span >= 0.040 s, no interpolation of sub-threshold samples',
         cell_force_observable=False,foot_force_not_cell_force=True,
         resolution_condition_met=bool(noise_n>0 and peak_noise<1.),
         matched_common_prefix_actual_protection=paired_protection,
         development_path=dict(protection_before_release=live,sustained_crossfoot_measured=contact,
                               any_positive_overlap=max(areas,default=0)>0),
         source_release_lag_s=rel,register_to_first_support_commit_s=lag,observed_sustained_gaps_s=gaps,
         source_missing_fixed='At the paired first causal dynamic source; no claim of fixed cell absence through 12s.',
         deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))


if __name__=='__main__': main()

