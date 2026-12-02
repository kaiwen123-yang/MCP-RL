"""Pre-heldout registration, with separate observed physical and information-path receipts."""
import hashlib
import json
import os
from pathlib import Path
import sys
from w63.schedule import now,read,save, FLAGS
from w63.materials import specimens
from w63.ef_cost import CONFIG
from w63.ef_policy import ACTIVE

ROOT=Path(__file__).resolve().parents[2]
WORK=(ROOT/'work/w63').resolve()
JOBS=WORK/'jobs'
C_IDS=[f'c-three-actions-{i:02d}' for i in range(32)]
def c_evidence():
    rows=[]
    for name in C_IDS:
        p=JOBS/('c-clock-'+name[-2:])/'receipt.json'
        original=JOBS/name/'receipt.json'
        if not p.exists() or not original.exists():continue
        metrics={b['method']:b for b in read(original).get('branches',[])}
        for b in read(p)['branches']:
            h=b.get('same_clock_errors',{}).get('0.02',{})
            m=metrics.get(b['method'],{})
            if (b['status']=='paired' and b['real_query_steps']>0 and not b['source_missing']
                    and h.get('force_L2_N') is not None and m.get('projection_solves',0)>0):
                rows.append(dict(id=name,method=b['method'],evidence=str(p),real_steps=b['real_query_steps'],
                    matched_20ms=h,qp_projections=m['projection_solves']))
    return rows

def jobs(root):
    dep={'registration-frozen':['b-registration-basis'],
         'E-interface-ready':['registration-frozen','E-reward-settlement-A','E-reward-settlement-B'],
         'F-interface-ready':['registration-frozen','F-scope-development-A','F-scope-development-B']}
    return [dict(id=name,argv=[sys.executable,'-m','w63.registration',name],slots=1,lane='registration',deps=pre,
                 wait_for_C_path=name=='registration-frozen',scratch_gib=.02) for name,pre in dep.items()]

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def native_sources():
    from w63.ab_native import native_prefix
    rows=[]
    for path in JOBS.glob('*/*/registration.json'):
        reg=read(path)
        if reg.get('native_measurement_period_s')!=.0002 or reg.get('observed_footprint') is None:continue
        result=native_prefix(path.parent,reg)
        if result.get('meets_native_40ms') and reg.get('registered_before_first_control_release'):
            rows.append(dict(source=str(path),sha256=digest(path),case=reg['initialization']['case'],**result))
    return rows

def register():
    p=JOBS/'b-registration-basis/receipt.json';basis=read(p);c=c_evidence()
    physical=basis['development_path']
    native=native_sources()
    measured=basis['resolution_condition_met'] and physical['protection_before_release'] and physical['any_positive_overlap'] and bool(c) and bool(native)
    dep_hash={'B':digest(p)}
    content=dict(schema='w63-causal-registration-v1',frozen_at=now(),development_provenance=dep_hash,
        code=os.environ['W63_SOURCE_COMMIT'],frozen_files={x.name:digest(x) for x in sorted((ROOT/'scripts/w63').glob('*.py'))
                      if x.name.startswith(('ab_','cd_','ef','materials'))},
        material_draws=read(ROOT/'experiments/terrain_memory/w63/materials.json'),
        tasks=dict(primary='T_choice_v1',mechanism='T_revisit_v1',source_acquisition_max_s=12,query_s=24,
                   prefix_fork='first controllable 2ms tick after measured FR registration, before its release',
                   target='causally accumulated world rectangle union; RR intended destination; target never follows RR',
                   budget_if_source_missing='ordinary route; retain ITT, no substitution',
                   route=dict(outbound_x_progress_m=.70,home_radius_m=.12,last_stability_s=.10,terminal_linear_speed_m_s=.10,
                              terminal_angular_speed_rad_s=.35),forced_gap_targets_s=[.5,2,8],gap_tolerance_s=.20),
        loading=dict(Fz_N=basis['force_threshold_N'],sustained_s=basis['source_and_reload_minimum_time_s'],
                     area_over_sole=basis['overlap_sole_fraction'],measured_airborne_max_N=basis['measured_airborne_vertical_force_max_N'],
                     min_observed_whole_sole_impulse_Ns=basis['force_threshold_N']*basis['source_and_reload_minimum_time_s'],
                     previous_interference_excluded=True,cell_force=None),
        training=dict(E_seeds=list(range(6301,6306)),F_seeds=list(range(6381,6386)),reward_scales=CONFIG,entropy='on-policy mode surprise * elapsed/0.5',
                      masks=ACTIVE.tolist(),route_speed_m_s=[.215,.115,.045,.215],wait_range_s=[.05,12.],foreaft_lateral_limits_m=[.022,.015],
                      rng='numpy SeedSequence and PyTorch generator state per algorithm/seed/version/case; query RNG shared across paired interventions',
                      option_event_source='actual committed gait and executed 2 ms state records; source acquisition separate'),
        memory=dict(scopes=['planner_only','whole_belief_and_provider'],common=['world_geometry','public_event_times','current_allowed_observation'],
                    audit_only=['full_source_force','cell_impulse','truth','future_footprints'],shared='one per-world-cell causal state with support fit',
                    private='leg-specific fitted parameters, observations and cell banks, no other-foot support',
                    reset='no inter-event state, source fit or cached delayed modes',age_only='nominal law, public release time and geometry; no online adaptation',
                    identical_plant='same parent live fork; COW simulator/controller/solver/commands/RNG',frozen_noop_reuse='identical actual shared planner/provider object'),
        development_path=physical,native_5khz_qualified_development_sources=native,source_resolution_samples=basis['airborne_5kHz_samples'],measured_C_branches=c,**FLAGS)
    path=WORK.parent.parent/'experiments/terrain_memory/w63/registration.json'
    if measured:
        if path.exists():raise RuntimeError('Immutable scientific registration already present')
        save(path,content)
    return dict(released=bool(measured),registration=str(path) if measured else None,
                sha256=digest(path) if measured else None,actual_development_path=physical,measured_C_branches=len(c),
                threshold_resolved=basis['resolution_condition_met'],native_5khz_qualified_sources=native,real_heldout_queries=0)

def lane(name):
    reg=read(JOBS/'registration-frozen/receipt.json')
    actual=read(Path(reg['registration']))
    stems=('ef','ab_material','ab_physics','ab_target')
    same=all(digest(ROOT/'scripts/w63'/n)==v for n,v in actual['frozen_files'].items() if n.startswith(stems))
    cases={}
    for case in 'AB':
        if name.startswith('E'):
            r=read(JOBS/f'E-reward-settlement-{case}'/'receipt.json')
            variants=[v['variant'] for v in r.get('updates',[])]
            cases[case]=dict(variants=variants,real_events=r['real_development_events'],query_steps=r['query_steps'],
                    measurable=r['query_steps']>0 and r['real_development_events']>=2 and set(variants)=={'original','new','new_plus_entropy'})
        else:
            r=read(JOBS/f'F-scope-development-{case}'/'receipt.json')
            views=r.get('visible_response',{})
            deleted=all(views[k]['cache_cell_counts']==[0] and all(row.get('online_fit') is False for row in views[k]['fit']) for k in ('reset','age_only')) if views else False
            private=len(views.get('private_per_foot',{}).get('parameter_sha256',[]))==4
            cases[case]=dict(source=r.get('prefix_sha256'),measurable=bool(not r['source_missing'] and deleted and private),
                             cleared_cache_and_fit=deleted,private_four_banks=private,source_missing=r['source_missing'])
    return dict(released=same and all(r['measurable'] for r in cases.values()),
                registered_source_match=same,case_receipts=cases,registration_sha256=reg['sha256'],real_heldout_queries=0)

if __name__=='__main__':
    name=sys.argv[1]
    r=register() if name=='registration-frozen' else lane(name)
    save(JOBS/name/'receipt.json',dict(id=name,**r,**FLAGS))
    save(WORK/'registration-state.json',dict(last_gate=name,at=now(),**r))
