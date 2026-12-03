"""Pre-holdout registration from immutable development evidence and final H/D57 receipts."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import sys
from collections import Counter

from w63 import ef3_archive
from w63.ef3_campaign import AUTH,REGISTRATION,WORK,audit_counts,digest,head,read,units
from w63.ef_generation import ROOT,JOBS_ROOT,GENERATION,EPOCH,physical

DATA=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/development/source-stance'
EVIDENCE_BASENAME='evidence-26fa0cd984d763d2.json'
NORMAL=ROOT/'experiments/terrain_memory/w63/materials.json'
RAW_BASE=Path('/root/autodl-tmp/MCP-RL-w59')
RUN='tm-s1-go2-local-readiness-r12'
FLAGS={'deadline':None,'wall_deadline_enabled':False,'kill_on_conversation_end':False}

def git(*args,bytes_out=False):
    out=subprocess.check_output(['git','-C',str(ROOT),*args])
    return out if bytes_out else out.decode().strip()

def source_tree():
    # The commit adding the registration may also update daily documents. Code and runtime input trees must match.
    parts=git('ls-tree','-rz','HEAD','scripts','src','experiments',bytes_out=True).split(b'\0')
    exclude=REGISTRATION.relative_to(ROOT).as_posix().encode()
    # Independent H-side retirement utilities are not loaded by the scientific execution paths.
    def relevant(row):
        path=row.split(b'\t',1)[1]
        return path!=exclude and not path.startswith((b'scripts/storage_',b'scripts/w62/storage/'))
    return hashlib.sha256(b'\0'.join(x for x in parts if x and relevant(x))).hexdigest()

def unused():
    state=WORK/'state';statuses=Counter();old_used=old_pairs=old_train_queries=heldouts=0;unexpected=[]
    for unit in units():
        name=unit['id'];cmd=unit['argv'][5];s=state/(name+'.json')
        statuses[read(s)['state'] if s.exists() else 'unregistered']+=1
        p=JOBS_ROOT/name;r=read(p/'receipt.json') if (p/'receipt.json').exists() else {}
        if cmd=='train':old_used+=r.get('used',0)
        if cmd=='pair':
            old_pairs+=r.get('real_pairs',0);old_train_queries+=r.get('real_queries',0)
        if name.startswith(('E-greedy-','F-final-')) and cmd!='statistics':
            heldouts+=int(bool(r.get('query_steps'))) if name[0]=='E' else r.get('real_queries',0)
        if cmd!='statistics' and p.is_dir():
            # Evidence of a physical prefix, policy update, or partly consumed budget also prohibits replacement.
            if (p/'checkpoint.pt').exists() or (p/'used-event-ids.json').exists() or next(p.rglob('identity.json'),None) is not None:
                unexpected.append(name)
    existing=[p.name for pat in ('E3-*','F3-*','EF3-*') for p in JOBS_ROOT.glob(pat) if p.is_dir()]
    records=read(JOBS_ROOT/'E-final-statistics/receipt.json'),read(JOBS_ROOT/'F-final-statistics/receipt.json')
    zero=(old_used==0 and old_pairs==0 and old_train_queries==0 and heldouts==0 and not unexpected and
          records[0]['real_used']==0 and records[1]['real_training_pairs']==0 and records[1]['real_training_queries']==0)
    return dict(old_formal_used=old_used,old_train_pairs=old_pairs,old_F_train_queries=old_train_queries,
                old_heldout_queries=heldouts,old_partial_physical_or_checkpoint=unexpected,legacy_job_states=dict(statuses),
                preexisting_new_generation_jobs=existing,legacy_terminal_statistics_agree=zero,
                all_prior_work_units_unrun=zero and statuses['unrun_predecessor']==3070)

def development():
    # This fixed snapshot was evaluated before any formal dispatch. Do not search later snapshots for a favorable case.
    ev=DATA/EVIDENCE_BASENAME;lanes=DATA/'lane-causal-observations.json'
    p=read(ev);l=read(lanes)
    if p['clock_sha256']!=digest(ROOT/'scripts/w63/fr_causal_epoch.py') or p['code_sha256']!=digest(ROOT/'scripts/w63/fr_epoch_evidence.py'):
        raise ValueError('Prospective clock or its source evidence program changed since the recorded development')
    if l['code_sha']!=digest(ROOT/'scripts/w63/fr_epoch_lanes.py'):raise ValueError('E/F development replay implementation changed')
    base=read(JOBS_ROOT/'b-registration-basis/receipt.json');old=read(JOBS_ROOT/'registration-frozen/receipt.json')
    if old['released']:raise ValueError('Legacy registration unexpectedly released')
    both=set(p['pre_drop_authority_cases'])=={'A','B'}
    common=bool(p['version']==EPOCH and base['resolution_condition_met'] and p['reported_native_40ms_source']==p['native_eligible']
                and p['qualifying_RR_after_causal_confirmation']>0 and p['pre_drop_discrete_authority_pairs']>0 and both
                and p['formal_used']==0 and not p['formal_eligibility_modified'])
    e={}
    for case in 'AB':
        r=read(JOBS_ROOT/f'E-reward-settlement-{case}'/'receipt.json')
        e[case]={'events':r['real_development_events'],'query_steps':r['query_steps'],'reward_laws':sorted(v['variant'] for v in r['updates']),
                 'input_source_clock':l['actor'][case]['status']}
    b=l['actor']['B']
    e_ready=all(x['events']>=2 and x['query_steps']>0 and x['reward_laws']==['new','new_plus_entropy','original'] for x in e.values()) and (
        b['closed_events']>0 and b['identical_issued_mode_and_raw']==b['closed_events'] and b['max_logged_probability_difference']<1e-6)
    f={}
    for case in 'AB':
        r=read(JOBS_ROOT/f'F-scope-development-{case}'/'receipt.json');v=l['observers'][case];counts=v['final_state_counts']
        planned=counts['private_per_foot'];observations=v['measurements']
        f[case]=dict(native_source=not r['source_missing'] and r['observed_registration_hz']==5000,
                     four_private_banks=len(planned)==4 and len(r['visible_response']['private_per_foot']['parameter_sha256'])==4,
                     reset_and_age_caches_empty=counts['reset']==counts['age_only']==[0],
                     no_online_source_fit=all(all(x.get('online_fit') is False for x in r['visible_response'][k]['fit']) for k in ('reset','age_only')),
                     both_scopes=all(set(x['planner_only'])==set(x['whole_belief_and_provider'])=={'shared','private_per_foot','reset','age_only'}
                                    for x in observations) and len(observations)>0)
    f_ready=all(all(v.values()) for v in f.values())
    return dict(common_ready=common,lane_ready={'E':bool(e_ready),'F':bool(f_ready)},E=e,F=f,
        measured_P2={k:p[k] for k in ('planned_P2','sealed_P2','unsealed_P2','distinct_supports','native_eligible',
            'pre_drop_authority_cases','pre_drop_discrete_authority_pairs','matched_first_options','qualifying_RR_after_causal_confirmation',
            'qualifying_cases','complete_pre_flight_intrusions','frozen_choice_completions')},
        limits=['B had zero native sustained RR in this snapshot. Original E-A development was recorded under the prior source clock.',
                'Closed-loop effects of trained policies, hardware timing and joint superiority remain unmeasured.'],
        source_evidence=dict(clock_sha256=digest(ev),lane_sha256=digest(lanes),old_gate_sha256=digest(JOBS_ROOT/'registration-frozen/receipt.json')))

def data_and_assets():
    spec=read(NORMAL);ids={k:[int(row['id']) for row in rows] for k,rows in spec['splits'].items()}
    expected={'train':list(range(630701,630709)),'development':list(range(630801,630805)),'heldout':list(range(630901,630913))}
    if ids!=expected or len({r['sha256'] for rows in spec['splits'].values() for r in rows})!=24:
        raise ValueError('Material list differs from the frozen experimental design')
    native={};used_materials=set()
    for case in 'AB':
        record=read(RAW_BASE/'results/terrain_memory/simulation'/RUN/'w56/f'/f'F-{case}-r60/job.json')
        ck=RAW_BASE/record['checkpoint']
        if digest(ck)!=record['checkpoint_sha256']:raise ValueError('W44 checkpoint digest mismatch')
        ref=f'w59-b3-{case.lower()}-original-e30-a01'
        early=RAW_BASE/'outputs/terrain_memory/simulation'/RUN
        xml=early/ref/'model/G1-project-go2.xml';original=early/'jobs'/ref/'execution-contract.json'
        resolved=RAW_BASE/'results/terrain_memory/simulation'/RUN/'w59/episodes'/(ref+'-resolved.json')
        contract=read(original);pann=RAW_BASE/contract['resources']['pann_weights_path']
        settings=ROOT/contract['reuse']['runtime_physics_ppo_and_task_settings']
        native[case]=dict(checkpoint=str(ck),sha256=record['checkpoint_sha256'],normalizer_sha256=record['normalization_sha256'],
            Go2_XML=dict(path=str(xml),sha256=digest(xml)),resolved_identity=dict(path=str(resolved),sha256=digest(resolved)),
            original_contract=dict(path=str(original),sha256=digest(original)),physics_and_ppo_settings_sha256=digest(settings),
            speed_cap_PANN_weights=dict(path=str(pann),sha256=digest(pann)))
    # Inspect the actual W63 robot acquisitions across registered development/control jobs; use metadata, not guessed dates.
    for p in JOBS_ROOT.glob('*/support/identity.json'):
        r=read(p)
        if isinstance(r.get('specimen'),int):used_materials.add(r['specimen'])
    if set(ids['heldout'])&used_materials:raise ValueError('A heldout material appears in an existing robot acquisition')
    from w63.ab_material import WEIGHTS
    return dict(material_registration_sha256=digest(NORMAL),material_table=spec['splits'],
                earlier_W61_W62_draws_checked=len(spec.get('previous_draws_checked',[])),observed_W63_acquisition_materials=sorted(used_materials),
                heldout_pre_training_robot_acquisitions=0,W44_frozen_actors=native,PANN_prior=dict(path=str(WEIGHTS),sha256=digest(WEIGHTS)),
                normalizer='E uses physical SI scales followed by signed asinh and a legal-mode mask. F uses explicit unit-scaled public features.')

def overview():
    return dict(logical_budget=audit_counts(),unused=unused(),development=development(),runtime_inputs=data_and_assets())

def audit():
    report=overview()
    archive='pending; no formal launch'
    if (ef3_archive.ARCHIVE/'completion.json').is_file():archive=ef3_archive.verify()
    print(json.dumps(dict(budget=report['logical_budget'],unused=report['unused'],development=report['development'],
          asset_ids={k:report['runtime_inputs'][k] for k in ('material_registration_sha256','heldout_pre_training_robot_acquisitions')},
          archive_gate=archive),ensure_ascii=False))

def freeze():
    archive=ef3_archive.verify()
    if REGISTRATION.exists():
        r=read(REGISTRATION)
        if r['archive']['sha256']!=archive['sha256'] or r['generation']!=GENERATION:raise ValueError('Existing freeze identity differs')
        print(str(REGISTRATION));return
    report=overview()
    if not report['unused']['all_prior_work_units_unrun'] or report['unused']['preexisting_new_generation_jobs']:
        raise ValueError('Unspent-only one-to-one replacement cannot be established')
    if not report['development']['common_ready'] or not any(report['development']['lane_ready'].values()):
        raise ValueError('Development did not establish a common path and at least one executable lane')
    relevant=git('status','--porcelain','--','scripts/w63','scripts/w61/lease.py','experiments/terrain_memory/w63')
    if relevant:raise ValueError('Commit scientific/runtime changes before freezing their source tree: '+relevant)
    from w63.ef_cost import CONFIG
    from w63.ef_policy import ACTIVE,PRIOR
    from w63.schedule import now
    evidence=read(DATA/EVIDENCE_BASENAME)
    r=dict(schema='S1-W63-pre-heldout-registration/v3',generation=GENERATION,phase='frozen_pre_training_and_heldout',frozen_at=now(),
       source_commit=head(),source_tree=source_tree(),archive=archive,**report,**FLAGS,
       source_epoch=dict(name=EPOCH,source_foot=1,target_foot=3,force_N=1.,native_sample_s=.0002,registration_s=.04,
         target='immutable union of observed qualifying FR samples through t_reg',acquire_s_max=12.,query_s_max=24.,
         confirmed_flight='publish on the completed sample after at least 40ms continuously below 1N and sole z>=0.001m, absolutely never report release at an earlier onset',
         load_history='log FR force-threshold unloads and reloads including transient zeros; before flight confirmation any non-FR intrusion contaminates; afterwards every non-RR intrusion contaminates',
         reload_thresholds=dict(min_overlap_fraction=.2,min_observed_span_s=.04),source_missing='execute the ordinary route on the original material; do not replace or extend',
         primary_task='T_choice_v1; legal detour, stability, existing actual hard limits and time/progress criteria',forced_revisit='independently reported'),
       reward=CONFIG,action_masks=ACTIVE.tolist(),mode_prior=PRIOR,option_order=['quick_reload','protect','wait','detour'],
       semimarkov=dict(wait_s=[.05,12.],xy_m=[.022,.015],discount_per_0_5s=.99,GAE_lambda_per_0_5s=.95),
       memory_interventions=dict(scopes=['planner_only','whole_belief_and_provider'],visibility=['shared','private_per_foot','reset','age_only'],
          reset_age='offline parameters only; no support fit or cross-event cache',frozen_W44_exclusions='20x27 multi-foot history plus 12 shared material recovery features zeroed for all comparison arms',
          common_information='registered world target, public event times only when observed, current permitted kinematics and Fz',
          physical_pair='fork the same living parent state, target, command queue, material, controller and RNG. Shared scope is reusable only when a provable no-op.'),
       rng=dict(E='6301..6305 and disjoint SeedSequence streams per case, batch and optimizer; checkpoints retain actual progression',
         F='6381..6385; 8 materials x3 cycles; case parity fixed across four arms, common signed physical support'),
       scientific_contract_sha256=digest(ROOT/'experiments/terrain_memory/s1-w63-research-contract.json'),
       frozen_legacy='retain failure and original denominator; no retrospective formal or W62 credit',
       development_clock_program=evidence['clock_sha256'])
    REGISTRATION.parent.mkdir(parents=True,exist_ok=True)
    with REGISTRATION.open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    print(str(REGISTRATION))

def journal_for_generation():
    """Hand off the single daily-log process between Git operations. Robot and release tmux sessions are independent."""
    session='w63-journal'
    command='source scripts/autodl_d57_env.sh >/dev/null; export PYTHONPATH="$PWD/scripts:$PWD/src:$PYTHONPATH"; exec python -u -m w63.journal >>work/w63/journal.log 2>&1'
    pane=subprocess.run(['tmux','list-panes','-t','='+session,'-F','#{pane_id} #{pane_pid} #{pane_current_path}'],capture_output=True,text=True)
    if pane.returncode:
        subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(ROOT),command],check=True)
        return
    lines=pane.stdout.strip().splitlines()
    if len(lines)!=1:raise RuntimeError('Unexpected journal tmux layout')
    ident,pid,cwd=lines[0].split(' ',2)
    proc=Path('/proc')/pid
    cmd=(proc/'cmdline').read_bytes().split(b'\0')
    if Path(cwd).resolve()!=ROOT.resolve() or b'w63.journal' not in cmd:
        raise RuntimeError('Refusing to replace a non-W63-journal process')
    marker=WORK/'ef3/journal-source.json'
    if marker.is_file() and read(marker).get('pid')==int(pid) and read(marker).get('sha256')==digest(ROOT/'scripts/w63/journal.py'):return
    while proc.exists():
        # The publisher sleeps for 30s only after closing the complete Git transaction.
        if (proc/'wchan').read_text().strip()=='hrtimer_nanosleep' and not (proc/'task'/pid/'children').read_text().strip():
            subprocess.run(['tmux','respawn-pane','-k','-t',ident,'-c',str(ROOT),command],check=True)
            return
        time.sleep(.5)
    subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(ROOT),command],check=True)

def launch():
    archive=ef3_archive.verify()
    if not REGISTRATION.exists():raise RuntimeError('Freeze the pre-training archive and scientific registration first')
    reg=read(REGISTRATION)
    tracked=git('show','HEAD:'+REGISTRATION.relative_to(ROOT).as_posix(),bytes_out=True)
    if hashlib.sha256(tracked).hexdigest()!=digest(REGISTRATION) or reg['source_tree']!=source_tree() or reg['archive']['sha256']!=archive['sha256']:
        raise RuntimeError('The committed scientific code, archive or frozen registration no longer matches')
    AUTH.parent.mkdir(parents=True,exist_ok=True)
    with (AUTH.parent/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if AUTH.exists():
            prev=read(AUTH)
            if prev['registration_sha256']!=digest(REGISTRATION) or prev['source_tree']!=reg['source_tree']:
                raise ValueError('A different registration already owns this generation')
            commit=prev['source_commit']
        else:
            pristine=unused()
            if not pristine['all_prior_work_units_unrun'] or pristine['preexisting_new_generation_jobs']:
                raise ValueError('An old or new formal unit has already used data before first dispatch')
            # Validate every exact logical case and material without constructing an endpoint, loading heldout observations, or acquiring physics.
            audit_counts();data_and_assets();commit=head()
            from w63.schedule import now,save
            save(AUTH,dict(generation=GENERATION,source_commit=commit,source_tree=reg['source_tree'],registration_sha256=digest(REGISTRATION),
                 archive_sha256=archive['sha256'],enabled={k:v for k,v in reg['development']['lane_ready'].items()},opened=now(),**FLAGS))
        subprocess.run([sys.executable,'-m','w63.schedule','register','w63.ef3_campaign','--source',commit],cwd=ROOT,check=True)
        journal_for_generation()

