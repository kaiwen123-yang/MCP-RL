"""Own E30/60/300/600 native R12 qualification; no transfer of earlier policy or W62 credit."""
from pathlib import Path
from types import SimpleNamespace
import time
import run_s1_go2_r12
import run_s1_w59_research
from s1_go2_r11_protocol import stable_digest
from w62.qualify import BASE,SUB,RAW,sha,read
from w63.ef_cost import JOBS,ROOT,write
from w63.ef_learning import tag
from w63.ef_generation import active,job_path,GENERATION,EPOCH

LEVELS=('E30','E60','E300','E600')
BACK='scripts/w63/ef_backend.py'

def run(job,method,seed,case,level):
    out=JOBS/job
    ck=JOBS/tag(method,seed,32)/'checkpoint.pt'
    if not ck.exists():return dict(status='unrun_no_checkpoint',passed=False,robot_physics_steps=0)
    if level!='E30':
        prev=job_path(f'E-qualify-{method}-{seed}-{case}-{LEVELS[LEVELS.index(level)-1]}')/'receipt.json'
        if not read(prev).get('passed'):return dict(status='unrun_preceding_own_stage',passed=False,robot_physics_steps=0)
    old_label=f'w59-b3-{case.lower()}-original-e30-a01'
    old=read(BASE/SUB/'w59/attempts'/(old_label+'.json'))
    original=BASE/RAW/'jobs'/old_label/'execution-contract.json'
    spec=read(original)
    speed_ck=Path(old['command'][old['command'].index('--checkpoint')+1])
    parent=read(BASE/SUB/'w56/f'/f'F-{case}-r60/job.json')
    if sha(speed_ck)!=parent['checkpoint_sha256']:raise ValueError('Source speed actor identity mismatch')
    paths=set(spec['w57_execution_sources'])|{BACK,'scripts/w63/ef_qualify.py','scripts/w63/ef_policy.py','scripts/w63/ef_cost.py',
           'scripts/w63/ab_physics.py','scripts/w63/ab_target.py','scripts/w63/ef_generation.py','scripts/w63/ef_plant.py','scripts/w63/fr_causal_epoch.py','scripts/w62_common.py','scripts/w62_reduced.py',
           'scripts/w62_material_force.py','scripts/w62/motion/b0.py'}
    sources={p:sha(ROOT/p) for p in sorted(paths)}
    settings=dict(seed=seed,method=method,case=case,checkpoint=str(ck),checkpoint_sha256=sha(ck))
    if active():settings.update(generation=GENERATION,source_epoch=EPOCH)
    digest=stable_digest([sources,settings])[:14]
    build='S5-w63-E-'+digest
    artifact=dict(route='F',experiment_window='W63',configuration_source='experiments/terrain_memory/s1-w56-f-r60.json',
                  physical_model_source='work/r11-frozen/S5-r41',backend_source=BACK,controller_build=build,sources=sources,
                  frozen=settings)
    identpath=ROOT/'work/r11-frozen'/build/'identity.json'
    identpath.parent.mkdir(exist_ok=True);write(identpath,artifact)
    series=ROOT/'work/w63'/('e3-original' if active() else 'e-original')/build
    key=f'w63-{method}-{seed}-{case.lower()}-{digest}';episode=f'{key}-{level.lower()}'
    spec.update(run_id=key,current_task='W63_E_ORIGINAL',protocol_revision='W63_E_V1',w57_execution_sources=sources,
                w57_raw_root=str(series/'raw'),outputs=dict(large_root=str(series/'streams'),compact_root=str(series/'episodes')))
    spec['reuse'].update(active_controller_build=build,controller_artifact=build)
    spec['learning'].update(phase_id=key,stream_id=key)
    spec['w63']=dict(frozen=settings,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    contract=out/'execution-contract.json';write(contract,spec)
    previous_config=run_s1_w59_research.configure_episode
    def configure(c,contract):
        previous_config(c,contract)
        c['w54_f'].update(w62=dict(controller='c0'),ef63=settings)
        c['w57']['task_mode']='w63_own_qualification'
        c.update(implementation_status='W63 own E native qualification',w54_backend_source=BACK)
    run_s1_w59_research.configure_episode=configure
    args=SimpleNamespace(attempt=episode,contract=str(contract),group='PANN_PPO_S5',seed=old['seed'],
        build=build,workers=1,level=level,condition='nominal',assets=BASE/'work/assets',
        checkpoint=str(speed_ck),window_start_unix=time.time(),deadline_unix=None,policy_output=series/'streams'/episode)
    write(out/'source.json',dict(attempt=episode,raw=str(series/'raw'/episode),series=str(series),
             episode_result=str(series/'episodes'/(episode+'.json')),build=build))
    result=run_s1_go2_r12.evaluate(args,spec)
    file=series/'episodes'/(episode+'.json')
    return dict(status='complete',passed=result['stage_status']=='passed',reason=result['reason'],error=result.get('error'),
        stage_status=result['stage_status'],actor_sha256=settings['checkpoint_sha256'],case_key=result['case_key'],
        robot_physics_steps=int(result.get('physical_samples',0)),native_result=str(file),native_sha256=sha(file),
        raw=str(series/'raw'/episode),stage=level,seed=seed,method=method,case=case,used=0)
