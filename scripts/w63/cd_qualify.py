"""Run the original Go2 qualification with a frozen W63 controller and the original W44 actor."""
from pathlib import Path
import hashlib
import faulthandler
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(Path(__file__).parent)]
from w62.qualify import BASE,SUB,RAW,read,sha
import run_s1_go2_r12
import run_s1_w59_research
from s1_go2_r11_protocol import stable_digest

OLD=Path('/root/autodl-tmp/MCP-RL-w62-control/work/w62')
JOBS=ROOT/'work/w63/jobs'
LEVELS=['E30','E60','E300','E600']
BACKEND='scripts/w63/cd_control.py'


def save(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def job_id(method,dist,case,level):
    prefix='d' if method=='base' and dist not in ('delay-only','bias-only') else 'd2'
    return f'{prefix}-{method}-{dist}-{case.lower()}-{level.lower()}'


def reuse(job,case,dist):
    nominal=dist=='nominal'
    stem='w62-c0-d80f11c159' if nominal else f'w62-d-base-{dist}-c15c774e77'
    folder=OLD/('runtime-d80f11c1597f' if nominal else 'runtime-c15c774e7709')/'work/w62-results'/stem
    name=f'{stem}-{case.lower()}-e30'
    ticket=read(folder/(name+'-contract.json'))
    source=folder/'episodes'/(name+'.json')
    result=read(source)
    resolved=read(source.with_name(name+'-resolved.json'))
    source_actor=read(BASE/SUB/'w56/f'/f'F-{case}-r60/job.json')
    if ticket['w62']['parent_actor_sha256']!=source_actor['checkpoint_sha256']:
        raise ValueError('W62 source actor mismatch')
    if result['attempt']!=name or result['source_commit']!=ticket['w62']['source_commit']:
        raise ValueError('W62 source provenance mismatch')
    if not nominal and resolved['r12_configuration']['w54_f']['w62']['disturbance']!=dist:
        raise ValueError('Frozen perturbation mismatch')
    return dict(job=job,status='exact_frozen_comparator_reuse',passed=result['stage_status']=='passed',
                physics_steps=0,new_physics_steps=0,original_physics_steps=result['physical_samples'],
                original_status=result['stage_status'],reason=result['reason'],case_key=result['case_key'],
                source_identity=ticket['w62'],original= str(source),original_sha256=sha(source),
                case=case,disturbance=dist,original_input_sha256=sha(folder/(name+'-contract.json')),
                source_controller=resolved['r12_configuration']['w54_f']['w62'],scope='frozen W62 comparator only')


def run(method,dist,case,level):
    faulthandler.enable(all_threads=True)
    from s1_w59_snapshots import CONTROLLER_EXCLUDE
    # The nominal model and scratch MjData are rebuilt in Ahead.__init__. The queued command,
    # bias estimate, uncertainty, chart, and prior native control solution remain in the snapshot.
    CONTROLLER_EXCLUDE.update({'nominal_plant','pred'})
    job=job_id(method,dist,case,level)
    out=JOBS/job
    receipt=out/'receipt.json'
    if receipt.is_file():
        return
    if method=='base' and dist not in ('delay-only','bias-only') and level=='E30':
        save(receipt,reuse(job,case,dist))
        return
    if level!='E30':
        predecessor=job_id(method,dist,case,LEVELS[LEVELS.index(level)-1])
        prior=read(JOBS/predecessor/'receipt.json')
        if not prior.get('passed'):
            save(receipt,dict(job=job,status='blocked_own_prior_stage',reason=predecessor,
                              passed=False,physics_steps=0))
            return
    old_label=f'w59-b3-{case.lower()}-original-e30-a01'
    old=read(BASE/SUB/'w59/attempts'/(old_label+'.json'))
    original=BASE/RAW/'jobs'/old_label/'execution-contract.json'
    spec=read(original)
    ck=Path(old['command'][old['command'].index('--checkpoint')+1])
    parent=read(BASE/SUB/'w56/f'/f'F-{case}-r60/job.json')
    if sha(ck)!=parent['checkpoint_sha256']:
        raise ValueError('Original checkpoint digest mismatch')
    d=read(ROOT/'experiments/terrain_memory/w62/d-dynamics.json')['disturbances']
    d['delay-only']=dict(command_delay_ticks=1)
    d['bias-only']=dict(position_bias_rad=d['delay-bias']['position_bias_rad'])
    perturb=d[dist]
    if perturb:
        from w62_perturbation import install_perturbation
        install_perturbation(perturb)
    files=set(spec['w57_execution_sources'])|set(['scripts/w62_common.py','scripts/w62_reduced.py',
        'scripts/w62_material_force.py','scripts/w62_perturbation.py',BACKEND,
        'scripts/w63/cd_qualify.py','experiments/terrain_memory/w62/d-dynamics.json'])
    sources={p:sha(ROOT/p) for p in sorted(files)}
    build='S5-w63-'+method+'-'+dist+'-'+stable_digest(sources)[:12]
    settings=dict(queue=method in ('queue','both'),transient=method in ('transient','both'))
    artifact=dict(route='F',experiment_window='W63',configuration_source='experiments/terrain_memory/s1-w56-f-r60.json',
                  physical_model_source='work/r11-frozen/S5-r41',backend_source=BACKEND,
                  controller_build=build,sources=sources,w63=settings)
    identpath=ROOT/'work/r11-frozen'/build/'identity.json'
    save(identpath,artifact)
    # Each case identity owns a single index for its qualification ladder.
    series=ROOT/'work/w63/d-original'/f'{build}-{case.lower()}'
    key=f'w63-{method}-{dist}-{case.lower()}-{stable_digest(sources)[:12]}'
    episode=f'{key}-{level.lower()}'
    spec.update(run_id=key,current_task='W63_D_ORIGINAL',protocol_revision='W63_D_V1',
                w57_execution_sources=sources,w57_raw_root=str(series/'raw'),
                outputs=dict(large_root=str(series/'streams'),compact_root=str(series/'episodes')))
    spec['reuse'].update(active_controller_build=build,controller_artifact=build)
    spec['learning'].update(phase_id=key,stream_id=key)
    spec['w63']=dict(method=method,disturbance=dist,perturbation=perturb,settings=settings,
                     source_W59_contract_sha256=sha(original),parent_actor_sha256=sha(ck),
                     deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    contract=out/'execution-contract.json'
    save(contract,spec)
    native_config=run_s1_w59_research.configure_episode
    def configure(c,contract):
        native_config(c,contract)
        c['w54_f'].update(w62=dict(controller='c0',perturbation=perturb),w63=settings)
        c.update(implementation_status='W63 D original qualification',w54_backend_source=BACKEND)
    run_s1_w59_research.configure_episode=configure
    args=SimpleNamespace(attempt=episode,contract=str(contract),group='PANN_PPO_S5',seed=old['seed'],
        build=build,workers=1,level=level,condition='nominal',assets=BASE/'work/assets',
        checkpoint=str(ck),window_start_unix=time.time(),deadline_unix=None,policy_output=series/'streams'/episode)
    save(out/'source.json',dict(attempt=episode,raw=str(series/'raw'/episode),series=str(series),
                                episode_result=str(series/'episodes'/(episode+'.json')),build=build))
    result=run_s1_go2_r12.evaluate(args,spec)
    p=series/'episodes'/(episode+'.json')
    save(receipt,dict(job=job,status='completed',passed=result.get('stage_status')=='passed',
        stage_status=result.get('stage_status'),reason=result.get('reason'),error=result.get('error'),
        physics_steps=int(result.get('physical_samples',0)),physical_s=result.get('simulation_s'),case=case,
        method=method,disturbance=dist,stage=level,case_key=result['case_key'],build=build,
        native_result=str(p),native_sha256=sha(p),raw=str(series/'raw'/episode),contract_sha256=sha(contract)))


if __name__=='__main__':
    run(*sys.argv[1:])
