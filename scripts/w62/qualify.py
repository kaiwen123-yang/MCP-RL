"""One W62 fixed-actor original Go2 A/B evaluation. Preserve the original stage prerequisite."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import run_s1_go2_r12
import run_s1_w59_research
from s1_go2_r11_protocol import stable_digest

BASE=Path('/root/autodl-tmp/MCP-RL-w59')
RUN='tm-s1-go2-local-readiness-r12'
SUB=Path('results/terrain_memory/simulation')/RUN
RAW=Path('outputs/terrain_memory/simulation')/RUN


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def main(args):
    parent=f'w59-b3-{args.case.lower()}-original-e30-a01'
    old=read(BASE/SUB/'w59/attempts'/(parent+'.json'))
    original=BASE/RAW/'jobs'/parent/'execution-contract.json'
    spec=read(original)
    ck=Path(old['command'][old['command'].index('--checkpoint')+1])
    actor=read(BASE/SUB/'w56/f'/f'F-{args.case}-r60/job.json')
    if sha(ck)!=actor['checkpoint_sha256']:
        raise ValueError('Original W44 actor mismatch')
    files=list(spec['w57_execution_sources'])+['scripts/w62_reduced.py','scripts/w62_control_backend.py','scripts/w62/qualify.py']
    if args.controller!='reduced':
        files+=['scripts/w62_common.py','scripts/w62_material_force.py']
    gait=getattr(args,'gait',None)
    if gait is not None:
        files+=['scripts/w62/motion/b0.py','scripts/w62/motion/orbits.py','scripts/w61_orbit_decoder.py',
                'scripts/w61_style_orbit.py','scripts/w61_controlled_orbits.py','scripts/w61_support_bridge.py',
                'experiments/terrain_memory/w62/motion/b0.json']
        if gait=='b1_material':
            files+=['scripts/w62/motion/material_orbit.py','scripts/w62/motion/leg_memory.py',
                    'scripts/w62/material/belief.py','scripts/w61/joint/heads.py']
    perturbation={}
    if args.d_method is not None:
        dspec=read(ROOT/'experiments/terrain_memory/w62/d-dynamics.json')
        perturbation=dspec['disturbances'][args.disturbance]
        files+=['scripts/w62_task_dynamics.py','scripts/w62_perturbation.py','scripts/w61_natural_wbc.py',
                'scripts/w61_wbc_internal_model.py','experiments/terrain_memory/w62/d-dynamics.json']
        if perturbation:
            from w62_perturbation import install_perturbation
            install_perturbation(perturbation)
    sources={f:sha(ROOT/f) for f in sorted(set(files))}
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    model='work/r11-frozen/S5-r41'
    variant=args.controller if args.d_method is None else 'd-'+args.d_method+'-'+args.disturbance
    if gait is not None:variant='bd-'+gait+'-'+(args.d_method or 'base')
    build='S5-w62-'+variant+'-'+stable_digest(sources)[:12]
    art=dict(route='F',experiment_window='W62',configuration_source='experiments/terrain_memory/s1-w56-f-r60.json',
             physical_model_source=model,backend_source='scripts/w62_control_backend.py',controller_build=build,
             source_commit=commit,sources=sources,original_physics_identity=spec['reuse']['controller_artifact'])
    ident=ROOT/'work/r11-frozen'/build/'identity.json'
    ident.parent.mkdir(parents=True,exist_ok=True)
    # A and B use equivalent source hashes. The original actor/condition remain case-specific.
    if not ident.exists(): ident.write_text(json.dumps(art,indent=2)+'\n')
    run=f'w62-{variant}-{commit[:10]}'
    target=Path('work/w62-results')/run
    stage=args.level.lower(); attempt=f'{run}-{args.case.lower()}-{stage}'
    parent_dir=ROOT/target; parent_dir.mkdir(parents=True,exist_ok=True)
    spec.update(run_id=run,current_task='W62_X_ORIGINAL',protocol_revision='W62_X1_X2_ORIGINAL_V1',
        w57_execution_sources=sources, w62=dict(controller=args.controller,source_commit=commit,
        source_W59_contract_sha256=sha(original),parent_actor_sha256=sha(ck)),
        w57_raw_root=str(ROOT/target/'raw'),outputs=dict(large_root=str(target/'streams'),compact_root=str(target/'episodes')))
    spec['reuse'].update(active_controller_build=build,controller_artifact=build)
    spec['learning'].update(phase_id=f'{run}-{args.case.lower()}',stream_id=f'{run}-{args.case.lower()}')
    contract=parent_dir/(attempt+'-contract.json')
    contract.write_text(json.dumps(spec,indent=2)+'\n')
    configure=run_s1_w59_research.configure_episode
    def configure_w62(c,contract):
        configure(c,contract)
        c['w54_f']['w62']=dict(controller=args.controller,d_method=args.d_method,disturbance=args.disturbance,perturbation=perturbation)
        if gait is not None:
            c['w54_f']['w62'].update(gait=gait,visibility='shared',target_world_key=[60,-7])
        c.update(implementation_status='W62 original stages',w54_backend_source='scripts/w62_control_backend.py')
    run_s1_w59_research.configure_episode=configure_w62
    a=SimpleNamespace(attempt=attempt,contract=str(contract),group='PANN_PPO_S5',seed=old['seed'],
          build=build,workers=1,level=args.level,condition='nominal',assets=BASE/'work/assets',
          checkpoint=str(ck),window_start_unix=time.time(),deadline_unix=None,policy_output=parent_dir/'streams'/attempt)
    print(json.dumps(dict(attempt=attempt,commit=commit,build=build,argv=sys.argv,checkpoint=str(ck),original=str(original))),flush=True)
    result=run_s1_go2_r12.evaluate(a,spec)
    print(json.dumps({k:result.get(k) for k in ('attempt','reason','simulation_s','stage_status','success','wall_s')}),flush=True)
    return 0 if result.get('stage_status')=='passed' else 3


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=['A','B'],required=True)
    p.add_argument('--controller',choices=['reduced','c0'],required=True)
    p.add_argument('--d-method',choices=['base','eso','geometry','phase','geometry_phase'])
    p.add_argument('--gait',choices=['library','b1_material'])
    p.add_argument('--disturbance',choices=['nominal','load','friction','delay-bias','combined'],default='nominal')
    p.add_argument('--level',choices=['E30','E60','E300','E600'],required=True)
    sys.exit(main(p.parse_args()))
