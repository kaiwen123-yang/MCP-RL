"""Add the source-matched W61 world kinematics, footprint and force assembly to fresh E tickets."""
import fcntl
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from w62.register_m1_sampling import DEST, POOL, ROLLOUT, ROOT, SCIENCE, digest, read, stamp, write

W61 = ROOT.parent/'MCP-RL-w61-learning'
PROOF = Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/w61-e-execution-speed-v2')
SOURCES = ('scripts/s1_go2_joint_material.py','src/tm02/s1_contact.py','scripts/s1_w60_cpu_observer.py')


def main():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    def committed(name):
        return subprocess.check_output(['git','show',commit+':scripts/w62/'+name],cwd=ROOT)
    selected=read(W61/PROOF/'selected-physics.json')['selections']['training']['runtime']
    physics=Path(selected['build']).with_name('physics.py').read_bytes()
    if digest(physics)!=selected['physics_sha256']:
        raise ValueError('Selected single-core W61 world source has changed')
    original={s:digest((W61/s).read_bytes()) for s in SOURCES}
    if original!={s:digest((SCIENCE/s).read_bytes()) for s in SOURCES}:
        raise ValueError('Ground, kinematics, or cell append source differs in W62')
    launcher=committed('m1_execution.py')
    loader=committed('ordered_world_execution.py')
    with (POOL/'admission.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rollout=read(ROLLOUT)
        old=rollout['implementation']
        if old.get('ordered_world_sha256')==digest(physics) and old.get('ordered_world_loader_sha256')==digest(loader):
            print(old['id'])
            return
        identity=digest('|'.join([old['id'],digest(physics),digest(loader),digest(launcher)]).encode())[:20]
        bundle=ROOT/'work/w62/production'/('w62-ordered-world-'+identity)
        impl=dict(old,id=bundle.name,source_commit=commit,launcher=str(bundle/'m1_execution.py'),
                  launcher_sha256=digest(launcher),ordered_world=str(bundle/'physics.py'),ordered_world_sha256=digest(physics),
                  ordered_world_loader=str(bundle/'ordered_world_execution.py'),ordered_world_loader_sha256=digest(loader))
        if not bundle.exists():
            with TemporaryDirectory(dir=bundle.parent) as scratch:
                stage=Path(scratch)/'bundle'
                stage.mkdir()
                (stage/'m1_execution.py').write_bytes(launcher)
                (stage/'m1_execution.py').chmod(0o755)
                (stage/'ordered_world_execution.py').write_bytes(loader)
                (stage/'physics.py').write_bytes(physics)
                write(stage/'implementation.json',impl)
                stage.rename(bundle)
        now=stamp()
        registration=dict(registered=now,previous_implementation=old['id'],implementation=impl,
                shared_original_source_sha256=original,selected_W61_source=str(Path(selected['build']).with_name('physics.py')),
                installed=['JointMaterial.kinematics','Ground.footprint','Ground.step:ordered material force accumulation'],
                original_evidence=[str(PROOF/'vector'/name) for name in ('full.json','native.json','world-replay-A.json','world-replay-B.json')],
                scope='Newly selected formal E tickets. Signed responses inherit the implementation of their own paired training collection.')
        write(DEST/'ordered-world-registration.json',registration)
        rollout.update(implementation=impl,ordered_world_registered=now)
        write(ROLLOUT,rollout)
    print(now,impl['id'],flush=True)


if __name__=='__main__':
    main()
